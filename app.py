# 반도체 공정 논문 봇 (내 컴퓨터용)
import json, os, re, subprocess, sys, threading, time
import urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# app.py 가 바뀌면 봇을 자동으로 다시 켜요 (창을 닫았다 켤 필요 없음)
if __name__ == '__main__' and os.environ.get('BOT_CHILD') != '1':
    me, first = Path(__file__).resolve(), True
    while True:
        stamp = me.stat().st_mtime
        env = dict(os.environ, BOT_CHILD='1', BOT_OPEN='1' if first else '0')
        child = subprocess.Popen([sys.executable, str(me)], env=env)
        try:
            while me.stat().st_mtime == stamp:
                if first and child.poll() is not None:
                    sys.exit(child.returncode)
                time.sleep(2)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
        first = False
        print('app.py 가 바뀌어서 다시 켜요...')
        time.sleep(1)

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
NEEDED = ['chunks.jsonl', 'embeddings.npy', 'abstracts.jsonl', 'abs_embeddings.npy']
missing = [n for n in NEEDED if not (DATA / n).exists()]
if missing:
    sys.exit('data 폴더에 파일이 없어요: ' + ', '.join(missing))

key_file = HERE / 'gemini_key.txt'
if not key_file.exists():
    key = input('Gemini API 키를 붙여넣고 Enter (처음 한 번만): ').strip()
    if not key:
        sys.exit('키가 입력되지 않았어요.')
    key_file.write_text(key, encoding='utf-8')

print('자료와 모델을 불러오는 중이에요...')
from sentence_transformers import SentenceTransformer
from google import genai
import gradio as gr

def read_jsonl(name):
    with open(DATA / name, encoding='utf-8') as f:
        return [json.loads(line) for line in f]

chunks = read_jsonl('chunks.jsonl')
emb = np.load(DATA / 'embeddings.npy').astype('float32')
docs = read_jsonl('abstracts.jsonl')
abs_emb = np.load(DATA / 'abs_embeddings.npy').astype('float32')
assert len(chunks) == len(emb) and len(docs) == len(abs_emb), '자료와 임베딩 개수가 다릅니다'
chunks += [{'text': d['title'] + '\n' + d['text'], 'title': d['title'],
            'page': '초록', 'file': 'abs/' + d['id']} for d in docs]
emb = np.vstack([emb, abs_emb])
print('불러온 조각:', len(chunks))

model = SentenceTransformer('BAAI/bge-m3')
client = genai.Client(api_key=key_file.read_text(encoding='utf-8-sig').strip(),
                      http_options={'api_version': 'v1beta', 'timeout': 60000})
# 상위 모델은 25초 안에 답이 없으면 포기해요
fast = genai.Client(api_key=key_file.read_text(encoding='utf-8-sig').strip(),
                    http_options={'api_version': 'v1beta', 'timeout': 25000})

def log(*parts):
    line = time.strftime('%H:%M:%S ') + ' '.join(str(p) for p in parts)
    print(line, flush=True)
    with open(HERE / 'bot_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')

log('봇 시작')

def quota_info(e):
    return ' '.join(re.findall(r"'(?:quotaId|quotaValue|retryDelay|model)': '([^']+)'", str(e)))

try:
    log('모델 목록:', ' '.join(m.name.replace('models/', '') for m in client.models.list() if 'flash' in m.name or 'gemma' in m.name))
except Exception as e:
    log('모델 목록 실패', str(e)[:200])
MODEL = 'gemini-flash-lite-latest'

# ---- 위키백과 반도체 문서 (처음 한 번만 내려받아 data 폴더에 저장) ----
WIKI_TITLES = """Semiconductor device fabrication|Wafer (electronics)|Czochralski method|Float-zone silicon|Chemical-mechanical polishing
Thermal oxidation|Deal–Grove model|LOCOS|Shallow trench isolation|Photolithography|Photoresist|Spin coating|Hexamethyldisilazane
Stepper|Immersion lithography|Extreme ultraviolet lithography|Multiple patterning|Optical proximity correction|Phase-shift mask|Photomask
Pellicle (lithography)|Anti-reflective coating|Depth of focus|Numerical aperture|Resolution enhancement technology|Electron-beam lithography
Etching (microfabrication)|Dry etching|Reactive-ion etching|Deep reactive-ion etching|Inductively coupled plasma|Capacitively coupled plasma
Electron cyclotron resonance|Plasma ashing|Plasma etching|Atomic layer etching|Sputtering|Sputter deposition|Physical vapor deposition
Chemical vapor deposition|Plasma-enhanced chemical vapor deposition|Metalorganic vapour-phase epitaxy|Atomic layer deposition|Epitaxy
Molecular-beam epitaxy|Evaporation (deposition)|Step coverage|Tetraethyl orthosilicate|Spin-on glass|High-κ dielectric|Low-κ dielectric
Copper interconnects|Damascene|Electroplating|Electromigration|Salicide|Back end of line|Front end of line|Ion implantation
Channelling (physics)|Dopant activation|Rapid thermal processing|Annealing (materials science)|Doping (semiconductor)|RCA clean
Hydrofluoric acid|Wafer testing|Burn-in|Integrated circuit packaging|Wire bonding|Flip chip|Through-silicon via|Wafer bonding
Wafer-level packaging|High Bandwidth Memory|Dynamic random-access memory|Flash memory|MOSFET|Short-channel effect|Threshold voltage
Fin field-effect transistor|Multigate device|Semiconductor device modeling|Cleanroom|Ellipsometry|Scanning electron microscope
Transmission electron microscopy|Optical emission spectroscopy|Statistical process control|Semiconductor fault diagnostics
Paschen's law|Debye sheath|Mean free path|Silicon carbide|Gallium nitride"""

def wiki_pieces(text):
    text = re.split(r'\n== (?:References|See also|External links|Further reading|Notes) ==', text)[0]
    pieces, cur = [], ''
    for para in text.split('\n'):
        para = para.strip()
        while para:
            room = 1000 - len(cur)
            cur, para = (cur + ' ' + para[:room]).strip(), para[room:]
            if len(cur) >= 900:
                pieces.append(cur)
                cur = cur[-150:]
    if len(cur) > 200:
        pieces.append(cur)
    return pieces[:25]

def wiki_fetch(title):
    url = 'https://en.wikipedia.org/w/api.php?' + urllib.parse.urlencode(
        {'action': 'query', 'prop': 'extracts', 'explaintext': 1, 'redirects': 1, 'format': 'json', 'titles': title})
    req = urllib.request.Request(url, headers={'User-Agent': 'semi-paper-bot/1.0 (personal study project)'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                page = next(iter(json.load(r)['query']['pages'].values()))
            return page.get('title', title), page.get('extract', '')
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            time.sleep(15)

encode_lock = threading.Lock()

def build_wiki(only=None, base=None):
    try:
        rows, missing = [], []
        seen = {r['title'].replace('[위키백과] ', '', 1) for r in base[0]} if base else set()
        titles = only or [t.strip() for t in WIKI_TITLES.replace('\n', '|').split('|') if t.strip()]
        log('위키 내려받기 시작: 문서', len(titles))
        def one(t):
            try:
                result = wiki_fetch(t)
            except Exception as e:
                log('위키 실패', t, type(e).__name__, str(e)[:100])
                result = (t, '')
            time.sleep(6 if only else 1)
            return t, result
        with ThreadPoolExecutor(1 if only else 2) as pool:
            for n, (t, (title, text)) in enumerate(pool.map(one, titles), 1):
                if not text:
                    missing.append(t)
                elif title not in seen:
                    seen.add(title)
                    rows += [{'text': title + '\n' + p, 'title': '[위키백과] ' + title, 'page': i, 'file': 'wiki/' + title}
                             for i, p in enumerate(wiki_pieces(text), 1)]
                if n == 1 or n % 10 == 0:
                    log('위키 내려받는 중', n, '/', len(titles))
        log('위키 내려받기 끝: 조각', len(rows), '못 받은 문서', len(missing), ', '.join(missing)[:300])
        if not only and len(missing) > len(titles) / 3:
            log('못 받은 문서가 많아 저장하지 않아요. 다음에 켤 때 다시 시도해요')
            return
        vecs = []
        for i in range(0, len(rows), 8):
            with encode_lock:
                vecs.append(model.encode([r['text'] for r in rows[i:i + 8]], normalize_embeddings=True))
            if i % 200 == 0:
                log('위키 처리 중', i, '/', len(rows))
        if not rows:
            return
        vecs = np.vstack(vecs).astype('float32')
        old_rows, old_vecs = base or ([], vecs[:0])
        all_rows, all_vecs = old_rows + rows, np.vstack([old_vecs, vecs])
        np.save(DATA / 'wiki_embeddings.npy', all_vecs)
        (DATA / 'wiki.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in all_rows), encoding='utf-8')
        add_rows(rows, vecs)
    except Exception as e:
        log('위키 처리 실패', type(e).__name__, str(e)[:200])

index = (chunks, emb)

def add_rows(rows, vecs):
    global index
    index = (index[0] + rows, np.vstack([index[1], vecs]))
    log('위키 자료 추가 완료. 전체 조각', len(index[0]))

def load_wiki():
    if (DATA / 'wiki.jsonl').exists() and (DATA / 'wiki_embeddings.npy').exists():
        rows, vecs = read_jsonl('wiki.jsonl'), np.load(DATA / 'wiki_embeddings.npy')
        if len(rows) == len(vecs):
            add_rows(rows, vecs)
            have = {r['title'] for r in rows}
            lost = [t.strip() for t in WIKI_TITLES.replace('\n', '|').split('|')
                    if t.strip() and '[위키백과] ' + t.strip() not in have]
            flag = DATA / 'wiki_retried.txt'
            if lost and not flag.exists():
                flag.write_text('done', encoding='utf-8')
                threading.Thread(target=build_wiki, args=(lost, (rows, vecs)), daemon=True).start()
            return
    threading.Thread(target=build_wiki, daemon=True).start()

def search(question, k=12, per_paper=4):
    with encode_lock:
        q = model.encode([question], normalize_embeddings=True)[0]
    chunks, emb = index
    scores = emb @ q
    order = np.argsort(scores)[::-1]
    results, count, picked = [], {}, set()

    def take(limit, wiki_only):
        for i in order:
            if len(results) >= limit:
                return
            f = chunks[i]['file']
            if i in picked or count.get(f, 0) >= per_paper or (wiki_only and not f.startswith('wiki/')):
                continue
            count[f] = count.get(f, 0) + 1
            picked.add(i)
            results.append(chunks[i])

    # 검색어에 문서 제목이 들어 있으면 그 문서의 첫 부분(정의)을 꼭 넣어요
    def plain(t):
        return ' ' + ' '.join(re.sub(r'\(.*?\)|[^a-z0-9()]+', ' ', t.lower()).split()) + ' '
    asked = plain(question)
    for i, c in enumerate(chunks):
        if len(results) < 3 and c['file'].startswith('wiki/') and c['page'] == 1 and plain(c['file'][5:]) in asked:
            picked.add(i)
            count[c['file']] = 1
            results.append(c)

    take(k - 4, False)
    take(k, True)
    take(k, False)
    return results

# 앞에서부터 시도해요. 붐비거나 한도를 넘은 모델은 잠시 건너뛰고 다음 모델을 써요
CONCEPT_MODELS = ['gemini-3.8-flash', 'gemini-3.7-flash', 'gemini-3.6-flash', 'gemini-3.5-flash',
                  'gemini-3.5-flash-lite', MODEL]
LIGHT_MODELS = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', MODEL]
off_until = {}

def generate(prompt, names, used=None):
    last, begin = RuntimeError('쓸 수 있는 모델이 없어요'), time.time()
    for attempt in range(5):
        for name in names:
            # 12초 넘게 걸렸으면 남은 상위 모델은 건너뛰고 기본 모델로
            if time.time() < off_until.get(name, 0) or (name != MODEL and time.time() - begin > 12):
                continue
            start = time.time()
            try:
                text = fast.models.generate_content(model=name, contents=prompt, config={'temperature': 0}).text
                if text:
                    if used is not None:
                        used.add(name)
                    return text
                raise RuntimeError('빈 답')
            except Exception as e:
                last, msg = e, str(e)
                log('모델 실패', name, round(time.time() - start, 1), '초', msg[:80], quota_info(e))
                if 'PerDay' in msg or '404' in msg:
                    off_until[name] = time.time() + 6 * 3600
                else:
                    delay = re.search(r"'retryDelay': '(\d+)", msg)
                    wait = int(delay.group(1)) + 2 if delay else 60
                    off_until[name] = time.time() + (wait if '429' in msg else 30 if name == MODEL else 900)
        waits = [off_until.get(n, 0) - time.time() for n in names]
        if time.time() - begin > 100:
            break
        time.sleep(min(max(min(waits), 3), 60))
    raise last

def best(prompt, used):
    return generate(prompt, CONCEPT_MODELS, used)

def llm(prompt):
    return generate(prompt, LIGHT_MODELS)

NOT_FOUND = '모은 자료에서는 근거를 찾지 못했어요.'
INTRO = '저는 반도체 공정 질문에 답하는 봇이에요. 식각·증착·포토 같은 공정을 물어봐 주세요.'
UNCLEAR = '어떤 내용을 말하는지 알려 주세요. 저는 이전 대화를 기억하지 못해서, "습식 식각은 왜 등방성이야?"처럼 한 문장으로 물어봐 주시면 돼요.'
FIXES = {'회귀 현상': '회절 현상', '회복 현상': '회절 현상', '회피 현상': '회절 현상', '회차 현상': '회절 현상', '회합 능력': '집광 능력', '열 촌격': '열 충격', '실컨': '실리콘', '녹용액': '용융액', '모니터는': '모니터링하는', '나비 모양': '나노 모양', '실웨이퍼': '실리콘 웨이퍼', '식판': '식각', '스토 호환성': 'RLS 상충', '증정 공정': '증착 공정', '화학 기상 증발': '화학 기상 증착'}
FILLER = re.compile(r'질문의 핵심|근거를 찾지 못|(자료에(는|서는)?|제공된 자료)[^.]*(나와 있지|명시되어 있지|포함되어 있지|언급되지|설명(은|이)? ?없)')

SEMI = re.compile(r'반도체|웨이퍼|식각|증착|노광|포토|산화|플라즈마|패키징|공정|현상|DRAM|D램|NAND|HBM|EUV|TSMC|하이닉스|삼성전자', re.I)

def fix_words(text):
    for wrong, right in FIXES.items():
        text = text.replace(wrong, right)
    return text

def clean_evidence(text):
    lines = []
    for line in text.strip().split('\n'):
        kept = [x for x in re.split(r'(?<=[.!?])\s+', line) if not FILLER.search(x)]
        if kept:
            lines.append(' '.join(kept))
    text = '\n'.join(lines).strip()
    return text if re.search(r'\[\d[\d,\s\[\]]*\]', text) else NOT_FOUND

def respond(question, history=None):
    try:
        models = set()
        concept = best("""너는 반도체 공정을 설명하는 도우미야.
먼저 질문의 종류를 판단해.
- 인사이거나 네가 누구인지 묻거나, 반도체·전자·물리·화학·재료와 분명히 무관한 질문(음식, 날씨, 코딩 숙제 등)이면 OFFTOPIC 한 단어만 출력해.\n- 반도체 용어·현상·기업·제품·채용에 관한 질문은 OFFTOPIC 이 아니야. 잘 모르는 최신 정보는 모른다고 답해.
- "그건 왜 그래?"처럼 무엇을 가리키는지 알 수 없으면 UNCLEAR 한 단어만 출력해.
- 그 밖에는 모두 답해. 이때 첫 줄에는 "SEARCH: " 뒤에 이 질문을 논문·백과사전에서 찾을 영어 검색어 한 줄을 쓰고(약어는 반도체 뜻으로 풀어 써), 둘째 줄부터 한국어 답을 써. 해상도, 레일리 식, BARC, RTA 같은 말은 반도체 공정의 뜻으로 이해해.
답하는 규칙:
- 아는 일반 지식으로 한국어 존댓말(~요)로 바로 답해. 인사말이나 맞장구는 쓰지 마.
- 보통 3~5문장. 순서나 목록을 묻는 질문이면 빠짐없이 번호 목록으로.
- [번호] 출처 표시, 제목, LaTeX 수식 기호는 쓰지 마. 영어 약어(EUV, CMP, HBM)는 알파벳 그대로 써.
- 질문의 전제가 틀렸으면 "아니요"라고 바로잡아.
- 점유율, 가격, 매출, 채용 일정처럼 바뀌는 정보는 추측하지 말고 모른다고 말해.
- 확실하지 않은 비유나 세부 내용은 빼.
- 흔히 말하는 반도체 8대 공정은 웨이퍼 제조, 산화, 포토, 식각, 증착·이온주입, 금속배선, EDS, 패키징이야.

용어 주의: 플라즈마 쉬스는 양이온이 더 많은 양(+)전하 공간이야. RCA 세정은 미국 RCA 회사에서 개발했어. EUV 펠리클은 진공 장비 안에서 마스크를 입자로부터 보호해. 빛이 퍼지는 현상은 '회절'이야.

질문: """ + question, models).strip()
        if concept.startswith('OFFTOPIC') and SEMI.search(question):
            concept = best('반도체 분야의 질문이야. 한국어 존댓말(~요) 3~5문장으로 답해. 최신 수치나 일정은 모른다고 말해. 질문: ' + question, models).strip()
        if concept.startswith('OFFTOPIC'):
            return INTRO
        if concept.startswith('UNCLEAR'):
            return UNCLEAR
        query = ''
        m = re.search(r'^\W*SEARCH:[ \t]*(.+)$', concept, re.M)
        if m:
            query = m.group(1).strip()
            concept = (concept[:m.start()] + concept[m.end():]).strip()
        concept = fix_words(re.sub(r'\s*\[[\d,\s]+\]', '', concept))
        if not query:
            query = llm('Rewrite this question as one English search query about semiconductor processing. '
                        'Expand abbreviations. Output only the query.\n' + question).strip()
        log('검색어:', query[:100])
        found = search(query)
        log('찾은 자료:', ' / '.join(sorted({c['title'][:40] for c in found})))
        context = '\n\n'.join(f"[{n}] {c['title']} (p.{c['page']})\n{c['text']}"
                              for n, c in enumerate(found, 1))
        evidence = llm(f"""아래 [자료]에 있는 내용만 써서 [질문]에 한국어 존댓말(~요)로 답하고, 문장 끝에 [1]처럼 번호를 붙여.
규칙:
- 질문에 직접 답하는 내용만 써. 주제만 비슷한 내용(특정 실험의 수치, 다른 재료나 다른 분야 이야기)은 빼.
- [기본 설명]은 맞는지 대조하는 용도야. 약어가 다른 뜻으로 쓰인 자료, [기본 설명]이나 기본 물리·화학 원리와 반대되는 자료 문장은 쓰지 마. [기본 설명]의 내용을 옮겨 적지는 마.
- 이유나 원리를 물으면 자료에서 이유나 원리를 설명하는 부분을 먼저 찾아. 비교 대상을 직접 견주는 문장이 없어도, 그 이유가 되는 작동 원리(예: 자기 제한 반응)를 설명하면 써.
- 6문장 이내. 제목, LaTeX 수식 기호, "자료 2에 따르면" 같은 표현, "자료에 없는 부분" 안내는 쓰지 마.
- 쓸 내용이 하나도 없으면 "{NOT_FOUND}"라고만 해.

[자료]
{context}

[기본 설명]
{concept}

[질문]
{question}""")
        evidence = fix_words(clean_evidence(evidence))
        answer = ('### 기본 개념 (AI 일반 지식, 출처 없음)\n' + concept +
                  '\n\n### 자료 근거 (논문·위키백과)\n' + evidence)
        answer += '\n\n<sub>답변 모델: ' + ', '.join(sorted(models)) + '</sub>'
        used = {int(n) for group in re.findall(r'\[([\d,\s]+)\]', evidence)
                for n in re.findall(r'\d+', group)}
        sources = [f"- [{n}] {c['title']} (p.{c['page']})"
                   for n, c in enumerate(found, 1) if n in used]
        if sources:
            answer += '\n\n**출처**\n' + '\n'.join(sources)
        return answer
    except Exception as e:
        log('오류 내용:', type(e).__name__, str(e)[:500])
        return f'오류가 났어요. 잠시 후 다시 질문해 주세요. ({type(e).__name__})'

load_wiki()
gr.ChatInterface(respond, title='반도체 공정 논문 봇',
                 examples=['ALD의 자기제한 반응이 뭐야?',
                           '건식 식각과 습식 식각의 차이는?',
                           'EUV 포토레지스트의 주요 과제는?']).launch(inbrowser=os.environ.get('BOT_OPEN', '1') == '1')
