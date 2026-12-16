"""Busca de referência ENFÁTICA: gera uma referência no VoiceDesign com descrição que pede ênfase nas tônicas,
clona frases de teste com o timbre da mistura 3 e mede quanto as palavras-alvo se destacam (dB e st vs vizinhas).
  python bake/refbusca.py <saida> desc=e1 seed=1 [maiusc=1]
Grava: ref.wav, t1..t3.wav, todas.wav, enfase.json (contraste por arquivo, f0 da referência, cosseno do timbre)."""
import os, sys, json, gc, re, unicodedata, torch, numpy as np, soundfile as sf
AQ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQ)
from qw4_util import prateleira
from f0simples import f0_mediana
from juntar import juntar
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
saida = sys.argv[1]; a = dict(x.split("=") for x in sys.argv[2:]); os.makedirs(saida, exist_ok=True)
DESC = {
 "e1": "Narrador brasileiro, homem de voz média, calmo e amigável, que dá ênfase clara e forte nas sílabas tônicas das palavras importantes, subindo o tom e a força nessas palavras, como um contador de histórias do YouTube. Português do Brasil.",
 "e2": "Locutor brasileiro expressivo que destaca com força as palavras em maiúsculas, carregando na sílaba tônica, com pausas curtas e entonação marcante. Voz masculina média, sotaque brasileiro neutro.",
 "e3": "Homem brasileiro narrando um mistério para o público, voz amigável e envolvente, enfatiza números e palavras-chave com mais volume e tom mais alto, e termina as frases descendo o tom. Português brasileiro.",
 "e4": "Voz masculina brasileira calma e amigável, mas bem expressiva, varia o tom, destaca as palavras com naturalidade, como um apresentador brasileiro de podcast narrativo. Dá bastante ênfase nas palavras importantes, com força na sílaba tônica.",
}
REF = "Olha só: eram TRÊS amigos, e NENHUM deles sabia a verdade. No FIM, foi o mais QUIETO que resolveu TUDO."
TESTE = ["Foram DEZ dias de espera, e NINGUÉM apareceu.",
         "Ele NEM percebeu, mas a resposta estava ALI o tempo todo.",
         "Eram TRÊS portas, e só UMA delas levava para FORA."]
def alvos(t): return [norm(w) for w in t.split() if any(c.isupper() for c in w) and w.upper() == w and len(norm(w)) > 1 or norm(w) in ("uma",) and w.isupper()]
def norm(w):
    w = unicodedata.normalize("NFD", w.lower()); return re.sub(r"[^a-z0-9]", "", "".join(c for c in w if unicodedata.category(c) != "Mn"))
def texto(t): return t if a.get("maiusc") == "1" else t.capitalize() if False else " ".join(w if not (w.isupper() and len(norm(w)) > 1) else w.lower() for w in t.split()).replace(" ele ", " Ele ")
if a.get("ref"):   # linha de base: referência já aprovada (texto do qw6)
    REF = "E aí, pessoal! Hoje eu trouxe uma história que, olha... vocês não vão acreditar. Começou de um jeito simples, mas terminou de um jeito que ninguém esperava."
    ref, rsr = sf.read(os.path.join(AQ, "refs_exp", a["ref"] + ".wav"), dtype="float32"); a.setdefault("desc", "base")
else:
    torch.manual_seed(int(a.get("seed", 1)))
    dm = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
    rw, rsr = dm.generate_voice_design(text=REF, language="Portuguese", instruct=DESC[a["desc"]])
    del dm; gc.collect()
    ref = np.asarray(rw[0], np.float32); sf.write(os.path.join(saida, "ref.wav"), ref, rsr)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
ids = list(json.load(open(os.path.join(AQ, "refs_br/info.json")))); k = ids[1]
x, sr = sf.read(f"{AQ}/refs_br/{k}.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
e0 = m.create_voice_clone_prompt(ref_audio=(prateleira(x, sr, 10).astype(np.float32), sr), x_vector_only_mode=True)[0].ref_spk_embedding
outros = []
for j in ids[:1] + ids[2:]:
    y, s2 = sf.read(f"{AQ}/refs_br/{j}.wav", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    outros.append(m.create_voice_clone_prompt(ref_audio=(y, s2), x_vector_only_mode=True)[0].ref_spk_embedding)
e = 0.5 * e0 + 0.5 * torch.stack(outros).mean(0); e = e / e.norm() * e0.norm()
refin = prateleira(ref, rsr, 10).astype(np.float32) if a.get("refeq") else ref
prompt = m.create_voice_clone_prompt(ref_audio=(refin, rsr), ref_text=REF.replace("TRÊS", "três").replace("NENHUM", "nenhum").replace("FIM", "fim").replace("QUIETO", "quieto").replace("TUDO", "tudo") if a.get("refminusc") else REF)
prompt[0].ref_spk_embedding = e
wavs, cos = [], []
for i, t in enumerate(TESTE):
    torch.manual_seed(1234 + i)
    w, so = m.generate_voice_clone(text=texto(t), language="Portuguese", voice_clone_prompt=prompt)
    w = np.asarray(w[0], np.float32); sf.write(os.path.join(saida, f"t{i+1}.wav"), w, so); wavs.append(w)
    ce = m.create_voice_clone_prompt(ref_audio=(w, so), x_vector_only_mode=True)[0].ref_spk_embedding
    cos.append(float(torch.nn.functional.cosine_similarity(ce.flatten()[None], e.flatten()[None])))
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, so), so)
del m; gc.collect()
# medir ênfase (Whisper com tempos por palavra)
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
from math import gcd
wm = WhisperModel("small", device="cpu", compute_type="int8")
def contraste(w, s, t):
    g = gcd(16000, s); x16 = resample_poly(w, 16000 // g, s // g).astype(np.float32)
    segs, _ = wm.transcribe(x16, language="pt", word_timestamps=True)
    ws = [p for sg in segs for p in sg.words if norm(p.word)]
    alv = set(norm(v) for v in t.split() if v.isupper() and len(norm(v)) > 1)
    med = f0_mediana(w, s); feats = []
    for p in ws:
        a0, a1 = int(p.start * s), int(p.end * s)
        if a1 - a0 < int(0.05 * s): feats.append(None); continue
        seg = w[a0:a1]; db = 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9)
        hz = f0_mediana(seg, s) if a1 - a0 > int(0.08 * s) else 0
        feats.append((db, 12 * np.log2(hz / med) if hz > 0 and med > 0 else np.nan, norm(p.word) in alv))
    r = {True: [], False: []}
    for j, f in enumerate(feats):
        if f is None: continue
        viz = [feats[q] for q in (j - 2, j - 1, j + 1, j + 2) if 0 <= q < len(feats) and feats[q] is not None]
        if len(viz) < 2: continue
        r[f[2]].append((f[0] - np.mean([v[0] for v in viz]), f[1] - np.nanmean([v[1] for v in viz])))
    A = np.array(r[True]) if r[True] else np.full((1, 2), np.nan); N = np.array(r[False]) if r[False] else np.zeros((1, 2))
    return float(np.nanmean(A[:, 0]) - np.nanmean(N[:, 0])), float(np.nanmean(A[:, 1]) - np.nanmean(N[:, 1])), len(r[True])
res = {"desc": a["desc"], "seed": a.get("seed"), "ref_hz": round(float(f0_mediana(ref, rsr)), 1), "cos": [round(c, 4) for c in cos]}
res["ref_contraste"] = contraste(ref, rsr, REF)
res["teste"] = [contraste(w, so, t) for w, t in zip(wavs, TESTE)]
res["media_db"] = round(float(np.nanmean([c[0] for c in res["teste"]])), 2)
res["media_st"] = round(float(np.nanmean([c[1] for c in res["teste"]])), 2)
res["saida_hz"] = round(float(np.median([f0_mediana(w, so) for w in wavs])), 1)
json.dump(res, open(os.path.join(saida, "enfase.json"), "w"), indent=1); print(json.dumps(res))
