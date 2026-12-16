"""python bake/entender.py <pasta_candidata> — Whisper (pt) transcreve cada frase; mede erro de palavras (WER).
Grava entender.json na pasta. WER baixo = dá pra entender o que a voz fala."""
import os, sys, json, re, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textos import FRASES
from faster_whisper import WhisperModel
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
def carregar(f):
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    from math import gcd
    g = gcd(16000, sr); return resample_poly(x, 16000 // g, sr // g).astype(np.float32)
def norm(s):
    s = s.lower(); s = re.sub(r"[^\w\s]", " ", s); return s.split()
def wer(ref, hip):
    r, h = norm(ref), norm(hip); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, p + (r[i-1] != h[j-1]))
    return d[len(h)] / max(1, len(r))
pasta = sys.argv[1]
m = WhisperModel(os.environ.get("WHISPER", "medium"), device="cpu", compute_type="int8")
res = []
for i, t in enumerate(FRASES):
    segs, _ = m.transcribe(carregar(os.path.join(pasta, f"f{i+1}.wav")), language="pt", beam_size=5)
    hip = " ".join(s.text for s in segs).strip()
    res.append({"frase": t, "ouvido": hip, "wer": round(wer(t, hip), 3)})
    print(f"{res[-1]['wer']:.2f} | {hip}", flush=True)
media = sum(r["wer"] for r in res) / len(res)
json.dump({"wer_medio": round(media, 3), "frases": res}, open(os.path.join(pasta, "entender.json"), "w"), ensure_ascii=False, indent=1)
print("WER médio", round(media, 3))
