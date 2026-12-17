"""Avalia gerações contínuas: texto completo (Whisper), altura da voz final, estabilidade em janelas de 5 s.
  python bake/avaliar_continuo.py <texto.json> <pasta1> [pasta2 ...]   (cada pasta com todas.wav)"""
import os, sys, json, re, difflib, numpy as np, soundfile as sf
from scipy.signal import resample_poly
from math import gcd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f0simples import f0_mediana
from faster_whisper import WhisperModel
def norm(s): return re.sub(r"[^\w\s]", " ", s.lower()).split()
ref = norm(" ".join(json.load(open(sys.argv[1]))))
m = WhisperModel("medium", device="cpu", compute_type="int8")
for p in sys.argv[2:]:
    f = os.path.join(p, "todas.wav")
    if not os.path.exists(f): print(os.path.basename(os.path.normpath(p)), "SEM ÁUDIO"); continue
    x, sr = sf.read(f, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    w = 5 * sr; hz = np.array([h for h in [f0_mediana(x[i:i + w], sr) for i in range(0, len(x) - w // 2, w)] if h > 0])
    g = gcd(16000, sr); x16 = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    segs, _ = m.transcribe(x16, language="pt", beam_size=5)
    hip = norm(" ".join(s.text for s in segs))
    sm = difflib.SequenceMatcher(None, ref, hip, autojunk=False)
    ops = [(op, " ".join(ref[i1:i2]), " ".join(hip[j1:j2])) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]
    d = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    r = {"nome": os.path.basename(os.path.normpath(p)), "dur": round(len(x) / sr, 1), "hz": round(float(np.median(hz)), 1),
         "desvio_st": round(float(np.abs(12 * np.log2(hz / np.median(hz))).max()), 1), "wer": round(d / len(ref), 3), "erros": ops[:8]}
    json.dump(r, open(os.path.join(p, "avaliacao.json"), "w"), ensure_ascii=False)
    print(json.dumps(r, ensure_ascii=False), flush=True)
