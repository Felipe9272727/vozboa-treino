"""Ouvido de SOTAQUE pt-BR x pt-PT, com marcas fonéticas objetivas.
Reconhecedor de fones multilíngue (wav2vec2 XLSR espeak, Apache-2.0) transcreve o que foi DITO em IPA;
espeak-ng pt-br diz o que um brasileiro diria. Medidas:
  palatal: fração dos tʃ/dʒ esperados (noiTCHi, ciDADJi) que aparecem de fato  -> BR alto, PT ~0
  vogais : vogais ditas / vogais esperadas (PT engole átonas -> baixo)
  final_s: fração de 's' de fim de palavra ditos como ʃ (PT e carioca) -> PT alto
  python bake/sotaque.py <pasta_sistema> [<pasta_sistema> ...]   (f*.wav + texto em f*.txt ou FRASES)"""
import os, sys, glob, json, re, subprocess, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, AutoModelForCTC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textos import FRASES
MOD = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
proc = AutoProcessor.from_pretrained(MOD); net = AutoModelForCTC.from_pretrained(MOD).eval()
VOG = set("aeiouɐɛɔəɨɪʊãẽĩõũɑæøœy")
def esperado(t):
    return subprocess.run(["espeak-ng", "-v", "pt-br", "-q", "--ipa=3", t], capture_output=True, text=True).stdout
def dito(f):
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    x = resample_poly(x, 16000, sr).astype(np.float32)
    with torch.no_grad():
        lg = net(**proc(x, sampling_rate=16000, return_tensors="pt")).logits
    return proc.batch_decode(lg.argmax(-1))[0]
def limpa(ipa):
    for ch in ["ˈ", "ˌ", "ː", " ", "\u200d", "\u0361", "\n", ",", "."]:
        ipa = ipa.replace(ch, "")
    return ipa
def conta(ipa):
    s = limpa(ipa)
    pal = s.count("tʃ") + s.count("dʒ")
    vog = sum(ch in VOG for ch in s)
    return pal, vog
def final_s(ipa):
    s = limpa(ipa); ch = s.count("ʃ") - s.count("tʃ"); sib = ch + s.count("s")
    return ch, max(sib, 1)
res = {}
for pasta in sys.argv[1:]:
    E = D = VE = VD = FS = FN = 0
    for i, f in enumerate(sorted(glob.glob(pasta + "/f*.wav"))):
        tf = f[:-4] + ".txt"
        t = open(tf).read() if os.path.exists(tf) else FRASES[int(os.path.basename(f)[1:-4]) - 1]
        e, d = esperado(t), dito(f)
        if i == 0: print("   esperado:", limpa(e)[:90], "\n   dito    :", limpa(d)[:90], flush=True)
        pe, ve = conta(e); pd, vd = conta(d); fs, fn = final_s(d)
        E += pe; D += pd; VE += ve; VD += vd; FS += fs; FN += fn
    r = {"palatal": round(D / max(E, 1), 2), "vogais": round(VD / max(VE, 1), 2), "chiado_s": round(FS / max(FN, 1), 2)}
    res[os.path.basename(pasta)] = r; print(f"{os.path.basename(pasta):28s} {r}", flush=True)
json.dump(res, open("sotaque.json", "w"), indent=1)
