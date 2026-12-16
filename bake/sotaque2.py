"""Ouvido de SOTAQUE: classificador pt_br x pt_pt (lgris/portuguese-accent-classifier, Apache-2.0, wav2vec2 PT).
Para cada sistema: P(brasileiro) média em janelas de 5 s, e fração de frases julgadas brasileiras.
  python bake/sotaque2.py <pasta> [...]      |  python bake/sotaque2.py --onnx saida.onnx  (exporta p/ celular)"""
import os, sys, glob, json, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from math import gcd
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
M = "lgris/portuguese-accent-classifier"
fe = AutoFeatureExtractor.from_pretrained(M); net = AutoModelForAudioClassification.from_pretrained(M).eval()
if sys.argv[1] == "--onnx":
    x = torch.randn(1, 80000)
    torch.onnx.export(net, (x,), sys.argv[2], input_names=["audio"], output_names=["logits"],
                      dynamic_axes={"audio": {1: "n"}}, opset_version=17, dynamo=False)
    print("onnx ok"); sys.exit()
def p_br(f):
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    g = gcd(16000, sr); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    ps = []
    for i in range(0, max(1, len(x) - 32000 + 1), 80000):
        seg = x[i:i + 80000]
        if len(seg) < 32000 and ps: break
        inp = fe(seg, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad(): ps.append(torch.softmax(net(**inp).logits, -1)[0, 0].item())
    return float(np.mean(ps))
res = {}
for pasta in sys.argv[1:]:
    fs = sorted(glob.glob(pasta + "/f*.wav"))
    if not fs: continue
    ps = [p_br(f) for f in fs]
    res[os.path.basename(pasta)] = {"p_br": round(float(np.mean(ps)), 3), "frases_br": f"{sum(p > 0.5 for p in ps)}/{len(ps)}"}
    print(f"{os.path.basename(pasta):28s} P(BR) {np.mean(ps):.3f}  frases BR {sum(p > 0.5 for p in ps)}/{len(ps)}", flush=True)
json.dump(res, open("sotaque2.json", "w"), indent=1)
