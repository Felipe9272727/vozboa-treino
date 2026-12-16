"""Confere o ONNX editado: UTMOS e melodia com o pack de voz, para comparar com a versão PyTorch."""
import sys, os, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C, busca as B
from fon import fonemas
pack = np.fromfile(sys.argv[2], np.float32).reshape(-1, 1, 256)
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]); voc = C.vocab()
u, fx = [], []
for t in B.NOVAS:
    ps = fonemas(t); ids = [voc[c] for c in ps if c in voc]
    y = s.run(None, {"input_ids": np.array([[0, *ids, 0]], np.int64), "style": pack[min(len(ids), 509)],
                     "speed": np.array([1.0], np.float32)})[0].ravel()
    u.append(B.utmos(y)); fx.append(B.faixa_st(y))
print(f"{sys.argv[1]}: UTMOS {np.mean(u):.3f}, melodia {np.mean(fx):.1f} st")
