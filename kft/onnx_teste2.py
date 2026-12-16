"""Confere o ONNX com entradas de melodia: varia k e semitons e mede UTMOS, melodia e altura."""
import sys, os, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C, busca as B
from fon import fonemas
pack = np.fromfile(sys.argv[2], np.float32).reshape(-1, 1, 256)
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]); voc = C.vocab()
print("entradas:", [i.name for i in s.get_inputs()])
for k, st in [(1.8, 0), (1.8, -1.5), (1.0, 0), (2.4, 2), (1.3, -2)]:
    u, fx, al = [], [], []
    for t in B.NOVAS[:6]:
        ps = fonemas(t); ids = [voc[c] for c in ps if c in voc]
        y = s.run(None, {"input_ids": np.array([[0, *ids, 0]], np.int64), "style": pack[min(len(ids), 509)],
                         "speed": np.array([1.0], np.float32), "vozboa_f0_k_in": np.array([k], np.float32),
                         "vozboa_f0_st_in": np.array([st], np.float32)})[0].ravel()
        u.append(B.utmos(y)); fx.append(B.faixa_st(y)); f0 = C.altura_F0(y).numpy(); al.append(np.median(f0[f0 > 0]))
    print(f"k={k} st={st:+}: UTMOS {np.mean(u):.3f}, melodia {np.mean(fx):.1f} st, altura {np.mean(al):.0f} Hz", flush=True)
