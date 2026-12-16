"""Testa ampliar a melodia (F0 previsto) antes do vocoder: UTMOS e extensão para vários fatores k."""
import os, sys, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C, busca as B
from fon import fonemas
pack = torch.load(sys.argv[1], map_location="cpu").float(); ks = [float(k) for k in sys.argv[2].split(",")]
def movimento(y):
    f0 = C.altura_F0(y).numpy(); v = f0 > 0
    st = 12 * np.log2(np.where(v, f0, 1) / 55.0); d = np.abs(np.diff(st))[(v[1:] & v[:-1])]
    return float(np.median(d) * 80) if len(d) else 0.0


torch.set_num_threads(2)
JAN = int(sys.argv[3]) if len(sys.argv) > 3 else 9
m = C.carregar_modelo().eval(); voc = C.vocab()
os.makedirs("f0wav", exist_ok=True)
for k in ks:
    u, fx, mv = [], [], []
    for i, t in enumerate(B.NOVAS):
        ps = fonemas(t); y, *_ = C.sintese_livre(m, C.tokens(ps, voc), pack[min(len(ps), 509)], 1.0, k, JAN)
        y = y.numpy(); u.append(B.utmos(y)); fx.append(B.faixa_st(y)); mv.append(movimento(y))
        if i < 3: sf.write(f"f0wav/k{k}_{i}.wav", y / np.abs(y).max() * 0.9, C.SR)
    print(f"k={k} jan={JAN}: UTMOS {np.mean(u):.3f} (min {np.min(u):.2f}), melodia {np.mean(fx):.1f} st, movimento {np.mean(mv):.0f} st/s", flush=True)
