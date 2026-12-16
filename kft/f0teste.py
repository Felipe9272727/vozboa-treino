"""Testa ampliar a melodia (F0 previsto) antes do vocoder: UTMOS e extensão para vários fatores k."""
import os, sys, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C, busca as B
from fon import fonemas
pack = torch.load(sys.argv[1], map_location="cpu").float(); ks = [float(k) for k in sys.argv[2].split(",")]
torch.set_num_threads(2)
m = C.carregar_modelo().eval(); voc = C.vocab()
os.makedirs("f0wav", exist_ok=True)
for k in ks:
    u, fx = [], []
    for i, t in enumerate(B.NOVAS):
        ps = fonemas(t); y, *_ = C.sintese_livre(m, C.tokens(ps, voc), pack[min(len(ps), 509)], 1.0, k)
        y = y.numpy(); u.append(B.utmos(y)); fx.append(B.faixa_st(y))
        if i < 3: sf.write(f"f0wav/k{k}_{i}.wav", y / np.abs(y).max() * 0.9, C.SR)
    print(f"k={k}: UTMOS {np.mean(u):.3f} (min {np.min(u):.2f}), melodia {np.mean(fx):.1f} st", flush=True)
