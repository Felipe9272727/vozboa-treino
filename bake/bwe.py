"""Extensão de banda (LavaSR, Apache-2.0): 24 kHz do Qwen -> 48 kHz com agudos reconstruídos.
uso: python bake/bwe.py <entrada_dir> <saida_dir> [cutoff=N] [denoise=1] [mix=1.0]"""
import sys, os, glob, numpy as np, soundfile as sf, torch
from LavaSR.model import LavaEnhance2
ent, sai = sys.argv[1], sys.argv[2]
a = dict(x.split("=", 1) for x in sys.argv[3:])
m = LavaEnhance2("YatharthS/LavaSR", "cpu")
for f in sorted(glob.glob(os.path.join(ent, "**", "*.wav"), recursive=True)):
    info = sf.info(f)
    x, sr = m.load_audio(f, input_sr=info.samplerate)
    kw = {"denoise": a.get("denoise") == "1", "batch": info.duration > 30}
    if a.get("cutoff"):
        try: y = m.enhance(x, cutoff=int(a["cutoff"]), **kw)
        except TypeError: y = m.enhance(x, **kw)
    else:
        y = m.enhance(x, **kw)
    y = y.cpu().numpy().squeeze().astype(np.float32)
    y = y / max(1e-6, np.abs(y).max()) * 0.89
    o = os.path.join(sai, os.path.relpath(f, ent)); os.makedirs(os.path.dirname(o), exist_ok=True)
    sf.write(o, y, 48000); print("ok", o, flush=True)
