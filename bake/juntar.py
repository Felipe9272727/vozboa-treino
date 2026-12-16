import numpy as np, soundfile as sf
def juntar(wavs, sr, pausa=0.35):
    z = np.zeros(int(sr * pausa), np.float32); out = []
    for w in wavs:
        w = np.asarray(w, np.float32).reshape(-1)
        out += [w, z]
    x = np.concatenate(out); p = np.abs(x).max()
    return x / p * 0.89 if p > 0 else x
