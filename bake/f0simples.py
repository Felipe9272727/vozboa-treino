import numpy as np
def f0_mediana(x, sr):
    """Altura mediana (Hz) por autocorrelação em janelas de 40 ms com voz; só numpy."""
    x = np.asarray(x, np.float64)
    if x.ndim > 1: x = x.mean(1)
    n = int(0.04 * sr); h = n // 2; lo, hi = int(sr / 300), int(sr / 60); fs = []
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    for i in range(0, len(x) - n, h):
        w = x[i:i + n] * np.hanning(n)
        if np.sqrt(np.mean(w ** 2)) < 0.5 * rms: continue
        ac = np.correlate(w, w, "full")[n - 1:]
        if ac[0] <= 0: continue
        k = lo + np.argmax(ac[lo:hi])
        if ac[k] / ac[0] > 0.45: fs.append(sr / k)
    return float(np.median(fs)) if fs else 0.0
