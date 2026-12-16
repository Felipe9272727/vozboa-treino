import numpy as np
from scipy.signal import lfilter
def prateleira(x, sr, db, f0=3000.0):
    A = 10 ** (db / 40); w = 2 * np.pi * f0 / sr; al = np.sin(w) / 2 * np.sqrt(2); c = np.cos(w)
    b0 = A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al); b1 = -2 * A * ((A - 1) + (A + 1) * c)
    b2 = A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al); a0 = (A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al
    a1 = 2 * ((A - 1) - (A + 1) * c); a2 = (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al
    y = lfilter([b0 / a0, b1 / a0, b2 / a0], [1, a1 / a0, a2 / a0], x); return y / max(1e-6, np.abs(y).max()) * 0.9
