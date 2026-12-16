"""Alinhamento sem modelo treinado: DTW entre MFCCs da fala real e de uma 'régua' do espeak-ng com tempos
de fonema conhecidos. Devolve os fonemas com início/fim no áudio real."""
import subprocess
import numpy as np
from scipy.signal import resample_poly
from scipy.fft import dct

import espeak_ct

SR = 16000
HOP = 0.01


def decodificar(dados_bytes, sr=SR):
    """flac/wav em bytes -> float mono no sr pedido (via ffmpeg)."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       input=dados_bytes, capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.float32).astype(np.float64)


def para16k(x, sr):
    if sr == SR:
        return x
    from math import gcd
    g = gcd(int(sr), SR)
    return resample_poly(x, SR // g, int(sr) // g)


_mel = {}


def _banco_mel(n_fft=512, n=40, fmin=60, fmax=7600):
    if n_fft not in _mel:
        hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
        mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
        pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n + 2))
        bins = np.floor((n_fft + 1) * pts / SR).astype(int)
        fb = np.zeros((n, n_fft // 2 + 1))
        for i in range(n):
            a, b, c = bins[i], bins[i + 1], bins[i + 2]
            fb[i, a:b] = (np.arange(a, b) - a) / max(1, b - a)
            fb[i, b:c] = (c - np.arange(b, c)) / max(1, c - b)
        _mel[n_fft] = fb
    return _mel[n_fft]


def mfcc(x, ncep=13, com_delta=True):
    win, hop = 400, 160
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    n = 1 + max(0, (len(x) - win) // hop)
    idx = np.arange(win)[None] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * np.hamming(win), 512, axis=1)) ** 2
    M = np.log(P @ _banco_mel().T + 1e-8)
    c = dct(M, type=2, axis=1, norm="ortho")[:, 1:ncep + 1]
    c = (c - c.mean(0)) / (c.std(0) + 1e-6)
    if com_delta:
        d = np.gradient(c, axis=0)
        c = np.hstack([c, 0.5 * d / (d.std(0) + 1e-6)])
    return c


def dtw(A, B):
    """DTW com passos (1,1),(1,2),(2,1) — vetorizado por linha. Retorna caminho e custo médio."""
    an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    Cst = 1 - an @ bn.T
    n, m = Cst.shape
    INF = 1e18
    D = np.full((n + 2, m + 2), INF)
    D[1, 1] = Cst[0, 0]
    trace = np.zeros((n, m), np.int8)
    for i in range(n):
        if i == 0:
            continue
        r = i + 1
        c11 = D[r - 1, 1:m + 1]                # (i-1, j-1)  -> deslocado: coluna j usa D[.., j]
        c12 = D[r - 1, 0:m]                    # (i-1, j-2)
        c21 = D[r - 2, 1:m + 1] if r >= 2 else np.full(m, INF)   # (i-2, j-1)
        # D indexado com +1: D[r, j+1] é (i, j)
        prev11 = np.concatenate([[INF], D[r - 1, 1:m]])          # (i-1, j-1)
        prev12 = np.concatenate([[INF, INF], D[r - 1, 1:m - 1]]) # (i-1, j-2)
        prev21 = np.concatenate([[INF], D[r - 2, 1:m]]) if r >= 2 else np.full(m, INF)  # (i-2, j-1)
        st = np.vstack([prev11, prev12, prev21])
        k = np.argmin(st, axis=0)
        D[r, 1:m + 1] = Cst[i] * (1 + (k > 0)) + st[k, np.arange(m)]
        trace[i] = k
    if D[n, m] >= INF / 2:
        return None, np.inf
    # volta
    i, j, path = n - 1, m - 1, []
    while i >= 0 and j >= 0:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        k = trace[i, j]
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            path.append((i, j - 1)); i, j = i - 1, j - 2
        else:
            path.append((i - 1, j)); i, j = i - 2, j - 1
        if i < 0 or j < 0:
            break
    path = path[::-1]
    return np.array(path), D[n, m] / (n + m)


def aparar(x, limiar_db=40):
    """Tira silêncio do começo e do fim (o DTW exige começo e fim casados)."""
    fr = 160
    e = np.array([np.sqrt(np.mean(x[i:i + 400] ** 2) + 1e-12) for i in range(0, max(1, len(x) - 400), fr)])
    db = 20 * np.log10(e)
    v = np.where(db > db.max() - limiar_db)[0]
    if not len(v):
        return x, 0.0
    a, b = max(0, v[0] * fr - 800), min(len(x), v[-1] * fr + 1200)
    return x[a:b], a / SR


def alinhar(x16, texto, voz="pt-br"):
    """x16: fala real a 16 kHz. Retorna (custo, [(fonema, inicio_s, fim_s)])."""
    xr, off = aparar(x16)
    ref, sr_ref, fon = espeak_ct.sintetizar(texto, voz)
    ref16, off_ref = aparar(para16k(ref.astype(np.float64), sr_ref))
    A, B = mfcc(xr), mfcc(ref16)
    if not (0.4 < len(A) / max(1, len(B)) < 2.4):
        return np.inf, []
    path, custo = dtw(A, B)
    if path is None:
        return np.inf, []
    # mapeia tempo da régua -> tempo real
    tref = path[:, 1] * HOP + off_ref
    treal = path[:, 0] * HOP + off
    ordem = np.argsort(tref, kind="stable")
    tref, treal = tref[ordem], treal[ordem]
    fon = [(t, p) for t, p in fon if p not in ("#",)]
    seg = []
    for k, (t, p) in enumerate(fon):
        if not p:
            continue
        t_fim = next((tt for tt, pp in fon[k + 1:] if True), t + 0.08)
        a = float(np.interp(t, tref, treal)); b = float(np.interp(t_fim, tref, treal))
        if b > a:
            seg.append((p, a, b))
    return float(custo), seg
