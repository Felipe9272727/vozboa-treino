"""Análise acústica das amostras expressivas (só numpy + ffmpeg, roda no celular).

Para cada áudio mede: F0 (altura), energia, ritmo (sílabas/s, pausas), timbre (formantes, centroide,
alpha ratio) e qualidade da voz (jitter, shimmer, HNR). Depois normaliza cada emoção pelo NEUTRO do mesmo
locutor, gerando "deltas de emoção" que podem ser aplicados a qualquer voz.

Uso: python3 -I scripts/analisar_vozes.py   ->  vozboa/analise/analise.json
"""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
AMOSTRAS = os.path.join(AQUI, "..", "amostras")
SAIDA = os.path.join(AQUI, "..", "analise")
SR = 16000
HOP = 160          # 10 ms
WIN = 640          # 40 ms
FMIN, FMAX = 60.0, 500.0
NEUTRO = {"expresso": "default", "ravdess": "neutral"}


def ler(caminho):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", caminho, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def quadros(x, win=WIN, hop=HOP):
    n = 1 + max(0, (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def yin(fr):
    """F0 por YIN (versão com autocorrelação via FFT). Retorna f0 (0 = surdo) e aperiodicidade."""
    w = fr.shape[1]
    tmin, tmax = int(SR / FMAX), int(SR / FMIN)
    F = np.fft.rfft(fr, 2 * w, axis=1)
    r = np.fft.irfft(F * np.conj(F), axis=1)[:, :tmax + 2]
    e = np.cumsum(fr[:, ::-1] ** 2, axis=1)[:, ::-1]          # energia da janela deslocada
    e0 = r[:, :1]
    et = np.concatenate([e[:, :tmax + 2], np.zeros((len(fr), max(0, tmax + 2 - w)))], axis=1)[:, :tmax + 2]
    d = e0 + et - 2 * r
    d[:, 0] = 0
    cum = np.cumsum(d[:, 1:], axis=1) / np.arange(1, d.shape[1])
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] / (cum + 1e-12)
    f0 = np.zeros(len(fr)); ap = np.ones(len(fr))
    for i in range(len(fr)):
        c = cmnd[i, tmin:tmax]
        abaixo = np.where(c < 0.2)[0]
        if len(abaixo):
            k = abaixo[0]
            while k + 1 < len(c) and c[k + 1] < c[k]:
                k += 1
        else:
            k = int(np.argmin(c))
            if c[k] > 0.5:
                continue
        t = k + tmin
        if 1 <= t < cmnd.shape[1] - 1:      # interpolação parabólica
            a, b, cc = cmnd[i, t - 1], cmnd[i, t], cmnd[i, t + 1]
            den = a - 2 * b + cc
            t = t + (0.5 * (a - cc) / den if den != 0 else 0)
        f0[i] = SR / t; ap[i] = c[k] if k < len(c) else 1
    return f0, ap


def lpc(fr, ordem):
    r = np.correlate(fr, fr, "full")[len(fr) - 1:len(fr) + ordem]
    if r[0] <= 0:
        return None
    a = np.zeros(ordem + 1); a[0] = 1; err = r[0]
    for i in range(1, ordem + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / err
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        err *= (1 - k * k)
        if err <= 0:
            return None
    return a


def formantes(fr):
    y = np.append(fr[0], fr[1:] - 0.97 * fr[:-1]) * np.hamming(len(fr))
    a = lpc(y, 16)
    if a is None:
        return None
    raizes = [z for z in np.roots(a) if np.imag(z) > 0]
    fs = sorted((np.angle(z) * SR / (2 * np.pi), -SR / np.pi * np.log(abs(z))) for z in raizes)
    fs = [f for f, bw in fs if f > 200 and bw < 400]
    return fs[:3] if len(fs) >= 3 else None


def silabas(x, voz):
    """Núcleos silábicos: picos da energia na banda das vogais (300-2500 Hz), com 5 ms de passo."""
    hop, win = 80, 400
    fr = quadros(x, win, hop) * np.hanning(win)
    esp = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1 / SR)
    env = 10 * np.log10(esp[:, (f > 300) & (f < 2500)].sum(axis=1) + 1e-12)
    env = np.convolve(env, np.hanning(9) / np.hanning(9).sum(), "same")       # suaviza ~40 ms
    vz = np.repeat(voz, 2)[:len(env)]
    picos, ult = [], -999
    for i in range(6, len(env) - 6):
        if not (i < len(vz) and vz[i]) or env[i] != env[i - 6:i + 7].max():
            continue
        esq, dir_ = env[max(0, i - 24):i].min(), env[i + 1:i + 25].min()
        if env[i] - max(esq, dir_) > 1.0 and i - ult >= 16:                    # vale >1 dB, >=80 ms entre sílabas
            picos.append(i); ult = i
    return picos


def medir(caminho):
    bruto = ler(caminho)
    # energia absoluta (dBFS) medida ANTES de normalizar: é ela que diz se a emoção fala mais forte
    rb = 20 * np.log10(np.sqrt(np.mean(quadros(bruto) ** 2, axis=1)) + 1e-9)
    x = bruto / (np.max(np.abs(bruto)) + 1e-9)
    fr = quadros(x)
    rms = np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    fala = db > (np.max(db) - 35)                      # quadros com fala
    f0, ap = yin(fr * np.hanning(WIN))
    voz = (f0 > 0) & fala
    # remove saltos de oitava isolados
    if voz.sum() > 5:
        med = np.median(f0[voz])
        voz &= (f0 > med / 1.8) & (f0 < med * 1.8)
    out = {"dur": len(x) / SR}
    if voz.sum() < 10:
        return None
    st = 12 * np.log2(f0[voz] / 100.0)                  # semitons relativos a 100 Hz
    out.update(f0_med_hz=float(np.median(f0[voz])), f0_st=float(np.median(st)),
               f0_faixa_st=float(np.percentile(st, 95) - np.percentile(st, 5)),
               f0_desvio_st=float(np.std(st)),
               f0_vel_st_s=float(np.median(np.abs(np.diff(st))) * 100))   # quão rápido a altura muda
    # inclinação da frase (declinação): regressão do F0 ao longo do tempo
    t = np.arange(len(f0))[voz] / 100.0
    out["f0_inclin_st_s"] = float(np.polyfit(t, st, 1)[0]) if len(t) > 3 else 0.0
    # energia
    out.update(energia_db=float(np.percentile(rb[fala], 90)), pico_media_db=float(np.max(rb) - np.mean(rb[fala])), energia_faixa_db=float(np.percentile(db[fala], 95) - np.percentile(db[fala], 5)))
    # ritmo: núcleos silábicos = picos do envelope de energia em trechos sonoros
    picos = silabas(x, voz)
    ativos = np.where(fala)[0]
    dur_fala = (ativos[-1] - ativos[0] + 1) / 100.0 if len(ativos) else out["dur"]
    out["silabas_s"] = len(picos) / max(dur_fala, 0.3)
    out["pausa_frac"] = float(1 - fala[ativos[0]:ativos[-1] + 1].mean()) if len(ativos) else 0.0
    # timbre
    espec = np.abs(np.fft.rfft(fr[fala] * np.hanning(WIN), axis=1)) ** 2
    freqs = np.fft.rfftfreq(WIN, 1 / SR)
    ltas = espec.mean(axis=0)
    out["centroide_hz"] = float((ltas * freqs).sum() / ltas.sum())
    out["alpha_db"] = float(10 * np.log10(ltas[(freqs >= 1000) & (freqs < 5000)].sum() / ltas[(freqs >= 50) & (freqs < 1000)].sum()))
    # qualidade da voz
    a = np.clip(ap[voz], 1e-3, 0.999)
    out["hnr_db"] = float(np.median(10 * np.log10((1 - a) / a)))
    per = 1 / f0[voz]
    seq = np.diff(np.where(voz)[0]) == 1
    if seq.sum() > 3:
        dp = np.abs(np.diff(per))[seq]; out["jitter_pct"] = float(np.median(dp / per[1:][seq]) * 100)
        pk = np.max(np.abs(fr[voz]), axis=1); ds = np.abs(np.diff(pk))[seq]
        out["shimmer_pct"] = float(np.median(ds / pk[1:][seq]) * 100)
    fm = [formantes(fr[i]) for i in np.where(voz)[0][::3]]
    fm = np.array([f for f in fm if f])
    if len(fm):
        out.update(F1=float(np.median(fm[:, 0])), F2=float(np.median(fm[:, 1])), F3=float(np.median(fm[:, 2])))
    # curvas resumidas para o gráfico
    out["curva_f0"] = [round(float(v), 1) if v > 0 and m else 0 for v, m in zip(f0[::2], voz[::2])]
    out["curva_db"] = [round(float(v), 1) for v in db[::2]]
    return out


def main():
    indice = json.load(open(os.path.join(AMOSTRAS, "indice.json")))
    caminhos = [os.path.join(AMOSTRAS, i["arquivo"]) for i in indice]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(medir, caminhos, chunksize=4))
    clips = []
    for i, r in zip(indice, res):
        if r:
            i = dict(i); i["locutor"] = i.get("speaker_id") or f"ator{i.get('actor')}"; i.update(r); clips.append(i)
    # neutro por locutor
    chaves = ["f0_st", "f0_faixa_st", "f0_desvio_st", "f0_vel_st_s", "f0_inclin_st_s", "energia_db", "pico_media_db", "energia_faixa_db",
              "silabas_s", "pausa_frac", "centroide_hz", "alpha_db", "hnr_db", "jitter_pct", "shimmer_pct", "F1", "F2", "F3"]
    base = {}
    for c in clips:
        if c["estilo"] == NEUTRO[c["base"]]:
            base.setdefault((c["base"], c["locutor"]), []).append(c)
    neutros = {k: {ch: float(np.median([c[ch] for c in v if ch in c])) for ch in chaves} for k, v in base.items()}
    resumo = {}
    for c in clips:
        nb = neutros.get((c["base"], c["locutor"]))
        if not nb:
            continue
        g = resumo.setdefault(f'{c["base"]}/{c["estilo"]}', {ch: [] for ch in chaves} | {"n": 0})
        g["n"] += 1
        for ch in chaves:
            if ch in c:
                v = c[ch] - nb[ch]
                if ch in ("silabas_s", "centroide_hz", "F1", "F2", "F3"):
                    v = c[ch] / nb[ch]                      # razão em vez de diferença
                g[ch].append(v)
    for k, g in resumo.items():
        for ch in chaves:
            vals = g[ch]
            g[ch] = {"mediana": round(float(np.median(vals)), 3), "dp": round(float(np.std(vals)), 3)} if vals else None
    os.makedirs(SAIDA, exist_ok=True)
    json.dump({"clips": clips, "neutros": {f"{a}/{b}": v for (a, b), v in neutros.items()}, "deltas_emocao": resumo},
              open(os.path.join(SAIDA, "analise.json"), "w"), ensure_ascii=False)
    # tabela no terminal
    cols = ["f0_st", "f0_faixa_st", "f0_vel_st_s", "energia_db", "silabas_s", "pausa_frac", "alpha_db", "hnr_db", "jitter_pct"]
    print(f'{"emoção":24s}' + "".join(f"{c[:10]:>11s}" for c in cols))
    for k in sorted(resumo):
        print(f"{k:24s}" + "".join(f'{(resumo[k][c] or {}).get("mediana", float("nan")):11.2f}' for c in cols))
    print(len(clips), "clips analisados")


if __name__ == "__main__":
    sys.exit(main())
