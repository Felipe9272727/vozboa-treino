"""Peças comuns do ajuste fino do Kokoro (implementação própria do vozboa).

Ideia (forçamento pelo professor): o Kokoro original não tem código de treino. Aqui o grafo de síntese é refeito
com as DURAÇÕES, a ALTURA (F0) e a ENERGIA (N) medidas na gravação real, de modo que o áudio gerado tem
exatamente o comprimento da gravação e dá para comparar amostra a amostra. Treina-se o vetor de voz, o preditor
de prosódia e o decodificador; BERT e codificador de texto ficam congelados.
"""
import json, os, sys
import numpy as np
import torch, torchaudio

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "scripts"))
SR = 24000
QUADRO = 600            # amostras por quadro de duração (25 ms)
MEIO = 300              # F0/N têm 2 pontos por quadro (12,5 ms)

_mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=2048, win_length=1200, hop_length=MEIO, n_mels=80)


def carregar_modelo(pesos="kokoro-v1_0.pth", config="config.json"):
    from kokoro_modelo import KModel
    m = KModel(config=config, model=pesos)
    return m


def vocab(config="config.json"):
    return json.load(open(config))["vocab"]


def tokens(ps, voc):
    ids = [voc[c] for c in ps if c in voc]
    return torch.LongTensor([[0, *ids, 0]])


def energia_N(wav):
    """N como no StyleTTS2: log da norma (sobre as faixas mel) do mel-espectrograma de potência; hop 300."""
    m = _mel(torch.as_tensor(wav, dtype=torch.float32))
    return torch.log(m.norm(dim=0) + 1e-5)


def altura_F0(wav):
    """F0 em Hz a cada 300 amostras (0 = surdo), YIN simples vetorizado."""
    x = np.asarray(wav, np.float64)
    win, hop, fmin, fmax = 1200, MEIO, 55.0, 400.0
    n = 1 + max(0, (len(x) - win) // hop)
    x = np.pad(x, (win // 2, win // 2 + hop))
    idx = np.arange(win)[None, :] + hop * np.arange(n + 1)[:, None]
    fr = x[idx]
    tmin, tmax = int(SR / fmax), int(SR / fmin)
    F = np.fft.rfft(fr, 2 * win, axis=1)
    r = np.fft.irfft(F * np.conj(F), axis=1)[:, :tmax + 2]
    e = np.cumsum(fr[:, ::-1] ** 2, axis=1)[:, ::-1][:, :tmax + 2]
    d = r[:, :1] + e - 2 * r
    d[:, 0] = 0
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] / (np.cumsum(d[:, 1:], axis=1) / np.arange(1, d.shape[1]) + 1e-12)
    rms = np.sqrt((fr ** 2).mean(1))
    f0 = np.zeros(len(fr))
    for i in range(len(fr)):
        c = cmnd[i, tmin:tmax]
        k = np.where(c < 0.15)[0]
        if not len(k) or rms[i] < rms.max() * 0.02:
            continue
        k = k[0]
        while k + 1 < len(c) and c[k + 1] < c[k]:
            k += 1
        f0[i] = SR / (k + tmin)
    # remove ilhas de 1-2 pontos e erros de oitava grosseiros
    v = f0 > 0
    if v.sum() > 5:
        med = np.median(f0[v])
        f0[(f0 > med * 1.9) | (f0 < med / 1.9)] = 0
    return torch.as_tensor(f0, dtype=torch.float32)


def ajustar(t, n):
    t = t[:n]
    return torch.nn.functional.pad(t, (0, n - len(t)), value=float(t[-1]) if len(t) else 0.0)


def preditor_texto(m, ids, voz):
    """Parte do grafo que não depende das durações reais: retorna d (prosódia), duração prevista e t_en."""
    L = ids.shape[1]
    lens = torch.LongTensor([L])
    mask = torch.zeros(1, L, dtype=torch.bool)
    with torch.no_grad():
        bert = m.bert(ids, attention_mask=torch.ones(1, L, dtype=torch.long))
        d_en = m.bert_encoder(bert).transpose(-1, -2)
        t_en = m.text_encoder(ids, lens, mask)
    s = voz[:, 128:]
    d = m.predictor.text_encoder(d_en, s, lens, mask)
    x, _ = m.predictor.lstm(d)
    dur = torch.sigmoid(m.predictor.duration_proj(x)).sum(-1)          # (1, L) contínua
    return d, dur, t_en


def alinhamento(dur_int):
    L, T = len(dur_int), int(dur_int.sum())
    ind = torch.repeat_interleave(torch.arange(L), dur_int)
    a = torch.zeros(1, L, T)
    a[0, ind, torch.arange(T)] = 1
    return a


def sintese_forcada(m, ids, dur_int, f0, n, voz, janela=None):
    """Áudio com durações/F0/N reais. janela=(q0, q1) recorta quadros para poupar CPU no decodificador."""
    d, dur_prev, t_en = preditor_texto(m, ids, voz)
    a = alinhamento(dur_int)
    en = d.transpose(-1, -2) @ a
    F0p, Np = m.predictor.F0Ntrain(en, voz[:, 128:])
    asr = t_en @ a
    if janela:
        q0, q1 = janela
        asr, f0c, nc = asr[:, :, q0:q1], f0[2 * q0:2 * q1], n[2 * q0:2 * q1]
    else:
        f0c, nc = f0, n
    audio = m.decoder(asr, f0c[None], nc[None], voz[:, :128]).squeeze()
    return audio, dur_prev[0], F0p[0], Np[0]


def ampliar_f0(F0p, k, piso=60.0, janela=9, desloc_st=0.0):
    """Amplia a melodia em semitons em torno da média geométrica dos trechos sonoros. Só a linha melódica LENTA
    (média móvel de `janela` pontos de 12,5 ms, ~110 ms) é ampliada; o tremor fino fica como estava.
    janela=1 = amplia tudo (versão antiga)."""
    v = (F0p > piso).float()
    if v.sum() < 3:
        return F0p
    lf = torch.log(F0p.clamp(min=1.0))
    lmu = (lf * v).sum() / v.sum()
    if janela > 1:
        w = torch.ones(1, 1, janela)
        num = torch.nn.functional.conv1d((lf * v).reshape(1, 1, -1), w, padding=janela // 2).reshape(lf.shape)
        den = torch.nn.functional.conv1d(v.reshape(1, 1, -1), w, padding=janela // 2).reshape(lf.shape)
        lento = torch.where(den > 0, num / den.clamp(min=1e-6), lmu)
    else:
        lento = lf
    novo = lf + (k - 1.0) * (lento - lmu) + desloc_st * np.log(2) / 12      # desloc_st: sobe/desce a voz inteira
    return torch.where(v > 0, torch.exp(novo), F0p)


def sintese_livre(m, ids, voz, vel=1.0, f0k=1.0, f0jan=9, f0st=0.0):
    """Síntese normal (durações e prosódia previstas) — igual à inferência do Kokoro."""
    with torch.no_grad():
        d, dur, t_en = preditor_texto(m, ids, voz)
        di = torch.round(dur[0] / vel).clamp(min=1).long()
        a = alinhamento(di)
        en = d.transpose(-1, -2) @ a
        F0p, Np = m.predictor.F0Ntrain(en, voz[:, 128:])
        if f0k != 1.0 or f0st != 0.0:
            F0p = ampliar_f0(F0p, f0k, janela=f0jan, desloc_st=f0st)
        audio = m.decoder(t_en @ a, F0p, Np, voz[:, :128]).squeeze()
    return audio, di, F0p[0], Np[0]
