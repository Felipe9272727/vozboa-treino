"""Ajuste fino forçado do Kokoro numa máquina (uma das 16 de uma rodada).

  python kft/treino.py <dados.pt> <ponto_partida.pt|base> <saida.pt> <minutos> [--semente N] [--so-voz PASSOS]

Ponto de partida 'base' = Kokoro original + vetor de voz inicial do pm_alex. Saída: pesos do preditor e do
decodificador + vetor de voz (float32), para o job de média juntar as 16 máquinas.
Perdas: mel L1 (x5) + STFT multi-resolução (x1) no áudio forçado; duração L1; F0 e N do preditor (como no StyleTTS2).
"""
import math, os, random, sys, time
import numpy as np, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C

JANELA = 96               # quadros de 25 ms por passo no decodificador (2,4 s) — o decodificador é o que pesa
ACUM = 6                  # falas por passo do otimizador


def stft_mag(x, n, h, w):
    return torch.stft(x, n, h, w, torch.hann_window(w), return_complex=True).abs().clamp(min=1e-7)


def perda_stft(y, x):
    tot = 0
    for n, h, w in [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]:
        Y, X = stft_mag(y, n, h, w), stft_mag(x, n, h, w)
        tot = tot + torch.norm(X - Y, "fro") / torch.norm(X, "fro") + F.l1_loss(torch.log(Y), torch.log(X))
    return tot / 3


def perda_mel(y, x):
    return F.l1_loss(torch.log(C._mel(y) + 1e-5), torch.log(C._mel(x) + 1e-5))


def carregar(ponto, m):
    if ponto == "base":
        voz = torch.load("pm_alex.pt")[60:200].mean(0).clone()
        return voz
    est = torch.load(ponto, map_location="cpu")
    m.predictor.load_state_dict(est["predictor"]); m.decoder.load_state_dict(est["decoder"])
    return est["voz"].clone()


if __name__ == "__main__":
    a = sys.argv
    dados, ponto, saida, minutos = a[1], a[2], a[3], float(a[4])
    semente = int(a[a.index("--semente") + 1]) if "--semente" in a else 0
    so_voz = int(a[a.index("--so-voz") + 1]) if "--so-voz" in a else 0
    lr = float(a[a.index("--lr") + 1]) if "--lr" in a else 1e-4
    torch.manual_seed(semente); random.seed(semente)
    torch.set_num_threads(os.cpu_count())
    D = torch.load(dados); itens = D["itens"]; rf0, na, nb = D["calibracao"]
    m = C.carregar_modelo().train()
    m.bert.eval(); m.text_encoder.eval()
    for p in list(m.bert.parameters()) + list(m.bert_encoder.parameters()) + list(m.text_encoder.parameters()):
        p.requires_grad_(False)
    voz = torch.nn.Parameter(carregar(ponto, m))
    opt_voz = torch.optim.Adam([voz], lr=2e-3)
    params = list(m.predictor.parameters()) + list(m.decoder.parameters())
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.8, 0.99), weight_decay=1e-4)
    fim = time.time() + minutos * 60
    passo, hist, t0 = 0, [], time.time()
    print(f"{len(itens)} falas; calibração F0 x{rf0:.3f}, N {na:.3f}*n+{nb:.3f}; lr {lr}", flush=True)
    while time.time() < fim:
        so_vetor = passo < so_voz
        opt.zero_grad(); opt_voz.zero_grad()
        perdas = np.zeros(5)
        for _ in range(ACUM):
            it = random.choice(itens)
            ids = it["ids"].long()[None]; dur = it["dur"].long()
            f0 = it["f0"].float() * rf0; n = it["n"].float() * na + nb
            x = it["wav"].float() / 32767
            T = int(dur.sum())
            q0 = random.randint(0, max(0, T - JANELA)); q1 = min(T, q0 + JANELA)
            y, dprev, F0p, Np = C.sintese_forcada(m, ids, dur, f0, n, voz, (q0, q1))
            alvo = x[q0 * C.QUADRO:q1 * C.QUADRO]
            k = min(len(y), len(alvo)); y, alvo = y[:k], alvo[:k]
            l_mel, l_stft = perda_mel(y, alvo), perda_stft(y, alvo)
            l_dur = F.l1_loss(dprev, dur.float())
            v = f0 > 0
            l_f0 = F.smooth_l1_loss(F0p[v], f0[v]) / 10 if v.any() else torch.tensor(0.0)
            l_n = F.smooth_l1_loss(Np, n)
            perda = 5 * l_mel + l_stft + l_dur + l_f0 + l_n
            (perda / ACUM).backward()
            perdas += np.array([l_mel.item(), l_stft.item(), l_dur.item(), l_f0.item(), l_n.item()]) / ACUM
        torch.nn.utils.clip_grad_norm_(params + [voz], 5.0)
        opt_voz.step()
        if not so_vetor:
            opt.step()
        passo += 1; hist.append(perdas)
        if passo % 10 == 0:
            h = np.mean(hist[-10:], 0)
            print(f"passo {passo} ({(time.time() - t0) / passo:.1f} s/passo) mel {h[0]:.3f} stft {h[1]:.3f} "
                  f"dur {h[2]:.3f} f0 {h[3]:.3f} n {h[4]:.3f}", flush=True)
    torch.save(dict(predictor=m.predictor.state_dict(), decoder=m.decoder.state_dict(), voz=voz.detach(),
                    passos=passo, perdas=np.mean(hist[-20:], 0).tolist() if hist else []), saida)
    print(f"fim: {passo} passos em {(time.time() - t0) / 60:.0f} min")
