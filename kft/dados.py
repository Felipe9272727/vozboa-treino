"""Prepara a parte k (de K) das falas do locutor 10107 para o ajuste fino forçado.

Para cada fala: fonemas (iguais aos do celular) -> tokens do Kokoro; o próprio Kokoro original sintetiza a frase
e serve de RÉGUA (sabemos a duração de cada token nele); DTW de MFCC entre a régua e a gravação real transporta
as fronteiras dos tokens para o tempo real. Mede F0 e N reais. Salva tudo num .pt.

  python kft/dados.py <k> <K> <saida.pt>
"""
import io, json, os, sys, time
import numpy as np, torch, soundfile as sf, pyarrow.parquet as pq
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C
sys.path.insert(0, os.path.join(C.AQUI, "..", "scripts"))
from fon import fonemas
import alinhar as al

BASE = "https://huggingface.co/datasets/freds0/cml_tts_dataset_portuguese/resolve/main/data/"
LOCUTOR = 10107


def calibrar(m, voc, voz, frases):
    """Confere se F0/N medidos aqui estão na mesma escala que o preditor do Kokoro usa."""
    pf, pn, mf, mn, rr = [], [], [], [], []
    for t in frases:
        ids = C.tokens(fonemas(t), voc)
        y, di, F0p, Np = C.sintese_livre(m, ids, voz)
        T = int(di.sum())
        f0 = C.ajustar(C.altura_F0(y.numpy()), 2 * T); n = C.ajustar(C.energia_N(y.numpy()), 2 * T)
        v = (f0 > 0) & (F0p > 50)
        pf += F0p[v].tolist(); mf += f0[v].tolist(); pn += Np.tolist(); mn += n.tolist()
        rr.append(rms_fala(y.numpy()))
    pf, mf, pn, mn = map(np.array, (pf, mf, pn, mn))
    a, b = np.polyfit(mn, pn, 1)
    print(f"calibração F0: preditor/medido mediana {np.median(pf / mf):.3f}; N: preditor ~ {a:.3f}*medido + {b:.3f} "
          f"(corr {np.corrcoef(mn, pn)[0, 1]:.3f}); volume típico do Kokoro (RMS da fala) {np.median(rr):.4f}", flush=True)
    return float(np.median(pf / mf)), float(a), float(b), float(np.median(rr))


def rms_fala(x):
    h = 600; n = len(x) // h
    r = np.sqrt((np.asarray(x[:n * h]).reshape(n, h) ** 2).mean(1))
    return float(np.sqrt((r[r > r.max() * 0.03] ** 2).mean()))


def fronteiras(y_regua, di, x_real):
    """Leva as fronteiras dos tokens (em quadros de 600) da régua para a gravação real via DTW."""
    A = al.mfcc(al.para16k(np.asarray(y_regua, np.float64), C.SR))
    B = al.mfcc(al.para16k(np.asarray(x_real, np.float64), C.SR))
    caminho, custo = al.dtw(A, B)
    if caminho is None:                         # durações incompatíveis (>2x): fala descartada
        return None, 9.9
    mapa = np.zeros(len(A))
    for i, j in caminho:
        mapa[i] = j if mapa[i] == 0 else min(mapa[i], j)
    mapa = np.maximum.accumulate(mapa)
    lim = np.concatenate([[0], np.cumsum(di.numpy())]) * C.QUADRO / C.SR        # segundos na régua
    idx = np.clip((lim / 0.01).astype(int), 0, len(A) - 1)
    t_real = mapa[idx] * 0.01
    t_real[0], t_real[-1] = 0.0, len(x_real) / C.SR
    return t_real, custo


def duracoes(t_real, T):
    q = np.round(np.maximum.accumulate(t_real) * C.SR / C.QUADRO).astype(int)
    q[0], q[-1] = 0, T
    d = np.diff(q)
    for _ in range(3):                         # cada token precisa de >= 1 quadro
        for i in np.where(d < 1)[0]:
            j = int(np.argmax(d)); d[j] -= 1 - d[i]; d[i] = 1
    return torch.LongTensor(d) if d.min() >= 1 and d.sum() == T else None


if __name__ == "__main__":
    k, K, saida = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(os.cpu_count())
    voc = C.vocab(); m = C.carregar_modelo().eval()
    voz = torch.load("pm_alex.pt")[60:200].mean(0)                 # régua: voz masculina pt-BR original
    cal = calibrar(m, voc, voz, ["Hoje as inteligências artificiais vão jogar mais uma partida.",
                                 "Ninguém confia em ninguém, e o Vermelho já está desconfiado do Azul.",
                                 "Quando a reunião começou, todo mundo ficou em silêncio por alguns segundos."])
    grupos = json.load(open(os.path.join(C.AQUI, "grupos_10107.json")))[k::K]
    itens, t0, rec = [], time.time(), 0
    arqs = {}
    for arq, rg in grupos:
        if arq not in arqs:
            import urllib.request
            os.system(f"curl -sSL --retry 5 -o {arq} {BASE}{arq}")
            arqs[arq] = pq.ParquetFile(arq)
        t = arqs[arq].read_row_group(rg, columns=["client_id", "transcript", "duration", "levenshtein", "audio"])
        for i in range(t.num_rows):
            if t["client_id"][i].as_py() != LOCUTOR or t["levenshtein"][i].as_py() < 0.95 or not (1.5 < t["duration"][i].as_py() < 15):
                continue
            tr = t["transcript"][i].as_py()
            x, sr = sf.read(io.BytesIO(t["audio"][i].as_py()["bytes"]), dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            if sr != C.SR: x = resample_poly(x, C.SR, sr).astype(np.float32)
            x = np.clip(x * (cal[3] / (rms_fala(x) + 1e-9)), -1, 1)      # mesmo volume que o Kokoro gera
            ps = fonemas(tr)
            ids = C.tokens(ps, voc)
            if ids.shape[1] > 510 or ids.shape[1] < 8:
                rec += 1; continue
            y, di, _, _ = C.sintese_livre(m, ids, voz)
            T = len(x) // C.QUADRO
            x = x[:T * C.QUADRO]
            t_real, custo = fronteiras(y, di, x)
            d = duracoes(t_real, T) if t_real is not None else None
            if d is None or custo > 0.6:
                rec += 1; continue
            f0 = C.ajustar(C.altura_F0(x), 2 * T); n = C.ajustar(C.energia_N(x), 2 * T)
            itens.append(dict(ids=ids[0].short(), dur=d.short(), f0=f0.half(), n=n.half(),
                              wav=torch.from_numpy((x * 32767).astype(np.int16)), texto=tr, custo=float(custo)))
            if len(itens) % 50 == 0:
                print(f"{len(itens)} falas prontas, {rec} recusadas, {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(itens=itens, calibracao=cal[:3], rms=cal[3]), saida)
    h = sum(len(it["wav"]) for it in itens) / C.SR / 3600
    print(f"parte {k}: {len(itens)} falas, {h:.2f} h, {rec} recusadas, {time.time() - t0:.0f}s")
