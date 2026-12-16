"""Busca de voz sem estragar o vocoder: mistura dos vetores de voz que o Kokoro já tem, guiada pelo UTMOS.

Metade do vetor (0-127) é timbre -> mistura de vozes masculinas; metade (128-255) é prosódia -> só vozes pt-BR,
para manter o sotaque. Pesos = softmax de logits; otimizador CMA-ES (pacote cma). Frases de busca são do próprio
vozboa (nunca os textos de avaliação do canal), para não viciar a medida.

  python kft/busca.py <k> <minutos> <saida.json>          (uma máquina)
  python kft/busca.py juntar <pasta_jsons> <saida_pack.pt>  (reavalia os melhores em frases novas e escolhe)
"""
import glob, json, os, random, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C
from fon import fonemas

TIMBRE = ["pm_alex", "pm_santa", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
          "am_puck", "am_santa", "bm_daniel", "bm_fable", "bm_george", "bm_lewis", "em_alex", "em_santa", "hm_omega",
          "hm_psi", "im_nicola", "jm_kumo", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"]
PROSODIA = ["pm_alex", "pm_santa", "pf_dora"]

BUSCA = [
    "Hoje a partida começou diferente: ninguém quis falar primeiro.",
    "O Laranja andou pelo corredor sozinho, e isso chamou a atenção de todo mundo.",
    "Na primeira reunião, o Ciano jurou que estava na elétrica o tempo inteiro.",
    "Mas tinha um detalhe que ninguém percebeu... a porta estava trancada.",
    "E quando o corpo apareceu no refeitório, a confusão foi total.",
    "Será que o Rosa estava blefando? Ou ele realmente viu alguma coisa?",
    "Quatro tripulantes votaram no Amarelo, e ele foi expulso da nave.",
    "Só que o verdadeiro impostor continuava ali, sorrindo, esperando a próxima chance.",
]
NOVAS = [
    "Logo no começo, o Branco decidiu seguir o Preto de perto.",
    "A tarefa do escudo estava quase pronta quando as luzes se apagaram.",
    "Ninguém entendeu por que o Lima correu direto para a sala de comunicações.",
    "Foi aí que o Roxo apertou o botão de emergência.",
    "Ele tinha certeza absoluta: o assassino era o Marrom.",
    "Mas as provas não batiam, e a votação terminou empatada.",
    "Na rodada seguinte, mais dois tripulantes desapareceram sem deixar rastro.",
    "No fim, sobraram só três, e um deles estava mentindo.",
    "A tensão era tanta que dava para ouvir o barulho dos motores.",
    "E então, num movimento rápido, o impostor atacou de novo.",
    "Os tripulantes venceram por pouco, completando a última tarefa.",
    "Essa foi, sem dúvida, uma das partidas mais malucas até agora.",
]

_sess = []


def utmos(y):
    if not _sess:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
        _sess.append(ort.InferenceSession("utmos22_strong.onnx", so, providers=["CPUExecutionProvider"]))
    from scipy.signal import resample_poly
    x = resample_poly(np.asarray(y, np.float64), 2, 3)
    x = (x / (np.abs(x).max() + 1e-9) * 0.9).astype(np.float32)[None, :]
    s = _sess[0]
    return float(np.ravel(s.run(None, {s.get_inputs()[0].name: x})[0])[0])


def packs():
    return {n: torch.load(f"voices/{n}.pt", map_location="cpu").float() for n in set(TIMBRE + PROSODIA)}


def misturar(P, wt, wp):
    """Pack (510, 1, 256) misturado."""
    t = sum(w * P[n][..., :128] for w, n in zip(wt, TIMBRE))
    p = sum(w * P[n][..., 128:] for w, n in zip(wp, PROSODIA))
    return torch.cat([t, p], -1)


def softmax(z):
    z = np.asarray(z, np.float64); e = np.exp(z - z.max()); return e / e.sum()


def pesos(x):
    return softmax(x[:len(TIMBRE)]), softmax(x[len(TIMBRE):])


class Avaliador:
    def __init__(self):
        self.m = C.carregar_modelo().eval(); self.voc = C.vocab()

    def frase(self, pack, texto):
        ps = fonemas(texto)
        ids = C.tokens(ps, self.voc)
        voz = pack[min(len(ps), 509)]                     # como o Kokoro: vetor escolhido pelo tamanho da frase
        y, *_ = C.sintese_livre(self.m, ids, voz)
        return y.numpy()

    def nota(self, pack, textos):
        return float(np.mean([utmos(self.frase(pack, t)) for t in textos]))


def maquina(k, minutos, saida):
    import cma
    torch.set_num_threads(2)
    rng = np.random.default_rng(k)
    P = packs(); A = Avaliador()
    x0 = np.zeros(len(TIMBRE) + len(PROSODIA))
    x0[k % len(TIMBRE)] += 2.0                             # cada máquina começa puxando para uma voz diferente
    x0[len(TIMBRE) + (k % len(PROSODIA))] += 1.0
    x0 += rng.normal(0, 0.3, len(x0))
    es = cma.CMAEvolutionStrategy(x0, 1.0, {"popsize": 8, "seed": k + 1, "verbose": -9})
    fim = time.time() + minutos * 60
    hist = []
    ref = A.nota(misturar(P, *pesos(np.r_[np.eye(len(TIMBRE))[0] * 9, [9, 0, 0]])), BUSCA)
    print(f"máquina {k}: pm_alex puro = {ref:.3f}", flush=True)
    while time.time() < fim:
        xs = es.ask()
        notas = [A.nota(misturar(P, *pesos(x)), BUSCA) for x in xs]
        es.tell(xs, [-n for n in notas])
        for x, n in zip(xs, notas):
            hist.append((n, x.tolist()))
        melhor = max(hist)
        wt, wp = pesos(np.array(melhor[1]))
        top = sorted(zip(wt, TIMBRE), reverse=True)[:3]
        print(f"ger {es.countiter}: melhor {melhor[0]:.3f} | " + ", ".join(f"{n} {w:.2f}" for w, n in top)
              + f" | prosódia " + ", ".join(f"{n} {w:.2f}" for w, n in zip(wp, PROSODIA)), flush=True)
    hist.sort(reverse=True)
    json.dump(dict(k=k, ref=ref, melhores=hist[:6]), open(saida, "w"))


def juntar(pasta, saida):
    torch.set_num_threads(os.cpu_count())
    P = packs(); A = Avaliador()
    cands = []
    for f in glob.glob(os.path.join(pasta, "**", "*.json"), recursive=True):
        d = json.load(open(f)); cands += [(n, x) for n, x in d["melhores"][:3]]
    cands.sort(reverse=True)
    res = []
    base = A.nota(misturar(P, *pesos(np.r_[np.eye(len(TIMBRE))[0] * 9, [9, 0, 0]])), NOVAS)
    print(f"pm_alex puro em frases novas: {base:.3f}")
    for n, x in cands[:12]:
        nn = A.nota(misturar(P, *pesos(np.array(x))), NOVAS)
        wt, wp = pesos(np.array(x))
        top = sorted(zip(wt, TIMBRE), reverse=True)[:4]
        print(f"busca {n:.3f} -> novas {nn:.3f} | " + ", ".join(f"{t} {w:.2f}" for w, t in top)
              + " | " + ", ".join(f"{t} {w:.2f}" for w, t in zip(wp, PROSODIA)), flush=True)
        res.append((nn, x))
    res.sort(reverse=True)
    wt, wp = pesos(np.array(res[0][1]))
    pk = misturar(P, wt, wp)
    torch.save(pk, saida)
    pk.numpy().astype(np.float32).tofile(saida.replace(".pt", ".bin"))          # formato do celular (voz.py)
    json.dump(dict(nota_novas=res[0][0], base_novas=base, timbre=dict(zip(TIMBRE, wt.tolist())),
                   prosodia=dict(zip(PROSODIA, wp.tolist()))), open(saida.replace(".pt", ".json"), "w"), indent=1)
    print("escolhida:", res[0][0])


if __name__ == "__main__":
    if sys.argv[1] == "juntar":
        juntar(sys.argv[2], sys.argv[3])
    else:
        maquina(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
