"""Junta as 16 máquinas: média dos pesos (com passo externo tipo DiLoCo/Nesterov) e gera amostras de avaliação.

  python kft/media.py <pasta com os .pt das máquinas> <ponto_anterior.pt|base> <saida.pt> <pasta_amostras>
"""
import glob, os, sys
import numpy as np, torch, soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C
sys.path.insert(0, os.path.join(C.AQUI, "..", "scripts"))
from fon import fonemas

FRASES = [
    "Vinte inteligências artificiais trancadas numa nave. Quatro são impostoras.",
    "O Verde, que é o Rastreador, segue o Vermelho pelo mapa... e, no Reator, a Marrom falsa mata o Verde.",
    "Ninguém esperava por isso. Na reunião, todo mundo começou a acusar todo mundo.",
    "Será que o Azul estava mentindo desde o começo? A resposta veio no último segundo.",
    "E foi assim que a partida terminou: com uma vitória que ninguém conseguiu explicar.",
]


def base_estado():
    m = C.carregar_modelo()
    return dict(predictor=m.predictor.state_dict(), decoder=m.decoder.state_dict(),
                voz=torch.load("pm_alex.pt")[60:200].mean(0))


if __name__ == "__main__":
    pasta, anterior, saida, amostras = sys.argv[1:5]
    arqs = sorted(glob.glob(os.path.join(pasta, "**", "*.pt"), recursive=True))
    ests = [torch.load(a, map_location="cpu") for a in arqs]
    print(len(ests), "máquinas;", "passos:", [e["passos"] for e in ests])
    print("perdas finais (mel stft dur f0 n):", np.round(np.mean([e["perdas"] for e in ests if e["perdas"]], 0), 3))
    ant = base_estado() if anterior == "base" else torch.load(anterior, map_location="cpu")
    novo = {}
    for parte in ("predictor", "decoder"):
        novo[parte] = {}
        for k, v0 in ant[parte].items():
            if not torch.is_floating_point(v0):
                novo[parte][k] = ests[0][parte][k]; continue
            novo[parte][k] = torch.stack([e[parte][k].float() for e in ests]).mean(0)
    novo["voz"] = torch.stack([e["voz"] for e in ests]).mean(0)
    torch.save(novo, saida)
    # amostras com síntese livre (como no celular)
    m = C.carregar_modelo().eval()
    m.predictor.load_state_dict(novo["predictor"]); m.decoder.load_state_dict(novo["decoder"])
    voc = C.vocab()
    os.makedirs(amostras, exist_ok=True)
    for i, f in enumerate(FRASES):
        y, *_ = C.sintese_livre(m, C.tokens(fonemas(f), voc), novo["voz"])
        sf.write(os.path.join(amostras, f"frase{i}.wav"), (y / y.abs().max() * 0.9).numpy(), C.SR)
    print("amostras em", amostras)
