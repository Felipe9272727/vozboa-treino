"""Diagnóstico: de onde vem a piora? Combina peças (preditor+voz[128:] / decodificador+voz[:128]) da base e de um ponto,
e também testa uma máquina sozinha (sem média). Gera wavs com as frases de media.py e imprime estatísticas."""
import os, sys
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comum as C
from media import FRASES, base_estado
from fon import fonemas

def carregar(est, P, Dd):
    m = C.carregar_modelo().eval()
    b = base_estado()
    m.predictor.load_state_dict((est if P else b)["predictor"]); m.decoder.load_state_dict((est if Dd else b)["decoder"])
    v = b["voz"].clone()
    if P: v[:, 128:] = est["voz"][:, 128:]
    if Dd: v[:, :128] = est["voz"][:, :128]
    return m, v

if __name__ == "__main__":
    saida = sys.argv[1]; pontos = sys.argv[2:]
    voc = C.vocab(); b = base_estado()
    print("voz base: norma %.3f  |  dec %.3f  pros %.3f" % (b["voz"].norm(), b["voz"][:, :128].norm(), b["voz"][:, 128:].norm()))
    for nome_pt in pontos:
        est = torch.load(nome_pt, map_location="cpu")
        nome = os.path.splitext(os.path.basename(nome_pt))[0]
        dv = est["voz"] - b["voz"]
        print(f"{nome}: voz norma {est['voz'].norm():.3f}; mudança dec {dv[:, :128].norm():.3f} pros {dv[:, 128:].norm():.3f}")
        for parte in ("predictor", "decoder"):
            num = sum(((est[parte][k].float() - b[parte][k].float()) ** 2).sum() for k in b[parte] if torch.is_floating_point(b[parte][k]))
            den = sum((b[parte][k].float() ** 2).sum() for k in b[parte] if torch.is_floating_point(b[parte][k]))
            print(f"   {parte}: mudança relativa dos pesos {float((num / den) ** 0.5):.4f}")
        combos = {"P1D1": (1, 1), "P1D0": (1, 0), "P0D1": (0, 1)} if nome == "media" else {"P1D1": (1, 1)}
        for cn, (P, Dd) in combos.items():
            m, v = carregar(est, P, Dd)
            os.makedirs(os.path.join(saida, f"{nome}_{cn}"), exist_ok=True)
            for i, f in enumerate(FRASES):
                y, di, F0p, Np = C.sintese_livre(m, C.tokens(fonemas(f), voc), v)
                sf.write(os.path.join(saida, f"{nome}_{cn}", f"f{i}.wav"), (y / y.abs().max() * 0.9).numpy(), C.SR)
                if i == 0:
                    f0 = F0p[F0p > 50]
                    print(f"   {cn}: dur {int(di.sum())} quadros, F0 prev mediana {f0.median():.0f} Hz desvio {f0.std():.0f}, N média {Np.mean():.2f}, pico {y.abs().max():.3f}")
    m, v = carregar(b, 0, 0)
    os.makedirs(os.path.join(saida, "base"), exist_ok=True)
    for i, f in enumerate(FRASES):
        y, di, F0p, Np = C.sintese_livre(m, C.tokens(fonemas(f), voc), v)
        sf.write(os.path.join(saida, "base", f"f{i}.wav"), (y / y.abs().max() * 0.9).numpy(), C.SR)
        if i == 0:
            f0 = F0p[F0p > 50]
            print(f"   base: dur {int(di.sum())} quadros, F0 prev mediana {f0.median():.0f} Hz desvio {f0.std():.0f}, N média {Np.mean():.2f}")
