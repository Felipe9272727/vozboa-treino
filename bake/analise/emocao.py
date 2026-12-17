"""Partitura de emoção: transforma a fala em texto legível (altura, energia, ritmo, pausas por frase).

uso: python3 scripts/emocao.py <nome> <saida_dir> <lista.json>
  lista.json = [{"arquivo": caminho, "texto": "..."}...] na ordem da narração.
Gera em <saida_dir>:
  partitura.txt  — por trecho e por frase falada (separada por pausas >= 200 ms)
  quadros.csv    — trecho, t_s, altura_st (rel. à mediana do locutor; vazio = surdo), energia_db (rel. ao pico do trecho)
  silabas.csv    — trecho, t_s, altura_st, energia_db de cada núcleo silábico (para achar ênfases)
Leve: numpy + ffmpeg, um processo só.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analisar_vozes as av

BARRAS = "▁▂▃▄▅▆▇█"


def grafico(v, larg=32, lo=None, hi=None):
    pts = np.array_split(v, max(1, min(larg, len(v))))
    vals = np.array([np.nanmedian(p) if np.any(~np.isnan(p)) else np.nan for p in pts])
    ok = ~np.isnan(vals)
    if ok.sum() < 2:
        return ""
    lo = np.nanmin(vals) if lo is None else lo
    hi = np.nanmax(vals) if hi is None else hi
    return "".join(" " if not ok[k] else BARRAS[int(np.clip(round((vals[k] - lo) / max(hi - lo, 1e-6) * 7), 0, 7))]
                   for k in range(len(vals)))


def analisar(caminho):
    x = av.ler(caminho)
    x = x / (np.abs(x).max() + 1e-9)
    fr = av.quadros(x)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    fala = db > db.max() - 35
    f0, _ = av.yin(fr * np.hanning(av.WIN))
    voz = (f0 > 0) & fala
    if voz.sum() > 10:
        med = np.median(f0[voz]); voz &= (f0 > med / 1.8) & (f0 < med * 1.8)
    try:
        nucleos = [float(p) * 0.005 for p in av.silabas(x, voz)]   # picos vêm em passos de 5 ms
    except Exception:
        nucleos = []
    return x, f0, voz, fala, db, nucleos


def frases(fala, min_sil=20):
    out, ini, sil = [], None, 0
    for i in range(len(fala)):
        if fala[i]:
            if ini is None: ini = i
            sil = 0
        elif ini is not None:
            sil += 1
            if sil >= min_sil:
                out.append((ini, i - sil + 1)); ini = None; sil = 0
    if ini is not None:
        out.append((ini, len(fala)))
    return [(a, b) for a, b in out if b - a >= 15]


def main():
    nome, saida, lista = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
    os.makedirs(saida, exist_ok=True)
    dados = []
    for k, it in enumerate(lista):
        dados.append((it, analisar(it["arquivo"])))
        print(f"{k + 1}/{len(lista)}", flush=True)
    todos = np.concatenate([f0[voz] for _, (_, f0, voz, *_r) in dados if voz.any()])
    ref = np.median(todos)
    P = [f"PARTITURA DE EMOÇÃO — {nome}",
         f"Altura de referência (mediana do locutor): {ref:.1f} Hz. Alturas em semitons (st) relativos a ela; +12 = uma oitava acima.",
         "Energia em dB relativa ao pico do trecho (0 = mais forte). Pausas = silêncios >= 200 ms dentro do trecho.",
         "Gráficos: ▁ baixo … █ alto; altura na escala comum −6..+10 st para dar para comparar trechos.", ""]
    Q = ["trecho,t_s,altura_st,energia_db"]; S = ["trecho,t_s,altura_st,energia_db"]
    for k, (it, (x, f0, voz, fala, db, nuc)) in enumerate(dados, 1):
        st = np.where(voz, 12 * np.log2(np.maximum(f0, 1) / ref), np.nan)
        dbr = db - db.max()
        dur = len(x) / av.SR
        fs = frases(fala)
        sil = len(nuc) / max(1e-6, fala.sum() / 100) if len(nuc) else float("nan")
        P.append(f"### Trecho {k} ({dur:.2f} s) — \"{it['texto']}\"")
        P.append(f"  geral: altura mediana {np.nanmedian(st):+.1f} st, faixa (p5–p95) {np.nanpercentile(st, 5):+.1f}..{np.nanpercentile(st, 95):+.1f} st, "
                 f"energia média na fala {np.mean(dbr[fala]):.1f} dB, {sil:.1f} sílabas/s, {len(fs)} frase(s) falada(s)")
        P.append(f"  altura : {grafico(st, 48, -6, 10)}")
        P.append(f"  energia: {grafico(np.where(fala, dbr, np.nan), 48, -30, 0)}")
        ant = None
        for j, (a, b) in enumerate(fs, 1):
            s = st[a:b]; ok = ~np.isnan(s)
            if ok.sum() < 5: continue
            n = len(s); t1, t3 = s[: n // 3], s[2 * n // 3:]
            ini, fim = np.nanmedian(t1) if np.any(~np.isnan(t1)) else np.nan, np.nanmedian(t3) if np.any(~np.isnan(t3)) else np.nan
            ult = s[~np.isnan(s)][-15:]
            final = "sobe no fim" if len(ult) > 4 and ult[-3:].mean() - ult[:3].mean() > 1.5 else "cai no fim" if len(ult) > 4 and ult[:3].mean() - ult[-3:].mean() > 1.5 else "fim plano"
            pausa = f"pausa antes {(a - ant) * 10:.0f} ms; " if ant is not None else ""
            nn = sum(1 for p in nuc if a / 100 <= p <= b / 100) if len(nuc) else 0
            P.append(f"   frase {j} [{a / 100:.2f}–{b / 100:.2f} s, {(b - a) / 100:.2f} s] {pausa}altura {np.nanmedian(s):+.1f} st "
                     f"(início {ini:+.1f} → fim {fim:+.1f}, {final}), faixa {np.nanmax(s) - np.nanmin(s):.1f} st, "
                     f"energia {np.mean(dbr[a:b]):.1f} dB, ~{nn / max((b - a) / 100, 1e-6):.1f} síl/s  {grafico(s, 24, -6, 10)}")
            ant = b
        P.append("")
        for i in range(0, len(st), 2):
            Q.append(f"{k},{i / 100:.2f},{'' if np.isnan(st[i]) else f'{st[i]:.2f}'},{dbr[i]:.1f}")
        for p in nuc:
            i = min(int(p * 100), len(st) - 1)
            S.append(f"{k},{p:.3f},{'' if np.isnan(st[i]) else f'{st[i]:.2f}'},{dbr[i]:.1f}")
    open(os.path.join(saida, "partitura.txt"), "w").write("\n".join(P))
    open(os.path.join(saida, "quadros.csv"), "w").write("\n".join(Q))
    open(os.path.join(saida, "silabas.csv"), "w").write("\n".join(S))
    print("ok", saida)


if __name__ == "__main__":
    main()
