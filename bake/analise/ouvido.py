"""O "ouvido" do Claude: transforma áudio de fala em TEXTO que dá para entender sem escutar.

  python3 -I scripts/ouvido.py descrever arquivo.wav            # laudo de um áudio
  python3 -I scripts/ouvido.py medir pasta_ou_arquivos... --saida x.json   # medidas por arquivo (cache)
  python3 -I scripts/ouvido.py comparar A.json B.json           # "B comparado com A" em palavras

O que ele mede (tudo só com numpy, mais um juiz neural opcional):
  - ALTURA: mediana em Hz e nota musical, faixa da melodia em semitons, quão rápido a altura muda,
    contorno de cada frase como mini-gráfico (▁▂▃▄▅▆▇█) e se o fim cai ou sobe
  - RITMO: sílabas por segundo, pausas por minuto, tamanho médio das pausas
  - TIMBRE: brilho (centroide e alpha ratio), formantes F1-F3, até onde vai o agudo (banda útil)
  - QUALIDADE DA VOZ: HNR (limpidez), CPP (voz firme x soprosa/rouca), jitter/shimmer
    (micro-variações: zero demais = "perfeito demais", robótico; muito = rouco/tremido)
  - ARTEFATOS: estalos no meio de vogal, saltos bruscos de tom, emendas espectrais, ruído de fundo
  - NATURALIDADE (juiz neural): UTMOS22, nota de 1 a 5 que imita a média de ouvintes humanos
"""
import json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analisar_vozes as av

SR = av.SR            # 16 kHz para a análise
LIM_ESTALO = float(os.environ.get("OUVIDO_LIM_ESTALO", "18"))
LIM_EMENDA = float(os.environ.get("OUVIDO_LIM_EMENDA", "3.5"))
AQUI = os.path.dirname(os.path.abspath(__file__))
UTMOS = os.path.join(AQUI, "..", "modelos", "utmos", "utmos22_strong.onnx")
NOTAS = ["dó", "dó#", "ré", "ré#", "mi", "fá", "fá#", "sol", "sol#", "lá", "lá#", "si"]
BARRAS = "▁▂▃▄▅▆▇█"


def nota(hz):
    m = 69 + 12 * np.log2(hz / 440.0)
    k = int(round(m))
    return f"{NOTAS[k % 12]}{k // 12 - 1}"


def ler_sr(caminho, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", caminho, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def sr_original(caminho):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                          "-of", "csv=p=0", caminho], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 0


# ------------------------------------------------------------------ juiz neural
_sess = [None]


def utmos(x16):
    if not os.path.exists(UTMOS):
        return None
    if _sess[0] is None:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
        _sess[0] = ort.InferenceSession(UTMOS, so, providers=["CPUExecutionProvider"])
    s = _sess[0]
    x = (x16 / (np.abs(x16).max() + 1e-9) * 0.9).astype(np.float32)[None, :]
    return float(np.ravel(s.run(None, {s.get_inputs()[0].name: x})[0])[0])


# ------------------------------------------------------------------ medidas extras
def cpp(fr_v):
    """Cepstral peak prominence (dB) — alto = voz firme e limpa; baixo = soprosa, rouca ou ruidosa."""
    out = []
    q = np.arange(fr_v.shape[1]) / SR
    for f in fr_v:
        esp = 20 * np.log10(np.abs(np.fft.fft(f * np.hanning(len(f)))) + 1e-9)
        cep = 20 * np.log10(np.abs(np.fft.ifft(esp)) + 1e-9)
        a, b = int(SR / 300), int(SR / 60)
        k = a + int(np.argmax(cep[a:b]))
        linha = np.polyfit(q[a:b], cep[a:b], 1)
        out.append(cep[k] - np.polyval(linha, q[k]))
    return float(np.median(out)) if out else 0.0


def estalos(x, voz_quadros):
    """Transientes agudos isolados (estalo/emenda): energia acima de 5 kHz em blocos de 1 ms que salta
    >18 dB sobre a vizinhança de 30 ms, dentro de trechos sonoros. Por minuto de fala sonora."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, 5000, "highpass", fs=SR, output="sos")
    h = sosfilt(sos, x)
    b = 16
    nb = len(h) // b
    e = 10 * np.log10((h[:nb * b].reshape(nb, b) ** 2).mean(1) + 1e-12)
    v = np.repeat(voz_quadros, av.HOP // b)[:nb]
    v = np.pad(v, (0, nb - len(v)))
    if v.sum() < 50:
        return 0.0
    viz = np.maximum(np.r_[e[3:], [e[-1]] * 3], np.r_[[e[0]] * 3, e[:-3]])   # vizinhos a ±3 ms
    pico = (e - viz > LIM_ESTALO) & v
    pico &= np.r_[True, ~pico[:-1]]                  # conta cada estalo uma vez
    return float(pico.sum() / max(v.sum() * b / SR / 60, 1e-3))


def banda_util(x_orig, sr):
    """Frequência acima da qual o espectro médio fica 45 dB abaixo do pico (som 'abafado' x 'aberto')."""
    if sr <= 0 or len(x_orig) < 4096:
        return 0.0
    n = 2048
    fr = av.quadros(x_orig, n, n // 2)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    fr = fr[db > db.max() - 30]
    P = 10 * np.log10((np.abs(np.fft.rfft(fr * np.hanning(n), axis=1)) ** 2).mean(0) + 1e-12)
    P = np.convolve(P, np.ones(9) / 9, "same")
    f = np.fft.rfftfreq(n, 1 / sr)
    acima = np.where(P > P.max() - 45)[0]
    return float(f[acima[-1]]) if len(acima) else 0.0


def frases_contorno(f0, voz, fala):
    """Divide em frases pelas pausas >= 250 ms; devolve [(ini_s, fim_s, curva_st)]."""
    out, ini, sil = [], None, 0
    for i in range(len(fala)):
        if fala[i]:
            if ini is None:
                ini = i
            sil = 0
        elif ini is not None:
            sil += 1
            if sil >= 25:
                out.append((ini, i - sil + 1)); ini = None; sil = 0
    if ini is not None:
        out.append((ini, len(fala)))
    res = []
    for a, b in out:
        if b - a < 30:
            continue
        v = voz[a:b]; ff = f0[a:b]
        if v.sum() < 10:
            continue
        st = np.where(v, 12 * np.log2(np.maximum(ff, 1) / 100.0), np.nan)
        res.append((a / 100, b / 100, st))
    return res


def mini_grafico(st, larg=28):
    pts = np.array_split(st, larg)
    vals = [np.nanmedian(p) if np.any(~np.isnan(p)) else np.nan for p in pts]
    v = np.array(vals); ok = ~np.isnan(v)
    if ok.sum() < 2:
        return ""
    lo, hi = np.nanmin(v), np.nanmax(v)
    s = ""
    for k in range(len(v)):
        s += " " if not ok[k] else BARRAS[int(round((v[k] - lo) / max(hi - lo, 1e-6) * 7))]
    return s + f"  ({hi - lo:.1f} st)"


def medir(caminho, com_utmos=True, contorno=False):
    m = av.medir(caminho)
    if m is None:
        return None
    x = av.ler(caminho)
    x = x / (np.abs(x).max() + 1e-9)
    fr = av.quadros(x)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    fala = db > db.max() - 35
    f0, ap = av.yin(fr * np.hanning(av.WIN))
    voz = (f0 > 0) & fala
    med = np.median(f0[voz]); voz &= (f0 > med / 1.8) & (f0 < med * 1.8)
    # pausas
    pausas, run = [], 0
    ativos = np.where(fala)[0]
    for v in fala[ativos[0]:ativos[-1] + 1]:
        if not v:
            run += 1
        else:
            if run >= 15:
                pausas.append(run / 100)
            run = 0
    dur_fala = (ativos[-1] - ativos[0] + 1) / 100
    m["pausas_min"] = len(pausas) / max(dur_fala / 60, 1e-3)
    m["pausa_media_s"] = float(np.mean(pausas)) if pausas else 0.0
    # saltos de tom dentro de trechos sonoros contínuos (exclui erro de oitava)
    st = 12 * np.log2(np.maximum(f0, 1) / 100)
    par = voz[1:] & voz[:-1]
    n_saltos = 0
    for i in range(4, len(st) - 4):
        if voz[i - 4:i + 4].all():
            d = abs(np.median(st[i:i + 4]) - np.median(st[i - 4:i]))
            if d > 3.0 and abs(d - 12) > 2 and abs(st[i] - st[i - 1]) > 2.0:
                n_saltos += 1
    m["saltos_tom_min"] = float(n_saltos / max(voz.sum() / 100 / 60, 1e-3))
    # emendas espectrais: mudança brusca do espectro (log-mel) entre quadros sonoros vizinhos
    try:
        import alinhar as al
        M = al.mfcc(x, 13, False)
    except Exception:
        M = None
    if M is None:
        m['emendas_min'] = None
        M = np.zeros((2, 13))
    k = min(len(M), len(voz))
    dm = np.linalg.norm(np.diff(M[:k], axis=0), axis=1)
    pv = (voz[1:k] & voz[:k - 1])
    n_em = 0
    for i in range(5, len(dm) - 5):
        if pv[i - 4:i + 5].all():
            viz = np.median(np.r_[dm[i - 4:i - 1], dm[i + 2:i + 5]])
            if dm[i] > LIM_EMENDA * viz and dm[i] > np.median(dm[pv]):
                n_em += 1
    m["emendas_min"] = float(n_em / max(pv.sum() / 100 / 60, 1e-3))
    m["estalos_min"] = estalos(x, voz)
    m["cpp_db"] = cpp(fr[voz][::4])
    m["ruido_fundo_db"] = float(np.percentile(db[~fala], 50) - np.percentile(db[fala], 90)) if (~fala).sum() > 5 else -60.0
    sr0 = sr_original(caminho)
    m["sr_orig"] = sr0
    m["banda_hz"] = banda_util(ler_sr(caminho, sr0), sr0) if sr0 else 0.0
    if com_utmos:
        m["utmos"] = utmos(x)
    if contorno:
        m["_frases"] = frases_contorno(f0, voz, fala)
    m.pop("curva_f0", None); m.pop("curva_db", None)
    return m


# ------------------------------------------------------------------ texto
def descrever_valores(m):
    L = []
    hz = m["f0_med_hz"]
    tipo = "bem grave" if hz < 95 else "grave" if hz < 115 else "médio-grave" if hz < 135 else "médio" if hz < 165 else "agudo para homem"
    L.append(f"ALTURA: {hz:.0f} Hz (~{nota(hz)}), {tipo}. Melodia cobre {m['f0_faixa_st']:.1f} semitons "
             f"({'monótona' if m['f0_faixa_st'] < 5 else 'contida' if m['f0_faixa_st'] < 8 else 'expressiva' if m['f0_faixa_st'] < 12 else 'muito cantada'}); "
             f"a altura se move {m['f0_vel_st_s']:.0f} st/s ({'parada' if m['f0_vel_st_s'] < 12 else 'viva' if m['f0_vel_st_s'] < 30 else 'nervosa/tremida'}).")
    L.append(f"RITMO: {m['silabas_s']:.1f} sílabas/s ({'lento' if m['silabas_s'] < 3.8 else 'normal' if m['silabas_s'] < 5.2 else 'rápido'}), "
             f"{m['pausas_min']:.0f} pausas/min com média de {m['pausa_media_s'] * 1000:.0f} ms.")
    L.append(f"TIMBRE: centroide {m['centroide_hz']:.0f} Hz, alpha {m['alpha_db']:.1f} dB "
             f"({'escuro/aveludado' if m['alpha_db'] < -14 else 'equilibrado' if m['alpha_db'] < -8 else 'brilhante/presente'}); "
             f"formantes F1 {m.get('F1', 0):.0f} / F2 {m.get('F2', 0):.0f} / F3 {m.get('F3', 0):.0f} Hz; "
             f"agudos até ~{m['banda_hz'] / 1000:.1f} kHz (arquivo a {m['sr_orig'] / 1000:.1f} kHz).")
    jit, shi = m.get("jitter_pct", 0), m.get("shimmer_pct", 0)
    micro = "perfeita demais (cheiro de máquina)" if jit < 0.35 and shi < 2 else "natural" if jit < 1.5 else "irregular/rouca"
    L.append(f"VOZ: HNR {m['hnr_db']:.1f} dB, CPP {m['cpp_db']:.1f} dB ({'firme' if m['cpp_db'] > 14 else 'um pouco soprosa' if m['cpp_db'] > 10 else 'soprosa/ruidosa'}); "
             f"jitter {jit:.2f}% / shimmer {shi:.1f}% -> micro-variação {micro}.")
    L.append(f"ARTEFATOS: {m['saltos_tom_min']:.1f} saltos bruscos de tom/min, ruído de fundo {m['ruido_fundo_db']:.0f} dB abaixo da fala.")
    if m.get("utmos") is not None:
        u = m["utmos"]
        L.append(f"NATURALIDADE (UTMOS): {u:.2f}/5 ({'robótico' if u < 2.5 else 'sintético perceptível' if u < 3.3 else 'bom' if u < 3.9 else 'muito natural' if u < 4.3 else 'excelente'}).")
    return L


def descrever(caminho):
    m = medir(caminho, contorno=True)
    if m is None:
        return "sem fala detectável"
    L = [f"== {os.path.basename(caminho)} ({m['dur']:.1f} s) =="] + descrever_valores(m)
    for k, (a, b, st) in enumerate(m["_frases"][:12]):
        v = st[~np.isnan(st)]
        fim = v[-5:].mean() - v[max(0, len(v) - 20):len(v) - 5].mean() if len(v) > 20 else 0
        mov = "cai" if fim < -1 else "sobe (pergunta/suspense)" if fim > 1 else "fica plana"
        L.append(f"  frase {k + 1} [{a:.1f}-{b:.1f}s] {mini_grafico(st)}  fim {mov} ({fim:+.1f} st)")
    return "\n".join(L)


CHAVES = [("utmos", "naturalidade UTMOS", "+", 0.1), ("f0_med_hz", "altura (Hz)", "", 5), ("f0_faixa_st", "faixa da melodia (st)", "", 1),
          ("f0_vel_st_s", "movimento da altura (st/s)", "", 3), ("silabas_s", "sílabas/s", "", 0.3),
          ("pausas_min", "pausas/min", "", 3), ("pausa_media_s", "pausa média (s)", "", 0.05),
          ("alpha_db", "brilho alpha (dB)", "", 1.5), ("centroide_hz", "centroide (Hz)", "", 100),
          ("banda_hz", "agudos até (Hz)", "", 800), ("hnr_db", "HNR limpidez (dB)", "", 1.5), ("cpp_db", "CPP firmeza (dB)", "", 1),
          ("jitter_pct", "jitter (%)", "", 0.2), ("shimmer_pct", "shimmer (%)", "", 1),
          ("saltos_tom_min", "saltos de tom/min", "-", 3), ("ruido_fundo_db", "ruído de fundo (dB rel.)", "-", 4)]
# estalos_min e emendas_min continuam medidos, mas NÃO entram no veredito: na calibração (narrador real x Kokoro x
# concatenação x Gabriel) não separaram humano de máquina — o narrador real "estalava" mais que o Kokoro.


def resumo(medidas):
    r = {}
    for ch, *_ in CHAVES:
        v = [m[ch] for m in medidas.values() if m and m.get(ch) is not None]
        if v:
            r[ch] = (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)))
    return r


def comparar(A, B, nome_a="A", nome_b="B"):
    ra, rb = resumo(A), resumo(B)
    L = [f"{'medida':28s} {nome_a:>14s} {nome_b:>14s}   leitura"]
    for ch, rot, bom, limiar in CHAVES:
        if ch not in ra or ch not in rb:
            continue
        a, b = ra[ch][0], rb[ch][0]; d = b - a
        if abs(d) < limiar:
            ler = "igual"
        elif bom == "+":
            ler = f"{nome_b} MELHOR" if d > 0 else f"{nome_b} PIOR"
        elif bom == "-":
            ler = f"{nome_b} PIOR" if d > 0 else f"{nome_b} MELHOR"
        else:
            ler = "maior" if d > 0 else "menor"
        L.append(f"{rot:28s} {a:14.2f} {b:14.2f}   {ler} ({d:+.2f})")
    return "\n".join(L)


def medir_lista(arqs, saida, com_utmos=True):
    cache = json.load(open(saida)) if os.path.exists(saida) else {}
    for i, a in enumerate(arqs):
        if a in cache:
            continue
        try:
            cache[a] = medir(a, com_utmos)
        except Exception as e:  # noqa: BLE001
            cache[a] = None; print("erro", a, e, file=sys.stderr)
        if (i + 1) % 10 == 0:
            tmp = saida + ".tmp"; json.dump(cache, open(tmp, "w")); os.replace(tmp, saida)
            print(f"{i + 1}/{len(arqs)}", flush=True)
    tmp = saida + ".tmp"; json.dump(cache, open(tmp, "w")); os.replace(tmp, saida)
    return cache


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "descrever":
        for a in sys.argv[2:]:
            print(descrever(a)); print()
    elif cmd == "medir":
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        saida = sys.argv[sys.argv.index("--saida") + 1]; args.remove(saida)
        arqs = []
        for a in args:
            arqs += sorted(os.path.join(a, f) for f in os.listdir(a) if f.endswith((".mp3", ".wav"))) if os.path.isdir(a) else [a]
        medir_lista(arqs, saida, "--sem-utmos" not in sys.argv)
    elif cmd == "comparar":
        A, B = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
        print(comparar(A, B, os.path.basename(sys.argv[2])[:-5][:14], os.path.basename(sys.argv[3])[:-5][:14]))
