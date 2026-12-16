"""Ranking de locutores do CML-TTS pt (CC BY 4.0) por naturalidade (UTMOS22) — roda no GitHub Actions.
Cada máquina processa alguns arquivos parquet; saída: JSON por locutor com horas, altura e notas."""
import io, json, os, random, subprocess, sys, time
import numpy as np, pyarrow.parquet as pq, onnxruntime as ort, soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analisar_vozes as av

BASE = "https://huggingface.co/datasets/freds0/cml_tts_dataset_portuguese/resolve/main/data/"
POR_LOCUTOR = 12

so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
sess = ort.InferenceSession("utmos22_strong.onnx", so, providers=["CPUExecutionProvider"])


def nota(x16):
    x = (x16 / (np.abs(x16).max() + 1e-9) * 0.9).astype(np.float32)[None, :]
    return float(np.ravel(sess.run(None, {sess.get_inputs()[0].name: x})[0])[0])


def altura(x16):
    fr = av.quadros(x16 / (np.abs(x16).max() + 1e-9))
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    f0, _ = av.yin(fr * np.hanning(av.WIN))
    v = (f0 > 0) & (db > db.max() - 35)
    return float(np.median(f0[v])) if v.sum() > 10 else 0.0


def processar(arq, out):
    subprocess.run(["curl", "-sSL", "--retry", "5", "-o", "p.parquet", BASE + arq], check=True)
    t = pq.read_table("p.parquet", columns=["client_id", "duration", "levenshtein"]).to_pandas()
    horas = t.groupby("client_id")["duration"].sum() / 3600
    boas = t[(t.levenshtein > 0.95) & (t.duration > 3) & (t.duration < 12)]
    random.seed(arq)
    escolha = {}
    for cid, g in boas.groupby("client_id"):
        escolha[int(cid)] = sorted(random.sample(list(g.index), min(POR_LOCUTOR, len(g))))
    linhas = sorted(i for v in escolha.values() for i in v)
    pf = pq.ParquetFile("p.parquet")
    pos, alvo = 0, set(linhas)
    notas = {}
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg, columns=["client_id", "audio"])
        n = tb.num_rows
        for k in range(n):
            if pos + k in alvo:
                cid = int(tb["client_id"][k].as_py())
                a = tb["audio"][k].as_py()
                x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float64")
                if x.ndim > 1: x = x.mean(1)
                x16 = resample_poly(x, 2, 3) if sr == 24000 else resample_poly(x, 16000, sr)
                notas.setdefault(cid, []).append((nota(x16), altura(x16)))
        pos += n
    for cid, v in notas.items():
        r = out.setdefault(str(cid), {"horas": 0.0, "notas": [], "f0": []})
        r["horas"] += float(horas.get(cid, 0)); r["notas"] += [a for a, _ in v]; r["f0"] += [b for _, b in v]
    os.remove("p.parquet")


if __name__ == "__main__":
    arqs = sys.argv[1].split(",")
    out = {}
    for a in arqs:
        t0 = time.time(); processar(a, out); print(a, "ok", f"{time.time() - t0:.0f}s", len(out), "locutores", flush=True)
    json.dump(out, open(sys.argv[2], "w"))
