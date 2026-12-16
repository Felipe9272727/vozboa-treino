"""Extrai referências brasileiras reais (CML-TTS, CC BY 4.0): locutores masculinos, falas limpas de 6-11 s.
Gera refs_br/<id>.wav + refs_br/<id>.txt (transcrição) para os N locutores com mais material,
e humanos_br/<id>/f*.wav (5 falas) para calibrar o ouvido."""
import io, os, json, numpy as np, soundfile as sf, pyarrow.parquet as pq, urllib.request, pyworld as pw
from collections import defaultdict
B = "https://huggingface.co/datasets/freds0/cml_tts_dataset_portuguese/resolve/main/data/"
falas = defaultdict(list)
for nome in ["dev-00000-of-00001.parquet", "test-00000-of-00001.parquet"]:
    if not os.path.exists(nome): urllib.request.urlretrieve(B + nome, nome)
    for r in pq.read_table(nome, columns=["duration", "levenshtein", "client_id", "transcript", "audio"]).to_pylist():
        if 3 <= r["duration"] <= 12 and r["levenshtein"] >= 0.95:
            falas[r["client_id"]].append(r)
def f0m(x, sr):
    f0, _ = pw.dio(np.asarray(x, np.float64), sr, frame_period=10); f0 = f0[f0 > 0]
    return float(np.median(f0)) if len(f0) else 0
masc = []
for c, L in falas.items():
    if len(L) < 8: continue
    x, sr = sf.read(io.BytesIO(L[0]["audio"]["bytes"]))
    f = f0m(x, sr)
    if 70 < f < 160: masc.append((len(L), c, round(f)))
masc.sort(reverse=True)
print("masculinos (n, id, Hz):", masc)
os.makedirs("refs_br", exist_ok=True); os.makedirs("humanos_br", exist_ok=True); info = {}
for n, c, f in masc[:8]:
    L = sorted(falas[c], key=lambda r: -r["levenshtein"])
    longas = [r for r in L if 6 <= r["duration"] <= 11] or L
    r = longas[0]; x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
    sf.write(f"refs_br/{c}.wav", x, sr); open(f"refs_br/{c}.txt", "w").write(r["transcript"])
    d = f"humanos_br/humano_{c}"; os.makedirs(d, exist_ok=True)
    for i, r2 in enumerate([r2 for r2 in L if r2 is not r][:5]):
        y, sr2 = sf.read(io.BytesIO(r2["audio"]["bytes"])); sf.write(f"{d}/f{i+1}.wav", y, sr2)
        open(f"{d}/f{i+1}.txt", "w").write(r2["transcript"])
    info[c] = {"hz": f, "n": n}
json.dump(info, open("refs_br/info.json", "w"), indent=1)
