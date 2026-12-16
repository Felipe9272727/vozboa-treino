"""Separa fala humana real pt-BR (CML-TTS, CC BY 4.0) em: referência (vários locutores masculinos)
e 'humano_X' (locutores que ficam de fora, usados para calibrar o ouvido: precisam tirar nota alta)."""
import io, os, sys, numpy as np, soundfile as sf, pyarrow.parquet as pq, urllib.request
from collections import defaultdict
B = "https://huggingface.co/datasets/freds0/cml_tts_dataset_portuguese/resolve/main/data/"
falas = defaultdict(list)
for nome in ["dev-00000-of-00001.parquet", "test-00000-of-00001.parquet"]:
    if not os.path.exists(nome): urllib.request.urlretrieve(B + nome, nome)
    t = pq.read_table(nome, columns=["duration", "levenshtein", "client_id", "audio"]).to_pylist()
    for r in t:
        if 3 <= r["duration"] <= 12 and r["levenshtein"] >= 0.9:
            falas[r["client_id"]].append(r["audio"]["bytes"])
def f0_mediana(x, sr):
    import pyworld as pw
    f0, _ = pw.dio(x.astype(np.float64), sr, frame_period=10); f0 = f0[f0 > 0]
    return float(np.median(f0)) if len(f0) else 0
masc = []
for c, L in falas.items():
    if len(L) < 10: continue
    x, sr = sf.read(io.BytesIO(L[0])); f = f0_mediana(x, sr)
    if 70 < f < 160: masc.append((len(L), c, f))
masc.sort(reverse=True); print("locutores masculinos:", [(c, round(f)) for _, c, f in masc])
ref, hum = masc[:-2] if len(masc) > 4 else masc[:2], masc[-2:]
os.makedirs("ouv/ref", exist_ok=True)
for _, c, _ in ref:
    for i, b in enumerate(falas[c][:12]):
        x, sr = sf.read(io.BytesIO(b)); sf.write(f"ouv/ref/{c}_{i}.wav", x, sr)
for k, (_, c, _) in enumerate(hum):
    d = f"ouv/sis/humano_{c}"; os.makedirs(d, exist_ok=True)
    for i, b in enumerate(falas[c][:5]):
        x, sr = sf.read(io.BytesIO(b)); sf.write(f"{d}/f{i+1}.wav", x, sr)
print("ref:", len(os.listdir("ouv/ref")), "arquivos")
