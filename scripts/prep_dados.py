"""Monta o dataset no formato StyleTTS2 a partir do CML-TTS pt (parquet) para UM ou mais locutores.
  python prep_dados.py <arquivos parquet separados por vírgula> <client_ids separados por vírgula> <saida> [max_falas]
Saída: <saida>/wavs/*.wav (24 kHz mono 16 bit), train_list.txt, val_list.txt, OOD_texts.txt"""
import io, os, random, subprocess, sys
import numpy as np, pyarrow.parquet as pq, soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fon import fonemas

BASE = "https://huggingface.co/datasets/freds0/cml_tts_dataset_portuguese/resolve/main/data/"

if __name__ == "__main__":
    arqs, cids, saida = sys.argv[1].split(","), {int(c) for c in sys.argv[2].split(",")}, sys.argv[3]
    maxf = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    os.makedirs(f"{saida}/wavs", exist_ok=True)
    linhas, ood, spk = [], [], {c: i for i, c in enumerate(sorted(cids))}
    for arq in arqs:
        if not os.path.exists(arq):
            subprocess.run(["curl", "-sSL", "--retry", "5", "-o", arq, BASE + arq], check=True)
        pf = pq.ParquetFile(arq)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["client_id", "duration", "levenshtein", "transcript", "audio"])
            for k in range(t.num_rows):
                cid = int(t["client_id"][k].as_py()); tr = t["transcript"][k].as_py()
                if cid not in cids:
                    if tr and len(ood) < 3000:
                        ood.append(tr)
                    continue
                if len(linhas) >= maxf or t["levenshtein"][k].as_py() < 0.95 or not (1.5 < t["duration"][k].as_py() < 16):
                    continue
                x, sr = sf.read(io.BytesIO(t["audio"][k].as_py()["bytes"]), dtype="float32")
                if x.ndim > 1: x = x.mean(1)
                if sr != 24000: x = resample_poly(x, 24000, sr).astype(np.float32)
                nome = f"{cid}_{len(linhas):05d}.wav"
                sf.write(f"{saida}/wavs/{nome}", x / (np.abs(x).max() + 1e-9) * 0.9, 24000, subtype="PCM_16")
                ps = fonemas(tr)
                if len(ps) < 10 or len(ps) > 500:
                    os.remove(f"{saida}/wavs/{nome}"); continue
                linhas.append(f"{nome}|{ps}|{spk[cid]}")
        if os.path.basename(arq).startswith("train"):
            os.remove(arq)
    random.seed(0); random.shuffle(linhas)
    nv = max(2, len(linhas) // 50)
    open(f"{saida}/val_list.txt", "w").write("\n".join(linhas[:nv]) + "\n")
    open(f"{saida}/train_list.txt", "w").write("\n".join(linhas[nv:]) + "\n")
    open(f"{saida}/OOD_texts.txt", "w").write("\n".join(f"ood.wav|{fonemas(t)}|0" for t in ood[:2000] if t) + "\n")
    print(len(linhas), "falas;", nv, "validação;", sum(1 for _ in open(f"{saida}/OOD_texts.txt")), "OOD")
