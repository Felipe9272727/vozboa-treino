"""Audio8-TTS-Realistic-Air (Apache-2.0, 44.1 kHz) clonando a NOSSA voz. Texto do canal em blocos (contexto de 2048).
  python bake/audio8_gerar.py <saida> <ref_todas.wav> [temp=0.8] [topp=0.95] [seed=1] [blocos=4,3,4] [dir=1]"""
import os, sys, json, re, numpy as np, soundfile as sf, torch
AQ = os.path.dirname(os.path.abspath(__file__))
saida, refw = sys.argv[1], sys.argv[2]; a = dict(x.split("=", 1) for x in sys.argv[3:]); os.makedirs(saida, exist_ok=True)
torch.set_num_threads(os.cpu_count()); torch.manual_seed(int(a.get("seed", 1)))
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
x, sr = sf.read(refw, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
x16 = resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
wm = WhisperModel("small", device="cpu", compute_type="int8")
ws = [w for s in wm.transcribe(x16, language="pt", word_timestamps=True)[0] for w in s.words]
fim = next((w.end for w in ws if w.word.strip().endswith((".", "?", "!")) and w.end >= 8), ws[-1].end); fim = min(fim, 14.0)
sf.write(os.path.join(saida, "ref.wav"), x[: int((fim + 0.15) * sr)], sr)
ref_txt = " ".join(w.word.strip() for w in ws if w.end <= fim + 0.01); print("ref", fim, ref_txt, flush=True); del wm
textos = json.load(open(os.path.join(AQ, "canal_textos_dir.json" if a.get("dir") else "canal_textos.json")))
for k, v in {"IAs": "i-ás", "HQ": "agá quê", "roxo": "rocho", "Roxo": "Rocho"}.items(): textos = [re.sub(rf"\b{k}\b", v, t) for t in textos]
bl = [int(b) for b in a.get("blocos", "4,3,4").split(",")]; grupos, i = [], 0
for b in bl: grupos.append(" ".join(textos[i:i + b])); i += b
from transformers import AutoModel, AutoProcessor
mid = "Edge0/Audio8-TTS-Realistic-Air"
proc = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
model = AutoModel.from_pretrained(mid, trust_remote_code=True, dtype=torch.float32).eval()
partes = []; srm = model.config.codec_sample_rate
for g in grupos:
    inp = proc(text=[g], reference_audio=[os.path.join(saida, "ref.wav")], reference_text=[ref_txt], return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=1400, temperature=float(a.get("temp", 0.8)), top_p=float(a.get("topp", 0.95)),
                             top_k=50, do_sample=True, return_dict_in_generate=True)
        wv, wl = model.decode_audio(out.codes)
    y = wv[0, : int(wl[0])].float().numpy(); partes.append(y); print("bloco", len(y) / srm, "s", flush=True)
pausa = np.zeros(int(0.45 * srm), np.float32)
w = np.concatenate([np.concatenate([p, pausa]) for p in partes]); w = w / (np.abs(w).max() + 1e-9) * 0.89
sf.write(os.path.join(saida, "todas.wav"), w, srm); json.dump(a, open(os.path.join(saida, "cfg.json"), "w")); print("ok", len(w) / srm)
