"""VoxCPM2 (Apache-2.0, 48 kHz, clonagem com controle de estilo) com a NOSSA voz sintética como referência.
  python bake/vox_gerar.py <saida> <ref_todas.wav> modo=estilo|fiel|simples [estilo=...] [cfg=2.0] [passos=10] [seed=1] [enfase=1]
A referência é cortada em ~12 s numa fronteira de frase (Whisper) e a transcrição vai junto no modo fiel."""
import os, sys, json, re, numpy as np, soundfile as sf, torch
AQ = os.path.dirname(os.path.abspath(__file__))
saida, refw = sys.argv[1], sys.argv[2]; a = dict(x.split("=", 1) for x in sys.argv[3:]); os.makedirs(saida, exist_ok=True)
if a.get("ref"): refw = os.path.join("refs", a["ref"] + ".wav")
torch.set_num_threads(os.cpu_count())
ESTILOS = {
 "yt": "(youtuber brasileiro, voz masculina amigável e animada, conversando com o público de forma descontraída, com ênfase nas palavras importantes)",
 "yt_en": "(friendly and lively Brazilian YouTuber, conversational, talking directly to the audience, emphasizes key words)",
 "yt2": "(youtuber brasileiro conversando de forma animada e natural com o público, sotaque brasileiro, ritmo dinâmico, destaca as palavras importantes)",
 "calmo": "(narrador brasileiro calmo e amigável, natural, com emoção nas viradas da história)",
}
# 1) corta a referência
from faster_whisper import WhisperModel
if a.get("reftempo"):
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", refw, "-af", f"atempo={a['reftempo']}", "/tmp/ref_lenta.wav"], check=True)
    refw = "/tmp/ref_lenta.wav"
x, sr = sf.read(refw, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
from scipy.signal import resample_poly
from math import gcd
g = gcd(16000, sr); x16 = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
wm = WhisperModel("small", device="cpu", compute_type="int8")
segs, _ = wm.transcribe(x16, language="pt", word_timestamps=True)
ws = [w for s in segs for w in s.words]
fim = next((w.end for w in ws if w.word.strip().endswith((".", "?", "!")) and w.end >= float(a.get("refmin", 9))), ws[-1].end)
fim = min(fim, float(a.get("refmax", 16)))
ref = x[: int((fim + 0.15) * sr)]; sf.write(os.path.join(saida, "ref.wav"), ref, sr)
ref_txt = " ".join(w.word.strip() for w in ws if w.end <= fim + 0.01)
open(os.path.join(saida, "ref.txt"), "w").write(ref_txt); print("ref", fim, ref_txt, flush=True)
del wm
# 2) gera
from voxcpm import VoxCPM
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
base = ({"1": "canal_textos_dir", "2": "canal_textos_dir2", "3": "canal_textos_dir3"}.get(a.get("dir", ""), "canal_textos")) if a.get("canal") else "texto_neutro"
textos = json.load(open(os.path.join(AQ, base + ("_enfase" if a.get("enfase") else "") + ".json")))
PRONS = {"a": {"IAs": "iás"}, "b": {"IAs": "i-ás"}, "c": {"IAs": "IAs"}, "d": {"IAs": "ia's"}}
PRON = {"HQ": "agá quê", "roxo": "rocho", "Roxo": "Rocho"} | PRONS[a.get("pron", "b")]
for k_, v_ in PRON.items(): textos = [re.sub(rf"\b{k_}\b", v_, x) for x in textos]
texto = " ".join(textos)
modo = a.get("modo", "estilo")
if a.get("falas"):   # uma fala por arquivo (personagem), mesma voz/semente em todas
    falas = json.load(open(os.path.join(AQ, "falas", a["falas"] + ".json")))
    i0, i1 = (int(v) for v in a.get("faixa", f"0:{len(falas)}").split(":"))
    for k_, v_ in PRON.items(): falas = [re.sub(rf"\b{k_}\b", v_, x) for x in falas]
    kw = dict(cfg_value=float(a.get("cfg", 2.0)), inference_timesteps=int(a.get("passos", 20)))
    rp = os.path.join(saida, "ref.wav")
    for i in range(i0, min(i1, len(falas))):
        torch.manual_seed(int(a.get("seed", 7))); np.random.seed(int(a.get("seed", 7)))
        w = m.generate(text=falas[i], prompt_wav_path=rp, prompt_text=ref_txt, reference_wav_path=rp, **kw)
        w = np.asarray(w, np.float32); w = w / (np.abs(w).max() + 1e-9) * 0.89
        sf.write(os.path.join(saida, f"fala_{i + 1:03d}.wav"), w, m.tts_model.sample_rate); print("fala", i + 1, flush=True)
    sys.exit(0)
kw = dict(cfg_value=float(a.get("cfg", 2.0)), inference_timesteps=int(a.get("passos", 10)))
torch.manual_seed(int(a.get("seed", 1))); np.random.seed(int(a.get("seed", 1)))
rp = os.path.join(saida, "ref.wav")
if modo == "estilo":
    w = m.generate(text=ESTILOS[a.get("estilo", "yt")] + texto, reference_wav_path=rp, **kw)
elif modo == "fiel":
    w = m.generate(text=texto, prompt_wav_path=rp, prompt_text=ref_txt, reference_wav_path=rp, **kw)
elif modo == "fielestilo":
    w = m.generate(text=ESTILOS[a.get("estilo", "yt")] + texto, prompt_wav_path=rp, prompt_text=ref_txt, reference_wav_path=rp, **kw)
else:
    w = m.generate(text=texto, reference_wav_path=rp, **kw)
w = np.asarray(w, np.float32); w = w / (np.abs(w).max() + 1e-9) * 0.89
sf.write(os.path.join(saida, "todas.wav"), w, m.tts_model.sample_rate); json.dump(a, open(os.path.join(saida, "cfg.json"), "w"))
print("ok", len(w) / m.tts_model.sample_rate, "s")
