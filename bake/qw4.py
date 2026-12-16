"""Qwen3-TTS Base, clonando prosódia/sotaque de um locutor brasileiro (CML-TTS, CC BY 4.0), com ajustes:
  python bake/qw4.py <saida> loc=1 clip=ref|1..5 eq=0 alfa=1.0 temp=0.9 [canal=1]
    clip : trecho de referência (ref = o escolhido em refs_br; N = humanos_br/humano_<id>/fN)
    eq   : dB de reforço de agudos (prateleira acima de 3 kHz) aplicado à REFERÊNCIA (o modelo copia o microfone)
    alfa : timbre = alfa*locutor + (1-alfa)*média dos outros locutores masculinos (alfa<1 = voz de ninguém)
    temp : temperatura de amostragem"""
import os, sys, json, glob, torch, numpy as np, soundfile as sf
from scipy.signal import lfilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textos import FRASES
from juntar import juntar
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
saida = sys.argv[1]; a = dict(x.split("=") for x in sys.argv[2:]); os.makedirs(saida, exist_ok=True)
loc, clip, eq, alfa, temp = int(a.get("cloc", a.get("loc", 1))), a.get("clip", "ref"), float(a.get("eq", 0)), float(a.get("alfa", 1)), float(a.get("temp", 0.9))
ids = list(json.load(open("refs_br/info.json"))); k = ids[loc]; tk = ids[int(a.get("tloc", loc))]
if clip == "ref": wav, txt = f"refs_br/{k}.wav", open(f"refs_br/{k}.txt").read()
else: wav, txt = f"humanos_br/humano_{k}/f{clip}.wav", open(f"humanos_br/humano_{k}/f{clip}.txt").read()
def prateleira(x, sr, db, f0=3000.0):
    A = 10 ** (db / 40); w = 2 * np.pi * f0 / sr; al = np.sin(w) / 2 * np.sqrt(2); c = np.cos(w)
    b0 = A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al); b1 = -2 * A * ((A - 1) + (A + 1) * c)
    b2 = A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al); a0 = (A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al
    a1 = 2 * ((A - 1) - (A + 1) * c); a2 = (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al
    y = lfilter([b0 / a0, b1 / a0, b2 / a0], [1, a1 / a0, a2 / a0], x); return y / max(1e-6, np.abs(y).max()) * 0.9
x, sr = sf.read(wav, dtype="float32")
if x.ndim > 1: x = x.mean(1)
if eq: x = prateleira(x, sr, eq).astype(np.float32)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
prompt = m.create_voice_clone_prompt(ref_audio=(x, sr), ref_text=txt)
if tk != k:   # timbre de outro locutor (o preferido), prosódia/entonação deste trecho
    y, s2 = sf.read(f"refs_br/{tk}.wav", dtype="float32")
    if eq: y = prateleira(y, s2, eq).astype(np.float32)
    et = m.create_voice_clone_prompt(ref_audio=(y, s2), x_vector_only_mode=True)[0].ref_spk_embedding
    prompt[0].ref_spk_embedding = et / et.norm() * prompt[0].ref_spk_embedding.norm()
if alfa < 1:
    outros = []
    for j in ids:
        if j == k: continue
        y, s2 = sf.read(f"refs_br/{j}.wav", dtype="float32")
        outros.append(m.create_voice_clone_prompt(ref_audio=(y, s2), x_vector_only_mode=True)[0].ref_spk_embedding)
    e0 = prompt[0].ref_spk_embedding; mo = torch.stack(outros).mean(0)
    e = alfa * e0 + (1 - alfa) * mo; prompt[0].ref_spk_embedding = e / e.norm() * e0.norm()
textos = FRASES
if a.get("canal"): textos = json.load(open("bake/canal_textos.json"))
wavs = []
for i, t in enumerate(textos):
    torch.manual_seed(1234)
    w, sro = m.generate_voice_clone(text=t, language="Portuguese", voice_clone_prompt=prompt, do_sample=True, temperature=temp)
    sf.write(os.path.join(saida, f"f{i+1}.wav"), w[0], sro); wavs.append(w[0]); print("ok", i, flush=True)
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, sro), sro)
json.dump({"locutor": k, "timbre": tk, "clip": clip, "eq": eq, "alfa": alfa, "temp": temp}, open(os.path.join(saida, "cfg.json"), "w"))
