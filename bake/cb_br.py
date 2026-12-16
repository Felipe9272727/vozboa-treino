"""Chatterbox pt-BR com referência brasileira.
  python bake/cb_br.py ref <id> <saida>        referência completa de um locutor (teto de sotaque)
  python bake/cb_br.py mistura <id> <saida>    prosódia/sotaque do locutor <id>; timbre = média de TODOS os locutores
  python bake/cb_br.py url <url> <saida>       referência baixada (prompts de demonstração da Resemble)
  python bake/cb_br.py padrao - <saida>        voz embutida do modelo"""
import os, sys, glob, torch, numpy as np, soundfile as sf, urllib.request, librosa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ["CB_DIR"])
from textos import FRASES
from juntar import juntar
from chatterbox.src.chatterbox.tts import ChatterboxTTS, Conditionals
from chatterbox.src.chatterbox.models.t3.modules.cond_enc import T3Cond
torch.set_num_threads(os.cpu_count())
modo, ident, saida = sys.argv[1:4]; os.makedirs(saida, exist_ok=True)
import json
if len(sys.argv) > 4:
    os.environ["EXAG"], os.environ["CFG"], os.environ["TEMP"] = sys.argv[4:7]
if ident.isdigit(): ident = list(json.load(open("refs_br/info.json")))[int(ident)]
print("locutor/ref:", ident, flush=True)
EXAG, CFG, TEMP = float(os.environ.get("EXAG", 0.5)), float(os.environ.get("CFG", 0.5)), float(os.environ.get("TEMP", 0.8))
m = ChatterboxTTS.from_pretrained("cpu")
if modo == "ref":
    m.prepare_conditionals(f"refs_br/{ident}.wav", exaggeration=EXAG)
elif modo == "url":
    urllib.request.urlretrieve(ident, "ref_url.wav"); m.prepare_conditionals("ref_url.wav", exaggeration=EXAG)
elif modo == "mistura":
    ves, xvs = [], []
    for f in sorted(glob.glob("refs_br/*.wav")):
        m.prepare_conditionals(f, exaggeration=EXAG)
        ves.append(m.conds.t3.speaker_emb.clone()); xvs.append(m.conds.gen["embedding"].clone())
    m.prepare_conditionals(f"refs_br/{ident}.wav", exaggeration=EXAG)
    ve = torch.stack(ves).mean(0); ve = ve / ve.norm() * ves[0].norm()
    xv = torch.stack(xvs).mean(0); xv = xv / xv.norm() * xvs[0].norm()
    c = m.conds.t3
    m.conds.t3 = T3Cond(speaker_emb=ve, cond_prompt_speech_tokens=c.cond_prompt_speech_tokens, emotion_adv=c.emotion_adv)
    m.conds.gen["embedding"] = xv
wavs = []
for i, t in enumerate(FRASES):
    torch.manual_seed(1234)
    w = m.generate(t, exaggeration=EXAG, cfg_weight=CFG, temperature=TEMP, language_id="pt").squeeze(0).numpy()
    sf.write(os.path.join(saida, f"f{i+1}.wav"), w, m.sr); wavs.append(w); print("ok", i, flush=True)
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, m.sr), m.sr)
