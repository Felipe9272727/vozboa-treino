"""python bake/cb_gerar.py <ref.wav> <saida>  — Chatterbox Multilingual pt-BR (MIT), clonando a voz desenhada"""
import os, sys, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ["CB_DIR"])
from textos import FRASES
from juntar import juntar
from chatterbox.src.chatterbox.tts import ChatterboxTTS
torch.set_num_threads(os.cpu_count())
ref, saida = sys.argv[1:3]; os.makedirs(saida, exist_ok=True)
m = ChatterboxTTS.from_pretrained("cpu")
m.prepare_conditionals(ref, exaggeration=0.5)
wavs = []
for i, t in enumerate(FRASES):
    torch.manual_seed(1234)
    w = m.generate(t, exaggeration=0.5, cfg_weight=0.5, temperature=0.8, language_id="pt").squeeze(0).numpy()
    sf.write(os.path.join(saida, f"f{i+1}.wav"), w, m.sr); wavs.append(w); print("ok", i, flush=True)
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, m.sr), m.sr)
