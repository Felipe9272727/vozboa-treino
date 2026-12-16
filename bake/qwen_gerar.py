"""python bake/qwen_gerar.py <modo> <id> <saida>
modo: design (id = d1..d6) | custom (id = nome do locutor) | clone (id = dN; lê ref em refs/dN.wav) | clonebr (id = índice em refs_br)"""
import os, sys, json, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textos import FRASES, REF, DESCRICOES, NARRADOR
from juntar import juntar
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
modo, ident, saida = sys.argv[1:4]
os.makedirs(saida, exist_ok=True)
REPO = {"design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "clonebr": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}[modo]
m = Qwen3TTSModel.from_pretrained(REPO, device_map="cpu", dtype=torch.float32)
wavs = []
for i, t in enumerate([REF] + FRASES if modo == "design" else FRASES):
    torch.manual_seed(1234)
    if modo == "design":
        w, sr = m.generate_voice_design(text=t, language="Portuguese", instruct=DESCRICOES[ident])
    elif modo == "custom":
        w, sr = m.generate_custom_voice(text=t, language="Portuguese", speaker=ident, instruct=NARRADOR)
    else:
        if i == 0 and modo == "clonebr":
            k = list(json.load(open("refs_br/info.json")))[int(ident)]
            prompt = m.create_voice_clone_prompt(ref_audio=f"refs_br/{k}.wav", ref_text=open(f"refs_br/{k}.txt").read())
        elif i == 0:
            prompt = m.create_voice_clone_prompt(ref_audio=f"refs/{ident}.wav", ref_text=REF)
        w, sr = m.generate_voice_clone(text=t, language="Portuguese", voice_clone_prompt=prompt)
    w = w[0]
    if modo == "design" and i == 0:
        sf.write(os.path.join(saida, "ref.wav"), w, sr); continue
    sf.write(os.path.join(saida, f"f{len(wavs)+1}.wav"), w, sr); wavs.append(w); print("ok", i, flush=True)
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, sr), sr)
