"""Entonação de um narrador brasileiro SINTÉTICO e expressivo (Qwen VoiceDesign) + timbre da mistura preferida do Felipe
(locutor CML 1 com referência +10 dB de agudos, misturado 50% com a média dos outros locutores).
  python bake/qw6.py <saida> desc=v1 seed=1 [eq=10 alfa=0.5]"""
import os, sys, json, gc, torch, numpy as np, soundfile as sf
AQ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQ)
from textos import FRASES
from juntar import juntar
from qw4_util import prateleira
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
saida = sys.argv[1]; a = dict(x.split("=") for x in sys.argv[2:]); os.makedirs(saida, exist_ok=True)
DESC = {
 "v1": "Narrador brasileiro de canal do YouTube, homem de uns trinta anos, sotaque paulista, contando uma história com entusiasmo contido, entonação viva e variada, sorriso na voz, ritmo natural de conversa. Português do Brasil.",
 "v2": "Homem brasileiro com sotaque neutro de dublagem brasileira, narra como quem conta um caso intrigante para os amigos: pausas de suspense, ênfase nas palavras importantes, curiosidade e um leve humor. Português do Brasil.",
 "v3": "Locutor brasileiro jovem e carismático, voz média-grave, fala de forma espontânea e expressiva, sobe e desce a entonação com naturalidade, como um youtuber brasileiro de histórias e mistérios.",
 "v4": "Voz masculina brasileira calma e amigável, mas bem expressiva, varia o tom, destaca as palavras com naturalidade, como um apresentador brasileiro de podcast narrativo.",
 "v5": "Contador de histórias brasileiro animado, homem adulto de voz média, entonação muito variada e musical, sobe o tom nas perguntas, desce nos suspenses, dá ênfase e faz pausas dramáticas. Português do Brasil, sotaque paulistano.",
 "v6": "Youtuber brasileiro narrando um vídeo de mistério para milhões de pessoas: voz masculina amigável e envolvente, muita variação de tom, energia na medida, fala como se estivesse conversando com o público. Português brasileiro.",
}
REF = "E aí, pessoal! Hoje eu trouxe uma história que, olha... vocês não vão acreditar. Começou de um jeito simples, mas terminou de um jeito que ninguém esperava."
eq, alfa = float(a.get("eq", 10)), float(a.get("alfa", 0.5))
# 1) referência expressiva sintética (ou uma já aprovada, ref=<nome> em bake/refs_exp)
if a.get("ref"):
    r0, rsr = sf.read(os.path.join(AQ, "refs_exp", a["ref"] + ".wav"), dtype="float32"); rw = [r0]
else:
    torch.manual_seed(int(a.get("seed", 1)))
    dm = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
    rw, rsr = dm.generate_voice_design(text=REF, language="Portuguese", instruct=DESC[a["desc"]])
    del dm; gc.collect()
if float(a.get("refeq", 0)):
    rw = [prateleira(np.asarray(rw[0], np.float32), rsr, float(a["refeq"])).astype(np.float32)]
sf.write(os.path.join(saida, "ref_expressiva.wav"), rw[0], rsr)
# 2) clone: ICL da referência expressiva + timbre da mistura preferida
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
ids = list(json.load(open(os.path.join(AQ, "refs_br/info.json")))); k = ids[1]
x, sr = sf.read(f"{AQ}/refs_br/{k}.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
e0 = m.create_voice_clone_prompt(ref_audio=(prateleira(x, sr, eq).astype(np.float32), sr), x_vector_only_mode=True)[0].ref_spk_embedding
outros = []
for j in ids[:1] + ids[2:]:
    y, s2 = sf.read(f"{AQ}/refs_br/{j}.wav", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    outros.append(m.create_voice_clone_prompt(ref_audio=(y, s2), x_vector_only_mode=True)[0].ref_spk_embedding)
e = alfa * e0 + (1 - alfa) * torch.stack(outros).mean(0); e = e / e.norm() * e0.norm()
prompt = m.create_voice_clone_prompt(ref_audio=(rw[0], rsr), ref_text=REF)
prompt[0].ref_spk_embedding = e
wavs = []
textos = json.load(open(os.path.join(AQ, "canal_textos.json"))) if a.get("canal") else FRASES
for i, t in enumerate(textos):
    torch.manual_seed(1234)
    w, so = m.generate_voice_clone(text=t, language="Portuguese", voice_clone_prompt=prompt, do_sample=True, temperature=float(a.get("temp", 0.9)), top_p=float(a.get("top_p", 1.0)))
    sf.write(os.path.join(saida, f"f{i+1}.wav"), w[0], so); wavs.append(w[0]); print("ok", i, flush=True)
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, so), so)
