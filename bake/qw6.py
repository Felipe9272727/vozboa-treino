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
 "y1": "Youtuber brasileiro de games, homem adulto de voz média, fala direto com o público de forma descontraída e animada, como se estivesse conversando com os amigos, sorriso na voz, ritmo dinâmico e energia na medida. Português do Brasil, sotaque paulista.",
 "y2": "Homem brasileiro youtuber de curiosidades, voz média e amigável, conversa com a câmera de um jeito natural e empolgado, nada de locução de documentário: espontâneo, com ênfases fortes nas palavras importantes e reações na voz. Português do Brasil.",
 "y3": "Criador de conteúdo brasileiro contando uma história engraçada e surpreendente para a galera, voz masculina média, descontraído, carismático, entonação de conversa, acelera e desacelera, ri na voz de leve. Português brasileiro, sotaque neutro.",
 "y4": "Voz masculina brasileira calma e amigável de youtuber, conversando com o público como um amigo, natural e envolvente, destaca as palavras com naturalidade, sem tom de narrador de documentário. Português do Brasil.",
 "v6": "Youtuber brasileiro narrando um vídeo de mistério para milhões de pessoas: voz masculina amigável e envolvente, muita variação de tom, energia na medida, fala como se estivesse conversando com o público. Português brasileiro.",
}
REF = "E aí, pessoal! Hoje eu trouxe uma história que, olha... vocês não vão acreditar. Começou de um jeito simples, mas terminou de um jeito que ninguém esperava."
eq, alfa = float(a.get("eq", 10)), float(a.get("alfa", 0.5))
# 1) referência expressiva sintética (ou uma já aprovada, ref=<nome> em bake/refs_exp)
REF_Y = "E aí, galera! Bora pro vídeo de hoje, porque esse aqui tá INSANO. Sério, vocês não vão acreditar no que aconteceu."
if a.get("desc", "").startswith("y"):
    REF = REF_Y
REF_ENF = "Olha só: eram TRÊS amigos, e NENHUM deles sabia a verdade. No FIM, foi o mais QUIETO que resolveu TUDO."
if a.get("ref", "").startswith("enf_"):
    REF = REF_ENF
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
if a.get("refhz"):   # descarta cedo referências fora da faixa de altura (a referência arrasta a altura da voz)
    from f0simples import f0_mediana
    lo, hi = map(float, a["refhz"].split("-")); hz = f0_mediana(np.asarray(rw[0], np.float32), rsr)
    print("altura da referência", hz, flush=True)
    if not lo <= hz <= hi:
        open(os.path.join(saida, "DESCARTADA.txt"), "w").write(f"{hz:.1f} Hz fora de {lo}-{hi}\n"); sys.exit(0)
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
textos = (json.load(open(os.path.join(AQ, "canal_textos_enfase.json" if a.get("enfase") else "canal_textos.json"))) if a.get("canal")
          else json.load(open(os.path.join(AQ, "texto_neutro_enfase.json" if a.get("enfase") else "texto_neutro.json"))) if a.get("neutro") else FRASES)
if a.get("continuo"):
    textos = [" ".join(t.strip() for t in textos)]
if a.get("faixa"):
    i0, i1 = map(int, a["faixa"].split(":")); idx = list(range(i0, min(i1, len(textos))))
else:
    idx = list(range(len(textos)))
N = int(a.get("takes", 1))
from f0simples import f0_mediana
def cosseno(u, v): return float(torch.nn.functional.cosine_similarity(u.flatten()[None], v.flatten()[None]))
log = []; wavs = []; alvo_st = None
for i in idx:
    t = textos[i]; cands = []
    for j in range(N):
        torch.manual_seed(1234 + 7919 * j + 100003 * int(a.get("s", 0)))
        w, so = m.generate_voice_clone(text=t, language="Portuguese", voice_clone_prompt=prompt, do_sample=True,
                                       temperature=float(a.get("temp", 0.9)), top_p=float(a.get("top_p", 1.0)))
        w = np.asarray(w[0], np.float32)
        hz = f0_mediana(w, so)
        cs = cosseno(m.create_voice_clone_prompt(ref_audio=(w, so), x_vector_only_mode=True)[0].ref_spk_embedding, e) if N > 1 else 1.0
        cands.append((w, hz, cs))
    if N > 1:
        hzs = [c[1] for c in cands if c[1] > 0]
        st_alvo = alvo_st if alvo_st is not None else 12 * np.log2(np.median(hzs))
        def nota(c): return c[2] - 0.04 * abs(12 * np.log2(max(c[1], 1)) - st_alvo)
        melhor = max(cands, key=nota)
        if alvo_st is None: alvo_st = 12 * np.log2(max(melhor[1], 1))
        else: alvo_st = 0.8 * alvo_st + 0.2 * 12 * np.log2(max(melhor[1], 1))
    else:
        melhor = cands[0]
    w, hz, cs = melhor
    log.append({"i": i, "hz": round(hz, 1), "cos": round(cs, 4), "cands": [(round(c[1], 1), round(c[2], 4)) for c in cands]})
    sf.write(os.path.join(saida, f"f{i+1}.wav"), w, so); wavs.append(w); print("ok", i, log[-1], flush=True)
json.dump(log, open(os.path.join(saida, "consistencia.json"), "w"), indent=1)
sf.write(os.path.join(saida, "todas.wav"), juntar(wavs, so), so)
