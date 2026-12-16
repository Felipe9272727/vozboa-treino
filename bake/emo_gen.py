"""Laboratório de emoção: troca a referência ICL (VoiceDesign por emoção), mantém o timbre da mistura 3.
  python bake/emo_gen.py <saida> emo=<chave> [txt=expr] [temp=0.9] [seed=1] [fixa=<emo_cujo_ref_reusar>]"""
import os, sys, json, gc, torch, numpy as np, soundfile as sf
AQ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQ)
from textos import FRASES
from qw4_util import prateleira
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
saida = sys.argv[1]; a = dict(x.split("=") for x in sys.argv[2:]); os.makedirs(saida, exist_ok=True)
BASE = "Narrador brasileiro de canal do YouTube, homem de uns trinta anos, sotaque paulista, português do Brasil. "
EMO = {
 "neutro": (BASE + "Voz calma e amigável, tom neutro e uniforme, explicando com naturalidade.",
            "Olá, pessoal. Hoje eu vou contar uma história curiosa, daquelas que fazem a gente pensar por um bom tempo."),
 "suspense": (BASE + "Voz grave e baixa, ritmo lento, pausas longas e carregadas de tensão, misterioso, como quem revela um segredo sombrio, cada palavra pesada.",
            "Era tarde da noite... a casa estava em silêncio. Mas então, bem devagar, alguma coisa começou a se mexer lá dentro."),
 "empolgado": (BASE + "Muito empolgado e animado, energia alta, voz mais aguda e brilhante, fala rápida e vibrante, entusiasmo contagiante, sorriso grande na voz.",
            "Gente, olha só que coisa incrível! Isso aqui é simplesmente fantástico, eu mal consigo acreditar no que aconteceu!"),
 "revelacao": (BASE + "Tom de grande revelação dramática: começa contido e vai crescendo, pausa antes da palavra-chave, ênfase forte e impacto no final da frase, voz firme e intensa.",
            "E então veio a verdade. Durante todo esse tempo... a resposta estava bem na frente deles. E ninguém, absolutamente ninguém, percebeu."),
 "ironico": (BASE + "Tom irônico e bem-humorado, sarcástico, debochado, com sorriso malicioso, entonação sinuosa que sobe e desce, como quem acha graça da situação.",
            "Ah, claro, porque isso sempre dá certo, né? Que ideia brilhante. Quem poderia imaginar que daria problema?"),
 "calmo": (BASE + "Voz serena, suave e didática, ritmo tranquilo e constante, explicando com paciência e clareza, tom acolhedor e baixo.",
            "Vamos com calma, passo a passo. Primeiro a gente entende como funciona, e depois a explicação fica bem simples."),
 "tenso": (BASE + "Voz tensa e urgente, respiração curta, ritmo acelerado, apreensivo e ansioso, quase sem fôlego, como quem está em perigo.",
            "Rápido, não temos muito tempo! Eles estão chegando, eu consigo ouvir os passos. Precisamos sair daqui agora!"),
}
EXPR = [
 "Naquela noite... ninguém na cidade imaginava o que estava prestes a acontecer.",
 "E foi aí que tudo mudou! Porque ele percebeu... que a porta estava aberta desde o começo.",
 "Parece simples, mas existe um detalhe. Um único detalhe, que quase todo mundo deixa passar.",
 "Ela respirou fundo, olhou para o mapa... e decidiu seguir pelo caminho mais longo.",
 "Se você chegou até aqui, fica comigo, porque a parte mais estranha... ainda está por vir!",
]
eq, alfa = 10.0, 0.5
desc, REF = EMO[a["emo"]]
torch.manual_seed(int(a.get("seed", 1)))
dm = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
rw, rsr = dm.generate_voice_design(text=REF, language="Portuguese", instruct=desc)
del dm; gc.collect()
sf.write(os.path.join(saida, "ref_expressiva.wav"), rw[0], rsr)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
ids = list(json.load(open(os.path.join(AQ, "refs_br/info.json")))); k = ids[1]
x, sr = sf.read(f"{AQ}/refs_br/{k}.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
e0 = m.create_voice_clone_prompt(ref_audio=(prateleira(x, sr, eq).astype(np.float32), sr), x_vector_only_mode=True)[0].ref_spk_embedding
outros = []
for j in ids[:1] + ids[2:]:
    y, s2 = sf.read(f"{AQ}/refs_br/{j}.wav", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    outros.append(m.create_voice_clone_prompt(ref_audio=(y, s2), x_vector_only_mode=True)[0].ref_spk_embedding)
e = alfa * e0 + (1 - alfa) * torch.stack(outros).mean(0); e = e / e.norm() * e0.norm()
prompt = m.create_voice_clone_prompt(ref_audio=(np.asarray(rw[0], np.float32), rsr), ref_text=REF)
prompt[0].ref_spk_embedding = e
textos = EXPR if a.get("txt") == "expr" else FRASES
def cosseno(u, v): return float(torch.nn.functional.cosine_similarity(u.flatten()[None], v.flatten()[None]))
log = []
for i, t in enumerate(textos):
    torch.manual_seed(1234)
    w, so = m.generate_voice_clone(text=t, language="Portuguese", voice_clone_prompt=prompt, do_sample=True,
                                   temperature=float(a.get("temp", 0.9)), top_p=1.0)
    w = np.asarray(w[0], np.float32)
    cs = cosseno(m.create_voice_clone_prompt(ref_audio=(w, so), x_vector_only_mode=True)[0].ref_spk_embedding, e)
    sf.write(os.path.join(saida, f"f{i+1}.wav"), w, so)
    log.append({"i": i, "cos": round(cs, 4), "dur": round(len(w) / so, 2)}); print("ok", log[-1], flush=True)
json.dump(log, open(os.path.join(saida, "consistencia.json"), "w"), indent=1)
