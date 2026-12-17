"""ZONOS3-Mini (Apache-2.0) via servidor ggml local: clona a NOSSA voz e testa controles nativos
(ênfase por palavra em spans, conversacional, expressividade, humor). Texto neutro.
  python bake/zonos_teste.py <saida_dir> <ref.wav>"""
import os, sys, json, base64, re, time, urllib.request
AQ = os.path.dirname(os.path.abspath(__file__))
saida, ref = sys.argv[1], sys.argv[2]; os.makedirs(saida, exist_ok=True)
URL = "http://127.0.0.1:1919"
def get(p): return json.load(urllib.request.urlopen(URL + p, timeout=60))
def post(p, body):
    rq = urllib.request.Request(URL + p, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(rq, timeout=3600).read()
ctl = get("/v2/controls"); json.dump(ctl, open(os.path.join(saida, "controls.json"), "w"), indent=1)
disp = set(ctl.get("directions") or {})
print("controles disponíveis:", sorted(disp)[:80], flush=True)
caps = json.load(open(os.path.join(AQ, "texto_neutro_enfase.json")))
texto_caps = " ".join(caps)
texto = " ".join(w if not (w.isupper() and len(w.strip(",.?!:")) > 1) else w.lower() for w in texto_caps.split())
spans = []
pos = 0
for wc, wl in zip(texto_caps.split(), texto.split()):
    i = texto.index(wl, pos)
    if wc != wl:
        core = wl.strip(",.?!:"); j = texto.index(core, i)
        spans.append((j, j + len(core)))
    pos = i + len(wl)
print("spans de ênfase:", [texto[a:b] for a, b in spans], flush=True)
refb64 = base64.b64encode(open(ref, "rb").read()).decode()
def ok(c):
    falta = [k for k in c if k not in disp]
    assert not falta, f"controles inexistentes: {falta}"
    return dict(c)
EMF = ok({"emphasis_nv_nodur.emphasis": 4.0, "mood.arousal": 1.0})
VAR = {
 "v2_emb_enfase": dict(spans=EMF),
 "v4_ref_enfase": dict(speaker_mode="reference", spans=EMF),
 "v7_emb_enfase_forte": dict(spans=ok({"emphasis_nv_nodur.emphasis": 6.0, "mood.arousal": 1.5})),
 "v8_emb_podcaster": dict(spans=EMF, controls=ok({"delivery.conversational": 3.0, "expressive.expressive": 4.0})),
 "v9_emb_podcaster_feliz": dict(spans=EMF, controls=ok({"delivery.conversational": 2.0, "expressive.expressive": 4.0, "emotions.happy": 2.0})),
 "v10_emb_interessado": dict(spans=EMF, controls=ok({"emotions.interested": 3.0, "expressive.expressive": 3.0})),
 "v11_ref_podcaster": dict(speaker_mode="reference", spans=EMF, controls=ok({"delivery.conversational": 3.0, "expressive.expressive": 4.0})),
 "v12_emb_animado": dict(spans=EMF, controls=ok({"mood.valence": 2.0, "mood.arousal": 2.0, "pitch.pitch_range": 1.0})),
}
for nome, v in VAR.items():
    body = {"text": texto, "language": "pt_br", "stream": False, "format": "wav", "seed": 1,
            "speaker_audio_base64": refb64, "speaker_mode": v.get("speaker_mode", "embedding")}
    if v.get("controls"): body["controls"] = v["controls"]
    if v.get("spans"): body["control_spans"] = [{"start": a, "end": b, "controls": v["spans"]} for a, b in spans]
    t0 = time.time()
    try:
        wav = post("/v2/generate", body)
        d = os.path.join(saida, nome); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "todas.wav"), "wb").write(wav)
        json.dump({k: x for k, x in body.items() if k != "speaker_audio_base64"}, open(os.path.join(d, "cfg.json"), "w"), ensure_ascii=False)
        print("ok", nome, round(time.time() - t0), "s", flush=True)
    except Exception as e:
        print("ERRO", nome, e, getattr(e, "read", lambda: b"")()[:500], flush=True)
