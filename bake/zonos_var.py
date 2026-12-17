"""ZONOS3-Mini: várias variantes por máquina, sempre clonando a NOSSA voz (texto neutro).
  python bake/zonos_var.py <saida> "nome:k=v,k=v" ["nome2:..."]
chaves: ref=s5|s2|s14 (refs/<x>.wav)  modo=ref|emb  dec=full|keep2  seed  temp  topp  rep  fmax  rate  enf(dose ênfase)
        ctl=pod|feliz|int|anim  refeq(dB high-shelf na referência)  ctxf(decode_context_frames)"""
import os, sys, json, base64, time, subprocess, urllib.request
AQ = os.path.dirname(os.path.abspath(__file__)); URL = "http://127.0.0.1:1919"
saida = sys.argv[1]; os.makedirs(saida, exist_ok=True)
def get(p): return json.load(urllib.request.urlopen(URL + p, timeout=60))
def post(p, body):
    rq = urllib.request.Request(URL + p, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(rq, timeout=7200).read()
cap = get("/v2/capabilities"); disp = set(get("/v2/controls").get("directions") or {})
decs = [d["id"] for d in cap.get("decoders", [])]; print("decoders", decs, flush=True)
caps = " ".join(json.load(open(os.path.join(AQ, "texto_neutro_enfase.json"))))
texto = " ".join(w.lower() if (w.strip(",.?!:").isupper() and len(w.strip(",.?!:")) > 1) else w for w in caps.split())
spans, pos = [], 0
for wc, wl in zip(caps.split(), texto.split()):
    i = texto.index(wl, pos)
    if wc != wl:
        core = wl.strip(",.?!:"); j = texto.index(core, i); spans.append((j, j + len(core)))
    pos = i + len(wl)
CTL = {"pod": {"delivery.conversational": 3.0, "expressive.expressive": 4.0},
       "feliz": {"delivery.conversational": 2.0, "expressive.expressive": 4.0, "emotions.happy": 2.0},
       "int": {"emotions.interested": 3.0, "expressive.expressive": 3.0},
       "anim": {"mood.valence": 2.0, "mood.arousal": 2.0}}
for spec in sys.argv[2:]:
    nome, _, kv = spec.partition(":"); a = dict(x.split("=", 1) for x in kv.split(",") if x)
    ref = os.path.join("refs", a.get("ref", "s5") + ".wav")
    if a.get("refeq"):
        r2 = f"/tmp/ref_{nome}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", ref, "-af", f"highshelf=f=3500:g={a['refeq']}", r2], check=True); ref = r2
    body = {"text": texto, "language": "pt_br", "stream": False, "format": "wav", "seed": int(a.get("seed", 1)),
            "speaker_audio_base64": base64.b64encode(open(ref, "rb").read()).decode(),
            "speaker_mode": "reference" if a.get("modo", "ref") == "ref" else "embedding"}
    if a.get("dec"):
        d = [x for x in decs if ("full" in x) == (a["dec"] == "full")]; body["decoder"] = d[0]
    for k, f in (("temp", "temperature"), ("topp", "top_p"), ("rep", "repetition_penalty")):
        if k in a: body[f] = float(a[k])
    if "ctxf" in a: body["decode_context_frames"] = int(a["ctxf"])
    cv = {}
    if "fmax" in a: cv["fmax"] = float(a["fmax"])
    if "rate" in a: cv["speaking_rate"] = float(a["rate"])
    if cv: body["condition_values"] = cv
    if a.get("ctl"):
        c = CTL[a["ctl"]]; assert all(k in disp for k in c); body["controls"] = c
    if a.get("enf"):
        e = {"emphasis_nv_nodur.emphasis": float(a["enf"]), "mood.arousal": float(a["enf"]) / 4}
        body["control_spans"] = [{"start": x, "end": y, "controls": e} for x, y in spans]
    t0 = time.time()
    try:
        wav = post("/v2/generate", body); dd = os.path.join(saida, nome); os.makedirs(dd, exist_ok=True)
        open(os.path.join(dd, "todas.wav"), "wb").write(wav)
        json.dump({k: v for k, v in body.items() if k != "speaker_audio_base64"} | {"spec": spec}, open(os.path.join(dd, "cfg.json"), "w"), ensure_ascii=False)
        print("ok", nome, round(time.time() - t0), "s", flush=True)
    except Exception as e:
        print("ERRO", nome, e, getattr(e, "read", lambda: b"")()[:600], flush=True)
