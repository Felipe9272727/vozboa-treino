"""Mede o ESTILO DE FALA de youtubers brasileiros (só números; o áudio é apagado aqui mesmo).
  python bake/analise/yt_estilo.py canais.json saida_dir
canais.json: [{"nome": "...", "busca": "..."}]. Para cada canal: 2 vídeos, trecho 1:00-6:00, separa a voz (demucs),
corta em blocos de 30 s, mede com ouvido.py (altura, faixa, movimento, sílabas/s, pausas, brilho...) e ênfase por sílaba."""
import os, sys, json, glob, subprocess, shutil, numpy as np
AQ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQ)
import ouvido, analisar_vozes as av
canais, saida = json.load(open(sys.argv[1])), sys.argv[2]; os.makedirs(saida, exist_ok=True)
TMP = "/tmp/yt"
def enfase(wav):
    x = av.ler(wav); x = x / (np.abs(x).max() + 1e-9); fr = av.quadros(x)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9); fala = db > db.max() - 35
    f0, _ = av.yin(fr * np.hanning(av.WIN)); voz = (f0 > 0) & fala
    if voz.sum() < 50: return None
    med = np.median(f0[voz]); voz &= (f0 > med / 1.8) & (f0 < med * 1.8)
    pk = av.silabas(x, voz); t = np.array(pk) * 0.005
    st, en = [], []
    for s in t:
        i = int(s * 100)
        sl = slice(max(0, i - 3), i + 4)
        v = f0[sl][voz[sl]]
        st.append(12 * np.log2(np.median(v) / med) if len(v) else np.nan); en.append(db[min(i, len(db) - 1)])
    st, en = np.array(st), np.array(en)
    rs, re_ = [], []
    for k in range(len(st)):
        viz = [j for j in range(k - 3, k + 4) if j != k and 0 <= j < len(st) and not np.isnan(st[j])]
        if np.isnan(st[k]) or len(viz) < 3: continue
        rs.append(st[k] - np.mean(st[viz])); re_.append(en[k] - np.mean(en[viz]))
    rs, re_ = np.array(rs), np.array(re_)
    dur = voz.sum() / 100 / 60
    return {"silabas_destaque_min": float(((rs > 2.5) & (re_ > 2.0)).sum() / max(dur, 1e-3)),
            "pico_st_p90": float(np.percentile(rs, 90)), "pico_db_p90": float(np.percentile(re_, 90)),
            "desvio_silaba_st": float(np.std(rs))}
for c in canais:
    nome = c["nome"]; d = os.path.join(TMP, nome); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    r = subprocess.run(["yt-dlp", "-q", "--no-warnings", "-x", "--audio-format", "wav", "--download-sections", "*60-360",
                        "--max-downloads", "2", "--match-filter", "duration > 400", "-o", f"{d}/%(id)s.%(ext)s",
                        f"ytsearch6:{c['busca']}"], capture_output=True, text=True)
    wavs = sorted(glob.glob(f"{d}/*.wav"))
    print(nome, "baixados:", len(wavs), r.stderr[-300:] if not wavs else "", flush=True)
    res = {"nome": nome, "videos": len(wavs), "blocos": []}
    for w in wavs:
        subprocess.run(["python", "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", d, w], capture_output=True)
        voc = glob.glob(f"{d}/htdemucs/{os.path.basename(w)[:-4]}/vocals.wav")
        fonte = voc[0] if voc else w
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", fonte, "-ac", "1", "-ar", "16000", "-f", "segment", "-segment_time", "30",
                        f"{d}/{os.path.basename(w)[:-4]}_b%02d.wav"], check=True)
    for b in sorted(glob.glob(f"{d}/*_b*.wav")):
        try:
            m = ouvido.medir(b, com_utmos=False) or {}
            e = enfase(b) or {}
            res["blocos"].append({k: v for k, v in {**m, **e}.items() if isinstance(v, (int, float)) and v is not None})
        except Exception as ex:
            print("erro", b, ex, flush=True)
    json.dump(res, open(os.path.join(saida, nome + ".json"), "w"), indent=1)
    shutil.rmtree(d, ignore_errors=True)
# resumo
CH = ["f0_med_hz", "f0_faixa_st", "f0_vel_st_s", "silabas_s", "pausas_min", "pausa_media_s", "alpha_db", "silabas_destaque_min", "pico_st_p90", "pico_db_p90", "desvio_silaba_st"]
L = ["canal".ljust(22) + "".join(k[:12].rjust(13) for k in CH)]
for f in sorted(glob.glob(os.path.join(saida, "*.json"))):
    r = json.load(open(f)); bl = r["blocos"]
    if not bl: L.append(r["nome"].ljust(22) + " sem dados"); continue
    L.append(r["nome"][:22].ljust(22) + "".join(f"{np.median([b[k] for b in bl if k in b]):13.2f}" if any(k in b for b in bl) else " " * 13 for k in CH) + f"  (n={len(bl)})")
open(os.path.join(saida, "RESUMO.txt"), "w").write("\n".join(L)); print("\n".join(L))
