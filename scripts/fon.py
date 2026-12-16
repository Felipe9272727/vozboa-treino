"""Fonemas pt-BR exatamente como o celular gera na hora de falar (espeak-ng 1.52 + trocas do misaki)."""
import functools, re, subprocess

E2M = [("a^ɪ", "I"), ("a^ʊ", "W"), ("d^z", "ʣ"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("o^ʊ", "O"), ("ə^ʊ", "Q"),
       ("s^s", "S"), ("t^s", "ʦ"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y")]
PONT = re.compile(r'([,.!?;:—…"“”()]+)')


@functools.lru_cache(maxsize=65536)
def espeak(trecho):
    out = subprocess.run(["espeak-ng", "-v", "pt-br", "-q", "--ipa", "--tie=^", trecho],
                         capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def fonemas(texto):
    ps = ""
    for p in PONT.split(texto):
        if not p.strip():
            continue
        if PONT.fullmatch(p.strip()):
            ps = ps.rstrip() + p.strip().replace("(", "“").replace(")", "”") + " "
        else:
            ps += espeak(p) + " "
    for a, b in E2M:
        ps = ps.replace(a, b)
    return ps.replace("^", "").strip()
