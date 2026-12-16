"""Gera o config StyleTTS2 a partir do config do kikiri, com caminhos e tamanhos para CPU.
  python config_treino.py <base.yml> <saida.yml> chave=valor ..."""
import sys, yaml

c = yaml.safe_load(open(sys.argv[1]))
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    try:
        v = yaml.safe_load(v)
    except Exception:
        pass
    alvo = c
    partes = k.split(".")
    for p in partes[:-1]:
        alvo = alvo.setdefault(p, {})
    alvo[partes[-1]] = v
yaml.safe_dump(c, open(sys.argv[2], "w"), allow_unicode=True, sort_keys=False)
print(open(sys.argv[2]).read()[:1500])
