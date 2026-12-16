import json, glob, os
linhas = []
for f in sorted(glob.glob("tudo/*/entender.json")):
    j = json.load(open(f)); linhas.append((j["wer_medio"], os.path.basename(os.path.dirname(f))))
linhas.sort()
with open("tudo/RESUMO.txt", "w") as o:
    for w, n in linhas:
        o.write(f"{w:.3f}  {n}\n")
print(open("tudo/RESUMO.txt").read())
