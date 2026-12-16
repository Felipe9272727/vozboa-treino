import sys, onnx
m = onnx.load(sys.argv[1]); g = m.graph
cons = {}
for n in g.node:
    for x in n.input: cons.setdefault(x, []).append(n)
for n in g.node:
    if "F0_proj" in n.name or any("F0_proj" in o for o in n.output):
        print("PROD", n.op_type, n.name, list(n.input)[:3], "->", list(n.output))
        fr = list(n.output)
        for nivel in range(4):
            prox = []
            for t in fr:
                for c in cons.get(t, []):
                    print("  " * (nivel + 1), nivel, c.op_type, c.name, "in:", [i for i in c.input][:3], "->", list(c.output))
                    prox += list(c.output)
            fr = prox[:6]
print("entradas:", [(i.name) for i in g.input], "saídas:", [o.name for o in g.output])
