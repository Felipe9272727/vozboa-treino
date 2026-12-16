"""Insere no ONNX do Kokoro a ampliação da melodia (mesma conta de comum.ampliar_f0), com k fixo no grafo.

  python kft/onnx_f0.py <entrada.onnx> <saida.onnx> <k>

Acha a projeção de F0 do preditor (Conv cujo nome tem 'F0_proj'), segue até o tensor que o decodificador consome
e troca esse tensor por: onde F0 > 60 Hz -> mu * (F0/mu)^k, com mu = média geométrica dos pontos sonoros.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def consumidores(g, nome):
    return [n for n in g.node if nome in n.input]


def main(ent, sai, k):
    m = onnx.load(ent)
    g = m.graph
    convs = [n for n in g.node if "F0_proj" in n.name]
    print("nós F0_proj:", [(n.name, n.op_type) for n in convs])
    conv = [n for n in convs if n.op_type in ("Conv", "ConvInteger", "Add")][-1] if convs else None
    if conv is None:
        raise SystemExit("não achei F0_proj")
    alvo = conv.output[0]
    # pula Squeeze/Reshape/DequantizeLinear logo depois da projeção
    for _ in range(4):
        cs = consumidores(g, alvo)
        if len(cs) == 1 and cs[0].op_type in ("Squeeze", "Reshape", "DequantizeLinear", "Add") and "F0_proj" in (cs[0].name + "F0_proj"):
            if cs[0].op_type == "Add" and "F0_proj" not in cs[0].name:
                break
            alvo = cs[0].output[0]
        else:
            break
    usos = consumidores(g, alvo)
    print("tensor F0:", alvo, "-> consumido por", [(n.name, n.op_type) for n in usos])
    P = "vozboa_f0_"
    novo = P + "saida"
    cst = lambda nome, v: numpy_helper.from_array(np.array(v, np.float32), P + nome)
    g.initializer.extend([cst("piso", 60.0), cst("k", k), cst("um", 1.0), cst("eps", 1e-6)])
    nos = [
        helper.make_node("Greater", [alvo, P + "piso"], [P + "v"]),
        helper.make_node("Cast", [P + "v"], [P + "vf"], to=TensorProto.FLOAT),
        helper.make_node("Max", [alvo, P + "um"], [P + "f"]),
        helper.make_node("Log", [P + "f"], [P + "lf"]),
        helper.make_node("Mul", [P + "lf", P + "vf"], [P + "lfv"]),
        helper.make_node("ReduceSum", [P + "lfv"], [P + "s"], keepdims=1),
        helper.make_node("ReduceSum", [P + "vf"], [P + "n"], keepdims=1),
        helper.make_node("Add", [P + "n", P + "eps"], [P + "n2"]),
        helper.make_node("Div", [P + "s", P + "n2"], [P + "lmu"]),
        helper.make_node("Sub", [P + "lf", P + "lmu"], [P + "d"]),
        helper.make_node("Mul", [P + "d", P + "k"], [P + "dk"]),
        helper.make_node("Add", [P + "dk", P + "lmu"], [P + "l2"]),
        helper.make_node("Exp", [P + "l2"], [P + "f2"]),
        helper.make_node("Where", [P + "v", P + "f2", alvo], [novo]),
    ]
    for n in usos:
        for i, x in enumerate(n.input):
            if x == alvo:
                n.input[i] = novo
    for o in g.output:
        if o.name == alvo:
            raise SystemExit("F0 é saída do grafo; não esperado")
    # insere os nós logo depois do produtor (mantém ordem topológica)
    prod = [i for i, n in enumerate(g.node) if alvo in n.output][0]
    for j, n in enumerate(nos):
        g.node.insert(prod + 1 + j, n)
    onnx.save(m, sai)
    print("ok", sai, "k =", k)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
