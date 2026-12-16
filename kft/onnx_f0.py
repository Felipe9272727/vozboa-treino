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


JANELA = 17
DESLOC_ST = 0.0
ENTRADAS = False


def main(ent, sai, k):
    m = onnx.load(ent)
    g = m.graph
    alvo = "/encoder/Reshape_output_0"                  # curva de F0 que entra no decodificador (fp32 e quantizado)
    prod = [n for n in g.node if alvo in n.output][0]
    sq = [n for n in g.node if prod.input[0] in n.output][0]
    assert prod.op_type == "Reshape" and sq.op_type == "Squeeze" and "F0_proj" in sq.input[0], (prod, sq)
    usos = consumidores(g, alvo)
    print("tensor F0:", alvo, "-> consumido por", [(n.name, n.op_type) for n in usos])
    P = "vozboa_f0_"
    novo = P + "saida"
    cst = lambda nome, v: numpy_helper.from_array(np.array(v, np.float32), P + nome)
    g.initializer.extend([cst("piso", 60.0), cst("k", k), cst("um", 1.0), cst("eps", 1e-6)])
    J = JANELA
    g.initializer.extend([numpy_helper.from_array(np.ones((1, 1, J), np.float32), P + "w"),
                          numpy_helper.from_array(np.array([1, 1, -1], np.int64), P + "f3"), cst("um1", 1.0), cst("ln2_12", float(np.log(2) / 12))])
    if ENTRADAS:   # k e semitons viram entradas do modelo (cada bloco/emoção escolhe os seus)
        g.input.extend([helper.make_tensor_value_info(P + "k_in", TensorProto.FLOAT, [1]),
                        helper.make_tensor_value_info(P + "st_in", TensorProto.FLOAT, [1])])
        kn, stn = P + "k_in", P + "st_in"
    else:
        g.initializer.extend([cst("k_fixo", k), cst("st_fixo", DESLOC_ST)])
        kn, stn = P + "k_fixo", P + "st_fixo"
    nos = [
        helper.make_node("Sub", [kn, P + "um1"], [P + "km1"]),
        helper.make_node("Mul", [stn, P + "ln2_12"], [P + "desl"]),
        helper.make_node("Greater", [alvo, P + "piso"], [P + "v"]),
        helper.make_node("Cast", [P + "v"], [P + "vf"], to=TensorProto.FLOAT),
        helper.make_node("Max", [alvo, P + "um"], [P + "f"]),
        helper.make_node("Log", [P + "f"], [P + "lf"]),
        helper.make_node("Mul", [P + "lf", P + "vf"], [P + "lfv"]),
        helper.make_node("ReduceSum", [P + "lfv"], [P + "s"], keepdims=1),
        helper.make_node("ReduceSum", [P + "vf"], [P + "n"], keepdims=1),
        helper.make_node("Add", [P + "n", P + "eps"], [P + "n2"]),
        helper.make_node("Div", [P + "s", P + "n2"], [P + "lmu"]),
        # linha melódica lenta: média móvel dos pontos sonoros (Conv com pesos 1)
        helper.make_node("Shape", [alvo], [P + "forma"]),
        helper.make_node("Reshape", [P + "lfv", P + "f3"], [P + "lfv3"]),
        helper.make_node("Reshape", [P + "vf", P + "f3"], [P + "vf3"]),
        helper.make_node("Conv", [P + "lfv3", P + "w"], [P + "num3"], pads=[J // 2, J // 2]),
        helper.make_node("Conv", [P + "vf3", P + "w"], [P + "den3"], pads=[J // 2, J // 2]),
        helper.make_node("Reshape", [P + "num3", P + "forma"], [P + "num"]),
        helper.make_node("Reshape", [P + "den3", P + "forma"], [P + "den"]),
        helper.make_node("Max", [P + "den", P + "eps"], [P + "den2"]),
        helper.make_node("Div", [P + "num", P + "den2"], [P + "lento0"]),
        helper.make_node("Greater", [P + "den", P + "eps"], [P + "temden"]),
        helper.make_node("Where", [P + "temden", P + "lento0", P + "lmu"], [P + "lento"]),
        helper.make_node("Sub", [P + "lento", P + "lmu"], [P + "d"]),
        helper.make_node("Mul", [P + "d", P + "km1"], [P + "dk"]),
        helper.make_node("Add", [P + "lf", P + "dk"], [P + "l1"]),
        helper.make_node("Add", [P + "l1", P + "desl"], [P + "l2"]),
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
    if len(sys.argv) > 4:
        JANELA = int(sys.argv[4])
    if len(sys.argv) > 5:
        if sys.argv[5] == "entradas":
            ENTRADAS = True
        else:
            DESLOC_ST = float(sys.argv[5])
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
