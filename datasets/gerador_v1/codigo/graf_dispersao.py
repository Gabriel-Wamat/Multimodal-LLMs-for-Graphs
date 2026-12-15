# Dispersão: 20 a 30 pontos em eixos 0–100; correlação-alvo em 5 níveis (−0,9 a 0,9), 24 gráficos cada.
# - metade dos gráficos (blocos alternados de 5) tem um ponto isolado dentro da nuvem
#   (≥ 4× a distância típica entre vizinhos); nos demais nenhum ponto passa de 2× essa distância;
# - 1 ou 2 pares de pontos parcialmente sobrepostos (dificulta a contagem);
# - maior e menor Y têm um rival a 1–2 unidades, a 15+ unidades de distância no eixo X;
# - 2+ pontos ficam a até 3 unidades do valor de referência v (nenhum a menos de 0,7);
# - aparência pelo estilo sorteado (cor, formato e tamanho do marcador, cheio ou vazado).
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

from graf_comum import estilo, gerador, grade, salvar_csv, salvar_figura

ALVOS = [0.9, 0.5, 0.0, -0.5, -0.9]


def alvo(i):
    return ALVOS[i % 5]


def isolado(i):
    return (i // 5) % 2 == 0


def _ruido(r, n, z):
    """Ruído bem espalhado (quantis da normal em ordem aleatória) e sem correlação amostral com z."""
    e = r.permutation([NormalDist().inv_cdf((k + 0.5) / n) for k in range(n)])
    e -= e.mean()
    e -= (e @ z) / (z @ z) * z
    return e / e.std()


def _vizinho(P):
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    return D.min(axis=1)


def _buraco(P, r):
    """Põe um ponto no lugar mais vazio da nuvem (longe das bordas em X e dos extremos de Y)
    e abre espaço em volta dele."""
    x0, x1 = np.percentile(P[:, 0], [15, 85])
    xs, ys = np.meshgrid(np.arange(x0, x1, 1.0), np.arange(P[:, 1].min() + 8, P[:, 1].max() - 8, 1.0))
    C = np.column_stack([xs.ravel(), ys.ravel()]) + r.uniform(-0.5, 0.5, 2)
    d = np.hypot(C[:, None, 0] - P[None, :, 0], C[:, None, 1] - P[None, :, 1]).min(axis=1)
    pt = C[int(np.argmax(d))]
    fica = np.hypot(*(P - pt).T) >= 4.4 * np.median(_vizinho(P))
    if (~fica).sum() > 14:
        return None
    return np.vstack([P[fica], pt])


def _padronizar(P, a):
    """Ajusta Y para a correlação amostral ser exatamente a, mantendo o padrão dos resíduos."""
    zx = (P[:, 0] - P[:, 0].mean()) / P[:, 0].std()
    y = P[:, 1]
    e = y - np.polyval(np.polyfit(zx, y, 1), zx)
    Q = P.copy()
    Q[:, 1] = y.mean() + y.std() * (a * zx + np.sqrt(1 - a ** 2) * e / e.std())
    return Q


def _rival(P, maior, r, fixo):
    k = int(np.argmax(P[:, 1]) if maior else np.argmin(P[:, 1]))
    longe = [j for j in range(len(P)) if abs(P[j, 0] - P[k, 0]) >= 15 and j != fixo]
    if not longe:
        return None
    q = max(longe, key=lambda j: P[j, 1]) if maior else min(longe, key=lambda j: P[j, 1])
    novo = P[k, 1] + (-1 if maior else 1) * r.uniform(1.0, 2.0)
    if abs(novo - P[q, 1]) > 8:
        return None
    P[q, 1] = novo
    return k, q


def _tentar(r, i):
    a, iso = alvo(i), isolado(i)
    n = int(r.integers(20, 31)) + (10 if iso else 0)       # os isolados perdem pontos ao abrir espaço
    x = np.linspace(8, 92, n) + r.uniform(-0.4, 0.4, n) * 84 / n
    z = (x - x.mean()) / x.std()
    y = 50 + r.uniform(13, 16) * (a * z + np.sqrt(1 - a ** 2) * _ruido(r, n, z))
    P = np.column_stack([x, y])
    fixo = None
    if iso:
        P = _buraco(P, r)
        if P is None:
            return None
        P = _padronizar(P, a)                               # o buraco desloca a correlação; corrige
        fixo = len(P) - 1
        if P[fixo, 1] in (P[:, 1].max(), P[:, 1].min()):
            return None
    topo, base = _rival(P, True, r, fixo), _rival(P, False, r, fixo)
    if topo is None or base is None:
        return None
    nn = _vizinho(P)
    med = np.median(nn)
    outros = [j for j in range(len(P)) if j != fixo]
    if nn[outros].max() > 2.0 * med or (fixo is not None and nn[fixo] < 4.0 * med):
        return None
    for _ in range(int(r.integers(1, 3))):                 # pares sobrepostos, longe dos extremos
        j = int(r.choice([j for j in outros if j not in (*topo, *base)]))
        ang = r.uniform(0, 2 * np.pi)
        P = np.vstack([P, P[j] + 0.9 * np.array([np.cos(ang), np.sin(ang)])])
    P = np.round(P, 1)
    if P.min() < 2 or P.max() > 98:
        return None
    ys = np.sort(P[:, 1])
    if ys[-1] - ys[-2] < 0.9 or ys[1] - ys[0] < 0.9:      # maior e menor Y sem empate
        return None
    if abs(np.corrcoef(P[:, 0], P[:, 1])[0, 1] - a) > 0.08:
        return None
    vs = [v for v in range(20, 85, 5)
          if np.abs(P[:, 1] - v).min() >= 0.7 and (np.abs(P[:, 1] - v) <= 3).sum() >= 2]
    return (P, vs) if vs else None


def gerar(i):
    r = gerador("DIS", i)
    gid = f"DIS-{i + 1:03d}"
    while True:
        res = _tentar(r, i)
        if res:
            break
    P, vs = res
    P = P[r.permutation(len(P))]

    E = estilo("DIS", i)
    cor = E.cor()
    marcador = E.sorteia(["o", "s", "^", "D"])
    tamanho = E.sorteia([30, 40, 55])
    if E.r.random() < 0.3:                               # vazado
        pontos = {"facecolors": "none", "edgecolors": cor, "linewidths": 1.3}
    else:
        pontos = {"color": cor, "alpha": 0.75, "edgecolor": E.tinta, "linewidth": 0.5}
    with E.contexto():
        fig, ax = plt.subplots()
        ax.scatter(P[:, 0], P[:, 1], s=tamanho, marker=marcador, **pontos)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        grade(ax.xaxis)
        grade(ax.yaxis)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        salvar_figura(fig, gid)
    salvar_csv(gid, ["x", "y"], [(f"{a:.1f}", f"{b:.1f}") for a, b in P])
    return gid, {"estilo": E.nome, "DIS-N2-3": {"v": float(vs[int(r.integers(len(vs)))])}}
