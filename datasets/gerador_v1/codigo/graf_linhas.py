# Linhas: 3 séries próximas ao longo de 14 a 22 anos, com legenda.
# - o máximo e o mínimo da série escolhida têm um "rival" 1–3% abaixo/acima, a 4+ anos de distância;
# - o primeiro cruzamento entre S1 e S2 é sutil (diferença de 1–5% da escala) e há outros depois;
# - em "sobe ou cai", o trajeto entre x1 e x2 faz um desvio grande na direção contrária;
# - em "qual série é maior em x", as duas primeiras diferem 1,5–3,5% da escala;
# - aparência pelo estilo sorteado (cores, espessura, marcador, tracejado e posição da legenda).
import matplotlib.pyplot as plt
import numpy as np

from graf_comum import escolher, estilo, gerador, grade, longe_da_grade, salvar_csv, salvar_figura

SERIES = ["Série A", "Série B", "Série C"]


def _series(r, m):
    t = np.arange(m)
    ys = []
    for _ in SERIES:
        y = 62 + r.uniform(-4, 4) + r.normal(0, 1, m).cumsum() * r.uniform(2.0, 3.2)
        y += r.uniform(5, 10) * np.sin(2 * np.pi * t / r.uniform(6, 11) + r.uniform(0, 6))
        ys.append(y)
    return np.array(ys)


def _rival(y, R, maior, r):
    """Aproxima o segundo pico (ou vale) do extremo, a 4+ anos de distância. None se não der."""
    p = int(np.argmax(y) if maior else np.argmin(y))
    longe = [q for q in range(len(y)) if abs(q - p) >= 4]
    q = max(longe, key=lambda j: y[j]) if maior else min(longe, key=lambda j: y[j])
    alvo = y[p] - np.sign(y[p] - y[q]) * R * r.uniform(0.012, 0.025)
    if abs(alvo - y[q]) > 0.1 * R:
        return None
    y[q] = alvo
    return p


def _cruzamento(d, R):
    if np.any(d == 0):                     # as linhas não podem se tocar em nenhum ano
        return None
    s = np.sign(d)
    trocas = [k for k in range(1, len(d)) if s[k] != s[k - 1]]
    if len(trocas) < 2 or trocas[0] < 2:
        return None
    k = trocas[0]
    if 0.01 * R <= abs(d[k]) <= 0.05 * R and 0.01 * R <= abs(d[k - 1]) <= 0.06 * R:
        return k
    return None


def _tentar(r, m):
    Y = _series(r, m)
    R = Y.max() - Y.min()
    if Y.min() < 8 or Y.max() > 118:
        return None
    s_max, s_min, s_dir = (int(x) for x in r.permutation(3))
    if _rival(Y[s_max], R, True, r) is None or _rival(Y[s_min], R, False, r) is None:
        return None
    Y = np.round(Y, 1)
    R = Y.max() - Y.min()
    alto, baixo = np.sort(Y[s_max])[::-1], np.sort(Y[s_min])
    if alto[0] - alto[1] < 0.01 * R or baixo[1] - baixo[0] < 0.01 * R:
        return None
    cruz =[(a, b, _cruzamento(Y[a] - Y[b], R)) for a in range(3) for b in range(3) if a < b]
    cruz = [c for c in cruz if c[2] is not None]
    if not cruz:
        return None
    ordem = np.sort(Y, axis=0)
    perto = [x for x in range(m) if 0.015 * R <= ordem[-1, x] - ordem[-2, x] <= 0.035 * R]
    y = Y[s_dir]
    desvios = []
    for a in range(m):
        for b in range(a + 4, m):
            net = y[b] - y[a]
            exc = (y[a] - y[a:b + 1].min()) if net > 0 else (y[a:b + 1].max() - y[a])
            if 0.03 * R <= abs(net) <= 0.10 * R and exc >= 0.15 * R:
                desvios.append((a, b))
    if not perto or not desvios:
        return None
    return Y, R, s_max, s_min, s_dir, cruz, perto, desvios


def gerar(i):
    r = gerador("LIN", i)
    gid = f"LIN-{i + 1:03d}"
    while True:
        m = int(r.integers(14, 23))
        res = _tentar(r, m)
        if res:
            break
    Y, R, s_max, s_min, s_dir, cruz, perto, desvios = res
    anos = 2001 + np.arange(m)

    E = estilo("LIN", i)
    cores = E.cores(3, E.fortes)
    tracos = ["-", "--", ":"] if E.r.random() < 0.35 else ["-", "-", "-"]
    marcador = E.sorteia(["o", "s", "^", "D", None])
    espessura = E.sorteia([1.4, 1.8, 2.2])
    legenda_acima = E.r.random() < 0.4
    with E.contexto():
        fig, ax = plt.subplots()
        for k, nome in enumerate(SERIES):
            ax.plot(anos, Y[k], color=cores[k], linestyle=tracos[k], marker=marcador, markersize=4,
                    linewidth=espessura, label=nome)
        ax.set_xticks(anos)
        plt.setp(ax.get_xticklabels(), rotation=90, fontsize=9)
        grade(ax.yaxis)
        ax.set_xlabel("Ano")
        ax.set_ylabel("Índice")
        if legenda_acima:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
        else:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        salvar_figura(fig, gid)
    salvar_csv(gid, ["ano"] + SERIES, [[int(a)] + [f"{v:.1f}" for v in Y[:, j]] for j, a in enumerate(anos)])

    a, b, _ = escolher(r, cruz)
    if r.random() < 0.5:
        a, b = b, a
    s_ler = int(r.integers(3))
    leitura = [j for j in range(m) if longe_da_grade(Y[s_ler, j])] or list(range(m))
    x1, x2 = escolher(r, desvios)
    var = [(p, q) for p in range(m) for q in range(p + 5, m) if abs(Y[s_ler, q] / Y[s_ler, p] - 1) >= 0.10] or [(0, m - 1)]
    v1, v2 = escolher(r, var)
    dif = [(p, q, j) for p in range(3) for q in range(3) for j in range(m) if p != q and Y[p, j] - Y[q, j] >= 0.25 * R]
    d1, d2, dj = escolher(r, dif) if dif else (0, 1, 0)
    ano = lambda j: int(anos[j])
    return gid, {
        "estilo": E.nome,
        "LIN-N1-1": {"S": SERIES[s_ler], "x": ano(escolher(r, leitura))},
        "LIN-N1-2": {"S": SERIES[s_max]},
        "LIN-N1-3": {"S": SERIES[s_min]},
        "LIN-N2-1": {"S": SERIES[s_dir], "x1": ano(x1), "x2": ano(x2)},
        "LIN-N2-2": {"x": ano(escolher(r, perto))},
        "LIN-N2-3": {"S1": SERIES[a], "S2": SERIES[b]},
        "LIN-N3-1": {"S": SERIES[s_ler], "x1": ano(v1), "x2": ano(v2)},
        "LIN-N3-2": {"S": SERIES[int(r.integers(3))]},
        "LIN-N3-3": {"S1": SERIES[d1], "S2": SERIES[d2], "x": ano(dj)},
    }
