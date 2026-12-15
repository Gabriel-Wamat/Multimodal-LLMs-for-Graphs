# Boxplot: 4 a 6 grupos, dados brutos gerados e estatísticas calculadas pelo próprio matplotlib.
# - as duas maiores medianas diferem 0,8–1,6 unidade (escala 0–100);
# - as duas maiores caixas (IQR) diferem 5–9%;
# - o par da pergunta de sobreposição tem as caixas quase se tocando (vão ou sobreposição de 0,8–2);
# - alguns grupos têm outliers, às vezes dois quase no mesmo valor (difícil de contar);
# - aparência pelo estilo sorteado (cores, largura das caixas, marcador dos outliers; metade na horizontal).
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import boxplot_stats
from matplotlib.colors import to_rgba

from graf_comum import escolher, estilo, gerador, grade, longe_da_grade, nomes, salvar_csv, salvar_figura


def _forma(r, n):
    """Amostra padronizada (mediana 0, IQR 1), às vezes assimétrica, com 0–3 outliers."""
    x = r.gamma(4, 1, n) if r.random() < 0.4 else r.normal(0, 1, n)
    q1, md, q3 = np.percentile(x, [25, 50, 75])
    x = (x - md) / (q3 - q1)
    k = int(r.integers(0, 4))
    if k:
        lado = r.choice([-1, 1])
        ext = lado * r.uniform(2.2, 3.2, k)
        if k >= 2 and r.random() < 0.5:
            ext[1] = ext[0] + lado * 0.12          # dois outliers parcialmente sobrepostos
        x = np.concatenate([x, ext])
    return x


def _tentar(r, g):
    iqr = r.uniform(7, 12, g)
    i1, i2 = (int(j) for j in r.choice(g, 2, replace=False))
    iqr[i1] = r.uniform(15, 19)
    iqr[i2] = iqr[i1] * (1 - r.uniform(0.05, 0.09))
    X = [_forma(r, int(r.integers(30, 70))) * iqr[j] for j in range(g)]
    papeis = [int(j) for j in r.permutation(g)]     # topo1, topo2, sobreposição baixo, sobreposição alto, demais
    st = lambda x: boxplot_stats(x)[0]
    t1, t2, b, a = papeis[:4]
    med = {t1: r.uniform(62, 70)}
    med[t2] = med[t1] - r.uniform(0.8, 1.6)
    med[b] = r.uniform(25, 38)
    s_b, s_a = st(X[b]), st(X[a])
    vao = r.choice([-1, 1]) * r.uniform(0.8, 2.0)
    med[a] = med[b] + (s_b["q3"] - s_b["med"]) + vao + (s_a["med"] - s_a["q1"])
    for j in papeis[4:]:
        med[j] = r.uniform(20, med[t2] - 6)
    if med[a] > med[t2] - 5:
        return None
    X = [np.round(X[j] + med[j], 1) for j in range(g)]
    S = [st(x) for x in X]
    if min(x.min() for x in X) < 1 or max(x.max() for x in X) > 99:
        return None
    meds = sorted((s["med"] for s in S), reverse=True)
    iqrs = sorted((s["iqr"] for s in S), reverse=True)
    if not (0.5 <= meds[0] - meds[1] <= 2.0) or meds[1] - meds[2] < 4:
        return None
    if not (0.90 * iqrs[0] <= iqrs[1] <= 0.96 * iqrs[0]) or iqrs[2] > 0.85 * iqrs[1]:
        return None
    if not 0.6 <= abs(S[a]["q1"] - S[b]["q3"]) <= 2.2:      # caixas do par quase se tocando
        return None
    return X, S, (a, b)


def gerar(i):
    r = gerador("BOX", i)
    gid = f"BOX-{i + 1:03d}"
    while True:
        g = int(r.integers(4, 7))
        res = _tentar(r, g)
        if res:
            break
    X, S, (a, b) = res
    cats = nomes(r, g, prefixo="Grupo")

    E = estilo("BOX", i)
    horizontal = E.r.random() < 0.5
    marcador = E.sorteia(["o", "D", "x", "+"])
    linha = {"color": E.tinta, "linewidth": 1.0}
    with E.contexto():
        fig, ax = plt.subplots()
        ax.boxplot(X, tick_labels=cats, widths=E.sorteia([0.45, 0.55, 0.65]), patch_artist=True,
                   orientation="horizontal" if horizontal else "vertical",
                   boxprops={"facecolor": to_rgba(E.cor(), 0.35), "edgecolor": E.tinta, "linewidth": 1.0},
                   whiskerprops=linha, capprops=linha,
                   medianprops={"color": E.destaque, "linewidth": 1.8},
                   flierprops={"marker": marcador, "markersize": 5, "markerfacecolor": "none",
                               "markeredgecolor": E.tinta})
        (ax.set_xlim if horizontal else ax.set_ylim)(0, 100)
        (ax.set_xlabel if horizontal else ax.set_ylabel)("Valor")
        grade(ax.xaxis if horizontal else ax.yaxis)
        ax.grid(axis="y" if horizontal else "x", visible=False)
        if horizontal:
            ax.invert_yaxis()                          # Grupo A em cima
        salvar_figura(fig, gid)
    salvar_csv(gid, ["grupo", "valor"], [(cats[j], f"{v:.1f}") for j in range(g) for v in X[j]])

    if r.random() < 0.5:
        a, b = b, a
    ler = [j for j in range(g) if longe_da_grade(S[j]["med"])] or list(range(g))
    topo = [j for j in range(g) if longe_da_grade(S[j]["whishi"])] or list(range(g))
    com_out = [j for j in range(g) if len(S[j]["fliers"]) >= 2] or [j for j in range(g) if len(S[j]["fliers"])] or list(range(g))
    largos = [j for j in range(g) if S[j]["iqr"] >= 12] or list(range(g))
    difs = [(p, q) for p in range(g) for q in range(g) if S[p]["med"] - S[q]["med"] >= 15] or [(0, 1)]
    d = escolher(r, difs)
    return gid, {
        "estilo": E.nome,
        "BOX-N1-1": {"A": cats[escolher(r, ler)]},
        "BOX-N1-2": {"A": cats[escolher(r, topo)]},
        "BOX-N1-3": {"A": cats[escolher(r, com_out)]},
        "BOX-N2-3": {"A": cats[a], "B": cats[b]},
        "BOX-N3-1": {"A": cats[escolher(r, largos)]},
        "BOX-N3-2": {"A": cats[d[0]], "B": cats[d[1]]},
        "BOX-N3-3": {"A": cats[escolher(r, largos)]},
    }
