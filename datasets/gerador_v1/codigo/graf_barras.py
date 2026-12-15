# Barras: 9 a 14 categorias, sem rótulos de valor, com quase-empates planejados.
# - as duas maiores barras diferem cerca de 2–4% e ficam longe uma da outra;
# - o par A/B da comparação difere cerca de 3–5% e também fica afastado;
# - duas barras ficam logo abaixo e logo acima do valor de referência v;
# - metade dos gráficos tem uma barra muito baixa (difícil de contar);
# - gráficos pares são verticais e ímpares horizontais;
# - aparência pelo estilo sorteado (cor, largura e contorno das barras).
import matplotlib.pyplot as plt
import numpy as np

from graf_comum import escolher, estilo, gerador, grade, longe_da_grade, nomes, salvar_csv, salvar_figura, teto


def _valores(r, n):
    gaps = r.uniform(0.045, 0.11, n - 1)
    gaps[-1] = r.uniform(0.018, 0.03)
    t_ab = int(r.integers(n // 2, n - 2))                   # par A/B entre as barras mais altas
    t_v = int(r.choice([t for t in range(1, n - 2) if t != t_ab]))
    gaps[t_v] = r.uniform(0.02, 0.035)
    gaps[t_ab] = r.uniform(0.025, 0.04)
    base = r.uniform(0.03, 0.06) if r.random() < 0.5 else r.uniform(0.15, 0.3)
    s = base + np.concatenate([[0], np.cumsum(gaps)])
    s = s / s[-1] * r.uniform(68, 94)
    mid = (s[t_v] + s[t_v + 1]) / 2
    v = round(mid / 5) * 5
    if s[0] + v - mid < 1:
        v += 5
    return np.round(s + v - mid, 1), v, t_v, t_ab


def _posicoes(r, n, pares):
    while True:
        pos = r.permutation(n)
        if all(abs(int(pos[a]) - int(pos[b])) >= 3 for a, b in pares):
            return pos


def gerar(i):
    r = gerador("BAR", i)
    gid = f"BAR-{i + 1:03d}"
    n = int(r.integers(9, 15))
    s, v, t_v, t_ab = _valores(r, n)
    pos = _posicoes(r, n, [(n - 2, n - 1), (t_ab, t_ab + 1)])
    vals = np.empty(n)
    vals[pos] = s
    cats = nomes(r, n)
    top = vals.max()

    E = estilo("BAR", i)
    largura = E.sorteia([0.55, 0.7, 0.8])
    barras = {"color": E.cor(), "edgecolor": E.tinta if E.r.random() < 0.4 else "none", "linewidth": 0.6}
    with E.contexto():
        fig, ax = plt.subplots()
        if i % 2:
            ax.barh(cats[::-1], vals[::-1], height=largura, **barras)
            ax.set_xlim(0, teto(top + 3))
            ax.set_xlabel("Valor")
            grade(ax.xaxis)
            ax.grid(axis="y", visible=False)
        else:
            ax.bar(cats, vals, width=largura, **barras)
            ax.set_ylim(0, teto(top + 3))
            ax.set_ylabel("Valor")
            grade(ax.yaxis)
            ax.grid(axis="x", visible=False)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        salvar_figura(fig, gid)
    salvar_csv(gid, ["categoria", "valor"], [(c, f"{x:.1f}") for c, x in zip(cats, vals)])

    cat = lambda k: cats[int(k)]
    a, b = int(pos[t_ab]), int(pos[t_ab + 1])
    if r.random() < 0.5:
        a, b = b, a
    leitura = ([k for k in range(n) if longe_da_grade(vals[k]) and vals[k] > 0.15 * top]
               or [k for k in range(n) if vals[k] > 0.15 * top])
    pares = [(p, q) for p in range(n) for q in range(n)
             if p != q and vals[p] - vals[q] >= 0.3 * top and vals[q] > 0.15 * top]
    meio = [int(k) for k in np.argsort(vals)[n // 3: 2 * n // 3 + 1]]
    d = escolher(r, pares)
    return gid, {
        "estilo": E.nome,
        "BAR-N1-1": {"A": cat(escolher(r, leitura))},
        "BAR-N2-1": {"A": cat(a), "B": cat(b)},
        "BAR-N2-3": {"v": float(v)},
        "BAR-N3-1": {"A": cat(d[0]), "B": cat(d[1])},
        "BAR-N3-3": {"A": cat(escolher(r, meio))},
    }
