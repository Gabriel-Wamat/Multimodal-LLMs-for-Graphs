# Histograma: 9 a 17 faixas, contagens tiradas de uma densidade suave (sem picos espúrios).
# - toda barra tem pelo menos 3% da altura da maior (nada vazio ou invisível nas pontas);
# - 4 formas em rodízio (30 gráficos cada): simétrica, assimétrica à direita, bimodal com picos
#   desiguais e assimétrica à esquerda; a forma é confirmada pelo coeficiente de assimetria;
# - as duas faixas mais altas diferem só 3–8%;
# - um terço dos gráficos de cada forma tem uma faixa isolada na cauda (separada por faixas vazias);
# - a mediana nunca cai perto de um limite de faixa (acumulado longe de 50% nas bordas);
# - aparência pelo estilo sorteado (cor e contorno das faixas).
import math

import matplotlib.pyplot as plt
import numpy as np

from graf_comum import escolher, estilo, gerador, longe_da_grade, salvar_csv, salvar_figura
from matplotlib.ticker import MultipleLocator

FORMAS = ["simétrica", "assimétrica à direita", "bimodal", "assimétrica à esquerda"]


def forma(i):
    return FORMAS[i % 4]


def isolada(i):
    return (i // 4) % 3 == 1


def _densidade(forma, u, nb, r):
    normal = lambda m, s: np.exp(-0.5 * ((u - m) / s) ** 2)
    if forma == "simétrica":
        return normal(nb / 2 + r.uniform(-0.6, 0.6), nb * r.uniform(0.13, 0.17))
    if forma == "bimodal":
        m1 = nb * r.uniform(0.27, 0.33)
        return normal(m1, nb * 0.08) + r.uniform(0.55, 0.75) * normal(m1 + nb * r.uniform(0.38, 0.45), nb * 0.08)
    a = r.uniform(3.0, 4.5)
    esc = nb / (a + 4 * math.sqrt(a)) * r.uniform(0.9, 1.05)
    w = (u - 0.2) / esc if forma == "assimétrica à direita" else (nb - 0.2 - u) / esc
    w = np.clip(w, 1e-9, None)
    return np.exp((a - 1) * np.log(w) - w)


def _picos(c):
    v = [c[0]] + [c[k] for k in range(1, len(c)) if c[k] != c[k - 1]]
    return sum(1 for k in range(len(v)) if (k == 0 or v[k] > v[k - 1]) and (k == len(v) - 1 or v[k] > v[k + 1]))


def assimetria(c):
    """Coeficiente de assimetria das contagens, tomando o centro de cada faixa."""
    k = np.arange(len(c)) + 0.5
    m = (k * c).sum() / c.sum()
    s = np.sqrt(((k - m) ** 2 * c).sum() / c.sum())
    return float(((k - m) ** 3 * c).sum() / c.sum() / s ** 3)


def _forma_confere(fm, c):
    g = assimetria(c)
    return {"simétrica": abs(g) <= 0.15, "assimétrica à direita": g >= 0.45,
            "assimétrica à esquerda": g <= -0.45, "bimodal": True}[fm]


def _tentar(r, i, nb):
    fm, iso = forma(i), isolada(i)
    u = np.linspace(0, nb, nb * 40 + 1)
    dens = _densidade(fm, u, nb, r)
    massa = np.array([dens[k * 40:(k + 1) * 40].sum() for k in range(nb)])
    c = np.round(massa / massa.sum() * r.integers(300, 800)).astype(int)
    vis = np.nonzero(c >= 0.03 * c.max())[0]
    c = c[vis[0]:vis[-1] + 1]                  # corta as pontas vazias ou quase invisíveis
    if c.min() < 0.03 * c.max() or not 9 <= len(c) <= 14:
        return None
    if not iso and not _forma_confere(fm, c):
        return None
    if iso:                                    # 2 faixas vazias + 1 faixa isolada na cauda
        cauda = np.array([0, 0, max(3, int(round(c.max() * r.uniform(0.04, 0.07))))])   # visível, mas pequena
        esquerda = fm == "assimétrica à esquerda"
        c = np.concatenate([cauda[::-1], c]) if esquerda else np.concatenate([c, cauda])
        if (c[3] if esquerda else c[-4]) > 0.05 * c.max():   # a distribuição tem de terminar baixa antes do vão
            return None
    top = np.sort(c)[::-1]
    if not (max(3, 0.03 * top[0]) <= top[0] - top[1] <= 0.08 * top[0]):
        return None
    esperado = 2 if fm == "bimodal" else 1
    if _picos(c) != esperado + (1 if iso else 0):
        return None
    acum = np.cumsum(c) / c.sum()
    if np.min(np.abs(acum - 0.5)) < 0.03:
        return None
    return c


def gerar(i):
    r = gerador("HIS", i)
    gid = f"HIS-{i + 1:03d}"
    while True:
        c = _tentar(r, i, int(r.integers(12, 18)))
        if c is not None:
            break
    nb = len(c)
    w = int(escolher(r, [2, 5, 10]))
    e = w * int(r.integers(0, 6)) * 2 + w * np.arange(nb + 1)
    faixa = lambda k: f"{e[k]}–{e[k + 1]}"
    passo = 10 if c.max() <= 90 else 20 if c.max() <= 180 else 50

    E = estilo("HIS", i)
    contorno = E.sorteia([(E.fundo, 1.0), (E.tinta, 0.6), ("none", 0)])
    with E.contexto():
        fig, ax = plt.subplots()
        ax.bar(e[:-1], c, width=w, align="edge", color=E.cor(), edgecolor=contorno[0], linewidth=contorno[1])
        ax.set_xticks(e)
        plt.setp(ax.get_xticklabels(), rotation=45, fontsize=9)
        ax.yaxis.set_major_locator(MultipleLocator(passo))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Valor")
        ax.set_ylabel("Frequência")
        salvar_figura(fig, gid)
    salvar_csv(gid, ["faixa_inicio", "faixa_fim", "contagem"], [(e[k], e[k + 1], int(c[k])) for k in range(nb)])

    ler = [k for k in range(nb) if c[k] >= 0.2 * c.max() and longe_da_grade(c[k], passo)] or [int(np.argmax(c))]
    pares = [(p, q) for p in range(nb) for q in range(p + 3, nb)
             if c[p] > 0.15 * c.max() and 0.03 <= abs(c[p] - c[q]) / max(c[p], c[q]) <= 0.08]
    if not pares:
        pares = [(p, q) for p in range(nb) for q in range(p + 2, nb) if c[p] != c[q] and min(c[p], c[q]) > 0]
    a, b = escolher(r, pares)
    if r.random() < 0.5:
        a, b = b, a
    acum = np.cumsum(c) / c.sum()
    bordas = [k + 1 for k in range(nb - 1) if 0.2 <= acum[k] <= 0.8]
    # forma (simétrica/assimétrica) não se aplica a bimodal nem a gráfico com faixa isolada; picos, só sem faixa isolada
    fora = (["HIS-N2-1"] if forma(i) == "bimodal" or isolada(i) else []) + (["HIS-N2-2"] if isolada(i) else [])
    return gid, {"estilo": E.nome,
                 "HIS-N1-1": {"f": faixa(escolher(r, ler))},
                 "HIS-N2-3": {"f1": faixa(a), "f2": faixa(b)},
                 "HIS-N3-2": {"v": int(e[escolher(r, bordas)])},
                 "nao_se_aplica": fora}
