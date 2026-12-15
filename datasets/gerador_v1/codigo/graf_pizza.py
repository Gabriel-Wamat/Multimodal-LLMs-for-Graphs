# Pizza: 6 a 9 fatias, sem percentuais escritos, ordem e ângulo inicial aleatórios.
# - as duas maiores fatias diferem 0,9–1,6 ponto percentual e não ficam lado a lado;
# - a maior fatia fica 2–5 pontos acima ou abaixo de 25% (pergunta do "um quarto");
# - o par A/B da comparação difere 0,9–1,4 ponto; as demais diferem pelo menos 1,6;
# - metade dos gráficos usa legenda (exige casar cores) e metade usa rótulos diretos;
# - aparência pelo estilo sorteado (paleta em ordem sorteada; 40% em formato de rosca).
import matplotlib.pyplot as plt
import numpy as np

from graf_comum import escolher, estilo, gerador, nomes, salvar_csv, salvar_figura


def _percentuais(r, k):
    while True:
        top1 = r.uniform(20, 23) if r.random() < 0.5 else r.uniform(27, 30)
        top2 = top1 - r.uniform(0.9, 1.6)
        gaps = r.uniform(1.6, 4.5, k - 3)
        t_ab = int(r.integers(0, k - 3))
        gaps[t_ab] = r.uniform(0.9, 1.4)
        resto = -np.concatenate([[0], np.cumsum(gaps)])
        resto += (100 - top1 - top2 - resto.sum()) / (k - 2)
        if resto.min() >= 3 and resto.max() <= top2 - 1.6:
            p = np.round(np.concatenate([[top1, top2], resto]), 1)
            p[-1] = round(p[-1] + 100 - p.sum(), 1)
            return p, t_ab + 2


def _longe(pos, a, b, k):
    d = abs(int(pos[a]) - int(pos[b]))
    return min(d, k - d) >= 2


def gerar(i):
    r = gerador("PIZ", i)
    gid = f"PIZ-{i + 1:03d}"
    k = int(r.integers(6, 10))
    p, t_ab = _percentuais(r, k)          # p em ordem decrescente
    while True:
        pos = r.permutation(k)            # pos[j] = posição na pizza da j-ésima maior fatia
        if _longe(pos, 0, 1, k) and _longe(pos, t_ab, t_ab + 1, k):
            break
    cats = nomes(r, k, prefixo="Categoria")
    vals = np.empty(k)
    vals[pos] = p
    inicio, anti_horario = float(r.uniform(0, 360)), bool(r.random() < 0.5)

    E = estilo("PIZ", i)
    cores = E.cores(k)
    fatia = {"edgecolor": E.fundo, "linewidth": 1.2}
    if E.r.random() < 0.4:
        fatia["width"] = E.sorteia([0.45, 0.55])     # rosca
    legenda = i % 2 == 0
    with E.contexto():
        fig, ax = plt.subplots()
        ax.grid(False)
        fatias, _ = ax.pie(vals, labels=None if legenda else cats, colors=cores, labeldistance=1.08,
                           startangle=inicio, counterclock=anti_horario, wedgeprops=fatia)
        if legenda:
            ax.legend(fatias, cats, loc="center left", bbox_to_anchor=(1.0, 0.5))
        ax.axis("equal")
        salvar_figura(fig, gid)
    salvar_csv(gid, ["categoria", "percentual"], [(c, f"{x:.1f}") for c, x in zip(cats, vals)])

    cat = lambda j: cats[int(pos[j])]     # j = posto (0 = maior)
    a, b = (t_ab, t_ab + 1) if r.random() < 0.5 else (t_ab + 1, t_ab)
    meio = list(range(2, k - 1))
    s1, s2 = (int(x) for x in r.choice(meio, 2, replace=False))
    pequenas = [j for j in range(2, k) if 3 <= p[0] / p[j] <= 6] or [k - 1]
    return gid, {
        "estilo": E.nome,
        "PIZ-N1-1": {"A": cat(escolher(r, meio))},
        "PIZ-N2-1": {"A": cat(a), "B": cat(b)},
        "PIZ-N2-3": {"A": cat(0)},
        "PIZ-N3-1": {"A": cat(s1), "B": cat(s2)},
        "PIZ-N3-2": {"A": cat(0), "B": cat(escolher(r, pequenas))},
        "PIZ-N3-3": {"A": cat(escolher(r, meio)), "T": int(escolher(r, [1200, 2500, 4800, 8000, 15000]))},
    }
