# Tipos de uma série sobre categorias: barras (BAR), pizza (PIZ) e radar (RAD).
# Cada tipo tem: dados (sorteio), parametros (o que as perguntas citam, escolhido no gêmeo A e repetido no B),
# gemeo (a mudança mínima que inverte a pergunta do par), perguntas (respostas calculadas só dos dados), valores_eixo,
# desenhar e tabela (o CSV do gráfico).
import copy

import matplotlib.pyplot as plt
import numpy as np

from base import (PISO, Q, ROTULOS, ROTULOS_NEG, eixo_valores, escolhe, exige, margem, limiar, nomes, series, titulo,
                  txt, valores_serie, arredonda, ordenados, FAIXAS)


def tamanho(r, spec, poucos, muitos):
    a, b = poucos if spec.densidade == "poucos" else muitos
    return int(r.integers(a, b + 1))


def afastados(r, n, pares, minimo=2):
    """Permutação das posições de exibição em que cada par (de postos) fica a pelo menos `minimo` posições."""
    for _ in range(200):
        pos = r.permutation(n)
        if n < 5 or all(abs(int(pos[a]) - int(pos[b])) >= minimo for a, b in pares):
            return pos
    return pos


def legiveis(V, fora=(), frac=0.25):
    """Nomes cujo valor tem módulo de pelo menos `frac` do maior (bons para perguntas de leitura)."""
    m = max(abs(x) for x in V.values())
    return [c for c, x in V.items() if abs(x) >= frac * m and c not in fora]


def par_distante(r, V, fora, minimo, positivo=False, razao=None):
    """Par (p, q) com V[p] − V[q] ≥ minimo (ou razão dentro do intervalo), fora dos nomes excluídos."""
    nomes_ = [c for c in V if c not in fora]
    cands = [(p, q) for p in nomes_ for q in nomes_ if p != q and V[p] - V[q] >= minimo
             and (not positivo or V[q] > 0) and (razao is None or razao[0] <= V[p] / V[q] <= razao[1])]
    exige(cands, "sem par distante")
    return escolhe(r, cands)


def ordem_desc(V):
    return sorted(V, key=lambda c: -V[c])


# ================================================================ barras
class BAR:
    sigla = "BAR"

    def dados(self, r, spec):
        n = tamanho(r, spec, (4, 6), (15, 30))
        t = int(r.integers(1, n - 2)) if n > 4 else 1          # o par A/B fica nos postos t e t+1
        vals_desc, ref, log = valores_serie(r, n, spec.faixa, [0, 1, n - 2, t], spec.estrutura)
        cats, Z, tema = nomes(r, n)
        pos = afastados(r, n, [(0, 1), (t, t + 1)])
        vals = np.empty(n)
        vals[pos] = vals_desc
        rot = escolhe(r, ROTULOS_NEG if spec.estrutura == "negativos" else ROTULOS)
        return {"cats": cats, "vals": vals, "ref": ref, "log": log, "Z": Z, "tema": tema, "rotulo": rot,
                "A": cats[pos[t]], "B": cats[pos[t + 1]]}

    def parametros(self, r, D, spec):
        V = dict(zip(D["cats"], D["vals"]))
        par = (D["A"], D["B"]) if r.random() < 0.5 else (D["B"], D["A"])
        fora = set(par)
        positivo = spec.estrutura in ("padrão", "log")
        leitura = escolhe(r, legiveis(V, fora) or legiveis(V))
        P = {"par": par, "leitura": leitura,
             "Z": escolhe(r, legiveis(V, fora | {leitura}) or legiveis(V)) if r.random() < 0.5 else D["Z"],
             "limiar": limiar(r, D["vals"], D["ref"], D["log"])[0],
             "dif": par_distante(r, V, fora, 0.3 * max(abs(x) for x in V.values()))}
        if positivo:
            P["pct"] = escolhe(r, legiveis(V, fora, 0.2) or legiveis(V, (), 0.2))
            P["razao"] = par_distante(r, V, fora, 0, positivo=True, razao=(1.3, 8))
        return P

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        i, j = D["cats"].index(P["par"][0]), D["cats"].index(P["par"][1])
        D2["vals"][i], D2["vals"][j] = D["vals"][j], D["vals"][i]
        return D2

    def valores_eixo(self, D):
        return D["vals"]

    def perguntas(self, D, P, spec):
        cats, ref, log = D["cats"], D["ref"], D["log"]
        V = {c: float(x) for c, x in zip(cats, D["vals"])}
        o = ordem_desc(V)
        g = [margem(V[o[k]], V[o[k + 1]], ref, log) for k in range(len(o) - 1)]
        out = []
        a = P["leitura"]
        out.append(Q("BAR-N1-1", {"A": a}, V[a], [V[c] for c in cats if c != a]))
        out.append(Q("BAR-N1-2", {}, o[0], margem=g[0]))
        out.append(Q("BAR-N1-3", {}, o[-1], margem=g[-1]))
        out.append(Q("BAR-N1-4", {}, len(cats)))
        z = P["Z"]
        out.append(Q("BAR-N1-5", {"Z": z}, V[z] if z in V else "não há", [V[c] for c in cats if c != z]))
        A, B = P["par"]
        out.append(Q("BAR-N2-1", {"A": A, "B": B}, "Sim" if V[A] > V[B] else "Não", margem=margem(V[A], V[B], ref, log)))
        out.append(Q("BAR-N2-2", {}, ", ".join(o[:3]), margem=min(g[0], g[1])))
        v = P["limiar"]
        out.append(Q("BAR-N2-3", {"v": txt(v)}, sum(x > v for x in V.values()),
                     margem=min(margem(v, x, ref, log) for x in V.values())))
        out.append(Q("BAR-N2-4", {}, o[1], margem=min(g[0], g[1])))
        p, q = P["dif"]
        out.append(Q("BAR-N3-1", {"A": p, "B": q}, V[p] - V[q],
                     [V[p] - V[c] for c in cats if c not in (p, q)] + [V[c] - V[q] for c in cats if c not in (p, q)]))
        xs = list(V.values())
        out.append(Q("BAR-N3-2", {}, float(np.mean(xs))))
        if "pct" in P:
            s = sum(xs)
            a = P["pct"]
            out.append(Q("BAR-N3-3", {"A": a}, 100 * V[a] / s, [100 * V[c] / s for c in cats if c != a]))
            p, q = P["razao"]
            out.append(Q("BAR-N3-4", {"A": p, "B": q}, V[p] / V[q], [V[p] / V[c] for c in cats if c not in (p, q)]))
        return out

    def desenhar(self, D, E, spec):
        cats, vals = D["cats"], D["vals"]
        n = len(cats)
        horiz = n > 14 or E.r.random() < 0.35
        cor, larg = E.cor(), E.sorteia([0.55, 0.7, 0.8])
        borda = E.tinta if E.r.random() < 0.4 else "none"
        nb = E.sorteia([5, 6, 7, 8])
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            if horiz:
                ax.barh(cats[::-1], vals[::-1], height=larg, color=cor, edgecolor=borda, linewidth=0.6, zorder=2)
                eixo_valores(ax, "x", D["ext"], spec.estrutura, nb)
                ax.set_xlabel(D["rotulo"])
                ax.grid(axis="y", visible=False)
            else:
                ax.bar(cats, vals, width=larg, color=cor, edgecolor=borda, linewidth=0.6, zorder=2)
                eixo_valores(ax, "y", D["ext"], spec.estrutura, nb)
                ax.set_ylabel(D["rotulo"])
                ax.grid(axis="x", visible=False)
                if n > 5 or max(len(c) for c in cats) > 9:
                    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            titulo(ax, E.r, D["rotulo"], D["tema"])
        return fig

    def tabela(self, D):
        return ["categoria", "valor"], [(c, repr(float(x))) for c, x in zip(D["cats"], D["vals"])]


# ================================================================ pizza
P_LIMIARES = [5, 10, 15, 20, 25, 30, 40, 50]


def percentuais(r, n, faixa, prefs):
    """Percentuais em ordem decrescente que somam 100. As diferenças decisivas (frações do círculo) ficam na faixa;
    tenta os conjuntos de `prefs` em ordem (nas pizzas com muitas fatias nem todas cabem na faixa fácil)."""
    lo, hi = FAIXAS[faixa]
    for dec in prefs:
        dec = sorted(set(k for k in dec if 0 <= k < n - 1))
        livres = [k for k in range(n - 1) if k not in dec]
        g = np.zeros(n - 1)
        for k in dec:
            g[k] = r.uniform(lo, hi)
        m0 = float(r.uniform(0.015, 0.05))
        peso = np.arange(1, n)                          # a diferença k pesa k+1 fatias na soma
        resto = 1 - n * m0 - float((peso[dec] * g[dec]).sum()) - PISO * float(peso[livres].sum())
        if resto < 0:
            for k in dec:                                # tenta a ponta de baixo da faixa
                g[k] = lo
            resto = 1 - n * m0 - float((peso[dec] * g[dec]).sum()) - PISO * float(peso[livres].sum())
        if resto < 0:
            continue
        if livres:
            w = r.dirichlet(np.ones(len(livres)))
            g[livres] = PISO + w * resto / float((peso[livres] * w).sum())
        else:
            m0 += resto / n
        p = m0 + np.concatenate([np.cumsum(g[::-1])[::-1], [0]])
        return 100 * p, dec
    raise base_rejeita("percentuais impossíveis")


def base_rejeita(msg):
    from base import Rejeita
    return Rejeita(msg)


class PIZ:
    sigla = "PIZ"

    def dados(self, r, spec):
        n = tamanho(r, spec, (3, 5), (7, 10))
        t = int(r.integers(1, max(2, n - 2))) if n > 3 else 1
        p, dec = percentuais(r, n, spec.faixa, [[0, 1, n - 2, t], [0, t, n - 2], [0, t]])
        exige(t in dec, "par fora da faixa")
        p = np.round(p, 2)
        p[0] += round(100 - p.sum(), 2)
        cats, Z, tema = nomes(r, n)
        pos = afastados(r, n, [(t, t + 1)])
        vals = np.empty(n)
        vals[pos] = p
        return {"cats": cats, "vals": vals, "Z": Z, "tema": tema, "A": cats[pos[t]], "B": cats[pos[t + 1]],
                "total": float(escolhe(r, [200, 500, 1000, 2000, 5000, 10000, 50000, 120000, 1000000]))}

    def parametros(self, r, D, spec):
        V = dict(zip(D["cats"], D["vals"]))
        par = (D["A"], D["B"]) if r.random() < 0.5 else (D["B"], D["A"])
        fora = set(par)
        leg = [c for c in V if V[c] >= 5 and c not in fora] or [c for c in V if V[c] >= 5]
        sim = r.random() < 0.5
        cands = [(c, p) for c in V if c not in fora for p in P_LIMIARES
                 if abs(V[c] - p) >= 2 * PISO * 100 and (V[c] > p) == sim]
        exige(cands, "sem limiar de fatia")
        conta = [p for p in P_LIMIARES if min(abs(x - p) for x in V.values()) >= 2 * PISO * 100]
        exige(conta, "sem limiar de contagem")
        leitura = escolhe(r, leg)
        return {"par": par, "leitura": leitura,
                "Z": escolhe(r, [c for c in leg if c != leitura] or leg) if r.random() < 0.5 else D["Z"],
                "acima": escolhe(r, cands), "p": escolhe(r, conta),
                "soma": tuple(r.permutation([c for c in V if c not in fora])[:2]) if len(V) - len(fora) >= 2
                else tuple(r.permutation(list(V))[:2]),
                "razao": par_distante(r, V, (), 0, positivo=True, razao=(1.3, 8)) if len(V) > 2 else None}

    def gemeo(self, D, P):
        return BAR.gemeo(self, D, P)

    def valores_eixo(self, D):
        return np.array([0.0, 100.0])

    def perguntas(self, D, P, spec):
        cats = D["cats"]
        V = {c: float(x) for c, x in zip(cats, D["vals"])}
        o = ordem_desc(V)
        g = [(V[o[k]] - V[o[k + 1]]) / 100 for k in range(len(o) - 1)]
        out = []
        a = P["leitura"]
        out.append(Q("PIZ-N1-1", {"A": a}, V[a], [V[c] for c in cats if c != a]))
        out.append(Q("PIZ-N1-2", {}, o[0], margem=g[0]))
        out.append(Q("PIZ-N1-3", {}, o[-1], margem=g[-1]))
        out.append(Q("PIZ-N1-4", {}, len(cats)))
        z = P["Z"]
        out.append(Q("PIZ-N1-5", {"Z": z}, V[z] if z in V else "não há", [V[c] for c in cats if c != z]))
        A, B = P["par"]
        out.append(Q("PIZ-N2-1", {"A": A, "B": B}, "Sim" if V[A] > V[B] else "Não", margem=abs(V[A] - V[B]) / 100))
        c, p = P["acima"]
        out.append(Q("PIZ-N2-2", {"A": c, "p": txt(p)}, "Sim" if V[c] > p else "Não", margem=abs(V[c] - p) / 100))
        out.append(Q("PIZ-N2-3", {}, ", ".join(o[:3]), margem=min(g[:2])))
        p = P["p"]
        out.append(Q("PIZ-N2-4", {"p": txt(p)}, sum(x > p for x in V.values()),
                     margem=min(abs(x - p) for x in V.values()) / 100))
        a, b = P["soma"]
        out.append(Q("PIZ-N3-1", {"A": a, "B": b}, V[a] + V[b],
                     [V[a] + V[c] for c in cats if c not in (a, b)] + [V[c] + V[b] for c in cats if c not in (a, b)]))
        if P["razao"]:
            a, b = P["razao"]
            out.append(Q("PIZ-N3-2", {"A": a, "B": b}, V[a] / V[b], [V[a] / V[c] for c in cats if c not in (a, b)]))
        T = D["total"]
        a = P["leitura"]
        out.append(Q("PIZ-N3-3", {"T": txt(T), "A": a}, T * V[a] / 100, [T * V[c] / 100 for c in cats if c != a]))
        return out

    def desenhar(self, D, E, spec):
        cats, vals = D["cats"], D["vals"]
        cores = E.cores(len(cats))
        inicio, horario = float(E.r.uniform(0, 360)), E.r.random() < 0.5
        rosca, legenda = E.r.random() < 0.3, E.r.random() < 0.5
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            wp = {"edgecolor": E.rc["axes.facecolor"], "linewidth": 1.2}
            if rosca:
                wp["width"] = 0.45
            ax.pie(vals, labels=None if legenda else cats, colors=cores, startangle=inicio, counterclock=not horario,
                   wedgeprops=wp, labeldistance=1.08, textprops={"color": E.tinta})
            if legenda:
                ax.legend(cats, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=E.tinta)
            ax.set_aspect("equal")
            titulo(ax, E.r, "Participação", D["tema"])
        return fig

    def tabela(self, D):
        return ["categoria", "percentual"], [(c, repr(float(x))) for c, x in zip(D["cats"], D["vals"])]


# ================================================================ radar
class RAD:
    sigla = "RAD"

    def dados(self, r, spec):
        n = tamanho(r, spec, (4, 6), (8, 12))
        k = int(r.integers(1, 4))
        cats, Z, tema = nomes(r, n)
        nomes_s, _ = series(r, k)
        K = float(r.uniform(1.2, 9.5)) * 10.0 ** int(r.integers(0, 4))
        M = np.zeros((k, n))
        t = int(r.integers(1, n - 2)) if n > 4 else 1
        for i in range(k):
            dec = [0, t] if i == 0 else [0]
            s = ordenados(r, n, spec.faixa, dec, amplitude=float(r.uniform(0.6, 0.85)))
            pos = afastados(r, n, [(t, t + 1)]) if i == 0 else r.permutation(n)
            M[i, pos] = s * K * (1 if i == 0 else float(r.uniform(0.75, 1.0)))
            if i == 0:
                A, B = cats[pos[t]], cats[pos[t + 1]]
        return {"cats": cats, "series": nomes_s, "M": arredonda(M, K), "ref": K, "Z": Z, "tema": tema, "A": A, "B": B}

    def parametros(self, r, D, spec):
        cats, S, M = D["cats"], D["series"], D["M"]
        par = (D["A"], D["B"]) if r.random() < 0.5 else (D["B"], D["A"])
        V = dict(zip(cats, M[0]))
        fora = set(par)
        leitura = escolhe(r, legiveis(V, fora) or legiveis(V))
        P = {"S": S[0], "par": par, "leitura": leitura,
             "Z": escolhe(r, legiveis(V, fora | {leitura}) or legiveis(V)) if r.random() < 0.5 else D["Z"],
             "limiar": limiar(r, M[0], D["ref"])[0],
             "dif": par_distante(r, V, fora, 0.3 * D["ref"]), "eixo": escolhe(r, [c for c in cats if c not in fora])}
        if len(S) >= 2:
            j = cats.index(P["eixo"])
            o = np.argsort(-M[:, j])
            exige(M[o[0], j] - M[o[-1], j] >= 0.15 * D["ref"], "séries próximas demais no eixo")
            P["dif_s"] = (S[o[0]], S[o[-1]])
        return P

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        i, j = D["cats"].index(P["par"][0]), D["cats"].index(P["par"][1])
        D2["M"][0, i], D2["M"][0, j] = D["M"][0, j], D["M"][0, i]
        return D2

    def valores_eixo(self, D):
        return np.concatenate([[0.0], np.ravel(D["M"])])

    def perguntas(self, D, P, spec):
        cats, S, M, ref = D["cats"], D["series"], D["M"], D["ref"]
        V = {c: float(x) for c, x in zip(cats, M[0])}
        o = ordem_desc(V)
        s0 = P["S"]
        out = []
        a = P["leitura"]
        j = cats.index(a)
        err = [V[c] for c in cats if c != a] + [float(M[i, j]) for i in range(1, len(S))]
        out.append(Q("RAD-N1-1", {"S": s0, "A": a}, V[a], err))
        out.append(Q("RAD-N1-2", {"S": s0}, o[0], margem=margem(V[o[0]], V[o[1]], ref)))
        out.append(Q("RAD-N1-3", {}, len(cats)))
        out.append(Q("RAD-N1-4", {}, len(S)))
        z = P["Z"]
        out.append(Q("RAD-N1-5", {"S": s0, "Z": z}, V[z] if z in V else "não há", [V[c] for c in cats if c != z]))
        A, B = P["par"]
        out.append(Q("RAD-N2-1", {"S": s0, "A": A, "B": B}, "Sim" if V[A] > V[B] else "Não", margem=margem(V[A], V[B], ref)))
        if len(S) >= 2:
            j = cats.index(P["eixo"])
            col = M[:, j]
            oo = np.argsort(-col)
            out.append(Q("RAD-N2-2", {"A": P["eixo"]}, S[oo[0]], margem=margem(col[oo[0]], col[oo[1]], ref)))
        v = P["limiar"]
        out.append(Q("RAD-N2-3", {"S": s0, "v": txt(v)}, sum(x > v for x in V.values()),
                     margem=min(margem(v, x, ref) for x in V.values())))
        p, q = P["dif"]
        out.append(Q("RAD-N3-1", {"S": s0, "A3": p, "B3": q}, V[p] - V[q],
                     [V[p] - V[c] for c in cats if c not in (p, q)] + [V[c] - V[q] for c in cats if c not in (p, q)]))
        out.append(Q("RAD-N3-2", {"S": s0}, float(np.mean(M[0]))))
        if len(S) >= 2:
            j = cats.index(P["eixo"])
            s1, s2 = P["dif_s"]
            i1, i2 = S.index(s1), S.index(s2)
            out.append(Q("RAD-N3-3", {"A": P["eixo"], "S1": s1, "S2": s2}, float(M[i1, j] - M[i2, j]),
                         [float(M[i1, k] - M[i2, k]) for k in range(len(cats)) if k != j]))
            med = M.mean(axis=1)
            om = np.argsort(-med)
            out.append(Q("RAD-N3-4", {}, S[om[0]], margem=margem(med[om[0]], med[om[1]], ref)))
        return out

    def desenhar(self, D, E, spec):
        cats, S, M = D["cats"], D["series"], D["M"]
        n = len(cats)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        cores = E.cores(len(S), E.fortes)
        preench, inicio = E.r.random() < 0.6, float(E.r.choice([0, np.pi / 2]))
        nb = E.sorteia([4, 5, 6])
        with plt.rc_context(E.rc):
            fig = plt.figure()
            ax = fig.add_subplot(projection="polar")
            ax.set_theta_offset(inicio)
            for i, s in enumerate(S):
                a = np.concatenate([ang, ang[:1]])
                v = np.concatenate([M[i], M[i, :1]])
                ax.plot(a, v, color=cores[i], linewidth=2, label=s, marker="o", markersize=4)
                if preench:
                    ax.fill(a, v, color=cores[i], alpha=0.15)
            ax.set_xticks(ang)
            ax.set_xticklabels(cats)
            from matplotlib.ticker import MaxNLocator
            from base import fmt_eixo
            ax.set_ylim(0, D["ext"][1] * 1.08)
            loc = MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10])
            ax.yaxis.set_major_locator(loc)
            ticks = loc.tick_values(0, D["ext"][1] * 1.08)
            ax.yaxis.set_major_formatter(fmt_eixo(ticks[1] - ticks[0]))
            ax.tick_params(axis="y", labelsize=plt.rcParams["font.size"] - 2)
            if len(S) > 1:
                ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
        return fig

    def tabela(self, D):
        return ["eixo"] + list(D["series"]), [[c] + [repr(float(x)) for x in D["M"][:, j]] for j, c in enumerate(D["cats"])]
