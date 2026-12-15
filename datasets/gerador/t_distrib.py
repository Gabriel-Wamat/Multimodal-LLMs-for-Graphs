# Tipos de distribuição: histograma (HIS) e boxplot (BOX).
import copy
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

from base import (FAIXAS, PISO, Q, arredonda, eixo_valores, escolhe, exige, gap, limiar, magnitude, margem, nomes,
                  ordenados, titulo, txt)
from t_categorias import afastados, tamanho

VARIAVEIS = ["Idade", "Renda", "Tempo", "Altura", "Peso", "Nota", "Distância", "Preço", "Temperatura", "Consumo"]


# ================================================================ histograma
def picos(c, alto=0.2, baixo=0.05):
    """Número de picos com proeminência de pelo menos `alto` do maior; None se há um pico duvidoso (entre baixo e alto).
    Fora do histograma a frequência é zero (um pico na primeira ou na última faixa conta)."""
    c = np.asarray(c, float)
    n, cmax = len(c), c.max()

    def base(i, passo):
        m, j = c[i], i + passo
        while 0 <= j < n:
            if c[j] > c[i]:
                return m
            m, j = min(m, c[j]), j + passo
        return 0.0

    conta = 0
    for i in range(n):
        if (i > 0 and c[i] <= c[i - 1]) or (i < n - 1 and c[i] < c[i + 1]):
            continue
        prom = c[i] - max(base(i, -1), base(i, 1))
        if prom >= alto * cmax:
            conta += 1
        elif prom >= baixo * cmax:
            return None
    return conta


def assimetria(c, centros):
    w = np.asarray(c, float) / np.sum(c)
    mu = (w * centros).sum()
    sd = math.sqrt((w * (centros - mu) ** 2).sum())
    return float((w * (centros - mu) ** 3).sum() / sd ** 3)


def forma_txt(c, centros):
    if picos(c) != 1:
        return None
    g = assimetria(c, centros)
    if abs(g) < 0.2:
        return "simétrica"
    if g > 0.5:
        return "assimétrica à direita"
    if g < -0.5:
        return "assimétrica à esquerda"
    return None


def largura(r):
    return float(f"{escolhe(r, [1, 2, 2.5, 5]) * 10.0 ** int(r.integers(-1, 4)):.10g}")


class HIS:
    sigla = "HIS"

    def dados(self, r, spec):
        n = tamanho(r, spec, (5, 8), (12, 20))
        forma = escolhe(r, ["simétrica", "direita", "esquerda", "bimodal"])
        t = (np.arange(n) + 0.5) / n
        if forma == "bimodal":
            a, b = float(r.uniform(0.18, 0.32)), float(r.uniform(0.68, 0.82))
            s = float(r.uniform(0.07, 0.11))
            h = np.exp(-(t - a) ** 2 / (2 * s * s)) + float(r.uniform(0.6, 1)) * np.exp(-(t - b) ** 2 / (2 * s * s))
        else:
            if forma == "simétrica":
                al = be = float(r.uniform(2.5, 6))
            else:
                al, be = float(r.uniform(1.4, 2.0)), float(r.uniform(5, 8))
                if forma == "esquerda":
                    al, be = be, al
            h = t ** (al - 1) * (1 - t) ** (be - 1)
        cmax = int(r.integers(120, 2500))
        c = h / h.max() * cmax + r.normal(0, 0.02 * cmax, n)
        c = np.maximum(np.round(c), max(1, round(0.02 * cmax))).astype(int)
        # maior barra única (a pergunta "qual faixa tem a maior frequência" não pode empatar)
        o = np.argsort(-c)
        c[o[1:]] = np.minimum(c[o[1:]], int(c[o[0]] * (1 - 2.5 * PISO)))
        cmax = int(c.max())
        # par: duas faixas afastadas (fora a maior) com diferença na faixa de dificuldade, que o gêmeo troca
        lo, hi = FAIXAS[spec.faixa]
        dif = int(min(max(round(gap(r, spec.faixa) * cmax), math.ceil(lo * cmax)), math.floor(hi * cmax)))
        exige(dif >= 1, "contagens pequenas demais")
        cand_i = [i for i in range(n) if i != o[0] and c[i] >= 0.25 * cmax]
        exige(cand_i, "sem faixa para o par")
        i = escolhe(r, cand_i)
        sinal = 1 if r.random() < 0.5 else -1
        alvo = c[i] + sinal * dif
        exige(1 <= alvo <= cmax * (1 - 2.5 * PISO), "par fora do eixo")
        cand_j = [j for j in range(n) if abs(j - i) >= 2 and j != o[0]]
        exige(cand_j, "sem segunda faixa")
        j = min(cand_j, key=lambda jj: abs(c[jj] - alvo) + float(r.uniform(0, 0.05)) * cmax)
        c[j] = alvo
        w = largura(r)
        if spec.estrutura == "padrão":
            s0 = 0.0
        elif spec.estrutura == "sem zero":
            s0 = w * int(r.integers(5, 40))
        else:
            s0 = -w * int(r.integers(max(1, round(0.3 * n)), round(0.7 * n) + 1))
        bordas = np.array([float(f"{s0 + k * w:.10g}") for k in range(n + 1)])
        return {"c": c, "bordas": bordas, "w": w, "i": i, "j": j, "rotulo": escolhe(r, VARIAVEIS)}

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        D2["c"][D["i"]], D2["c"][D["j"]] = D["c"][D["j"]], D["c"][D["i"]]
        return D2

    @staticmethod
    def faixa(D, k):
        return f"{txt(D['bordas'][k])} a {txt(D['bordas'][k + 1])}"

    def parametros(self, r, D, spec):
        c, n = D["c"], len(D["c"])
        par = (D["i"], D["j"]) if r.random() < 0.5 else (D["j"], D["i"])
        fixas = [k for k in range(n) if k not in (D["i"], D["j"])]
        cmax = c.max()
        difs = [(a, b) for a in fixas for b in fixas if c[a] - c[b] >= 0.15 * cmax]
        cum = np.cumsum(c) / c.sum()
        cortes = [k for k in range(1, n) if 0.1 <= cum[k - 1] <= 0.9]
        exige(cortes, "sem corte para o percentual")
        cb = self.gemeo(D, None)["c"]
        return {"par": par, "leitura": escolhe(r, [k for k in fixas if c[k] >= 0.15 * cmax] or fixas),
                "limiar": limiar(r, np.concatenate([c, cb]), cmax, minimo=4 * PISO)[0],
                "dif": escolhe(r, difs) if difs else None, "corte": escolhe(r, cortes)}

    def valores_eixo(self, D):
        return np.concatenate([[0.0], D["c"]])

    def perguntas(self, D, P, spec):
        c, b = D["c"].astype(float), D["bordas"]
        n, cmax, tot = len(c), c.max(), c.sum()
        centros = (b[:-1] + b[1:]) / 2
        out = []
        k = P["leitura"]
        out.append(Q("HIS-N1-1", {"f": self.faixa(D, k)}, c[k], [c[x] for x in (k - 1, k + 1) if 0 <= x < n]))
        o = np.argsort(-c)
        out.append(Q("HIS-N1-2", {}, self.faixa(D, o[0]), margem=margem(c[o[0]], c[o[1]], cmax)))
        out.append(Q("HIS-N1-3", {}, n))
        tw = txt(D["w"])
        out.append(Q("HIS-N1-4", {}, float(D["w"]), casas=len(tw.split(",")[1]) if "," in tw else 0))
        f = forma_txt(c, centros)
        if f:
            out.append(Q("HIS-N2-1", {}, f))
        p = picos(c)
        if p in (1, 2):
            out.append(Q("HIS-N2-2", {}, p))
        i, j = P["par"]
        out.append(Q("HIS-N2-3", {"f1": self.faixa(D, i), "f2": self.faixa(D, j)}, "Sim" if c[i] > c[j] else "Não",
                     margem=margem(c[i], c[j], cmax)))
        v = P["limiar"]
        out.append(Q("HIS-N2-4", {"v": txt(v)}, int((c > v).sum()), margem=min(margem(v, x, cmax) for x in c)))
        out.append(Q("HIS-N3-1", {}, float(tot)))
        k = P["corte"]
        pct = lambda kk: 100 * c[:kk].sum() / tot
        out.append(Q("HIS-N3-2", {"v": txt(b[k])}, pct(k), [pct(x) for x in (k - 1, k + 1) if 1 <= x <= n - 1]))
        cum = np.cumsum(c) / tot
        km = int(np.searchsorted(cum, 0.5))
        if all(abs(cum[x] - 0.5) >= 0.03 for x in (km - 1, km) if 0 <= x < n):
            out.append(Q("HIS-N3-3", {}, self.faixa(D, km)))
        if P["dif"]:
            a, bb = P["dif"]
            out.append(Q("HIS-N3-4", {"f3": self.faixa(D, a), "f4": self.faixa(D, bb)}, float(c[a] - c[bb])))
        return out

    def desenhar(self, D, E, spec):
        c, b, w = D["c"], D["bordas"], D["w"]
        n = len(c)
        cor = E.cor()
        borda = E.sorteia(["white", E.tinta])
        nb = E.sorteia([5, 6, 7])
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            ax.bar(b[:-1], c, width=w, align="edge", color=cor, edgecolor=borda, linewidth=0.9, zorder=2)
            eixo_valores(ax, "y", D["ext"], "padrão", nb)
            passo = 1 if n <= 10 else 2
            ax.xaxis.set_major_locator(FixedLocator(list(b[::passo])))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: txt(x)))
            ax.set_xlim(b[0] - 0.3 * w, b[-1] + 0.3 * w)
            if n > 8 or max(len(txt(x)) for x in b) > 4:
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            ax.grid(axis="x", visible=False)
            ax.set_xlabel(D["rotulo"])
            ax.set_ylabel(E.sorteia(["Frequência", "Número de observações", "Contagem"]))
            if E.r.random() < 0.5:
                ax.set_title(f"Distribuição de {D['rotulo'].lower()}", fontsize=plt.rcParams["font.size"] + 1)
        return fig

    def tabela(self, D):
        b = D["bordas"]
        return ["inicio", "fim", "frequencia"], [(repr(float(b[k])), repr(float(b[k + 1])), int(x)) for k, x in enumerate(D["c"])]


# ================================================================ boxplot
def estat(x):
    """Estatísticas do boxplot como o matplotlib desenha (quartis lineares, bigodes até 1,5 × IIQ)."""
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lim_hi, lim_lo = q3 + 1.5 * iqr, q1 - 1.5 * iqr
    dentro = x[(x >= lim_lo) & (x <= lim_hi)]
    return {"q1": q1, "med": med, "q3": q3, "iqr": iqr, "hi": dentro.max(), "lo": dentro.min(), "lim_hi": lim_hi,
            "lim_lo": lim_lo, "out": np.sort(x[(x < lim_lo) | (x > lim_hi)]), "out_hi": np.sort(x[x > lim_hi])}


def amostra(r):
    """Amostra padronizada (mediana 0, IIQ 1) com 0 a 3 outliers bem separados dos bigodes e entre si."""
    for _ in range(50):
        m = int(r.integers(15, 61))
        tipo = r.integers(3)
        x = r.normal(size=m) if tipo == 0 else r.lognormal(0, 0.5, m) if tipo == 1 else r.uniform(-1, 1, m)
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        fora = (x > q3 + 1.3 * iqr) | (x < q1 - 1.3 * iqr)
        x[fora] = np.where(x[fora] > q3, q3 + r.uniform(0.2, 1.2, fora.sum()) * iqr,
                           q1 - r.uniform(0.2, 1.2, fora.sum()) * iqr)
        n_out = int(r.choice([0, 0, 1, 1, 2, 3]))
        outs = []
        for _k in range(n_out):
            cima = r.random() < 0.7
            v = (q3 + iqr * float(r.uniform(2.0, 3.5))) if cima else (q1 - iqr * float(r.uniform(2.0, 3.5)))
            outs.append(v)
        x = np.concatenate([x, outs])
        s = estat(x)
        exige_ok = len(s["out"]) == n_out
        o = s["out"]
        if exige_ok and n_out:
            hi_o, lo_o = o[o > s["q3"]], o[o < s["q1"]]
            exige_ok = (len(hi_o) == 0 or hi_o.min() - s["hi"] >= 0.4 * s["iqr"]) and \
                       (len(lo_o) == 0 or s["lo"] - lo_o.max() >= 0.4 * s["iqr"]) and \
                       (len(o) < 2 or np.diff(o).min() >= 0.3 * s["iqr"])
        if exige_ok:
            return (x - s["med"]) / s["iqr"]
    exige(False, "amostra sem outliers claros")


class BOX:
    sigla = "BOX"

    def dados(self, r, spec):
        k = tamanho(r, spec, (2, 4), (6, 9))
        cats, Z, tema = nomes(r, k)
        t = int(r.integers(0, k - 1))
        # medianas em ordem, com as diferenças decisivas (postos 0 e t) na faixa, como frações da amplitude de TODOS os
        # dados (caixas, bigodes e outliers incluídos): ponto fixo med = 1 − (1 − s)·R
        s = ordenados(r, k, spec.faixa, [0, t], amplitude=float(r.uniform(0.5, 0.7)))
        pos = afastados(r, k, [(t, t + 1)])
        iqr = r.uniform(0.06, 0.16, k)
        o = np.argsort(-iqr)
        iqr[o[0]] = iqr[o[1]] + float(r.uniform(0.03, 0.08))          # a maior caixa sem empate
        zs = [amostra(r) for _ in range(k)]
        med = np.empty(k)
        R = 1.0
        for _ in range(14):
            med[pos] = 1 - (1 - s) * R
            todos = np.concatenate([med[g] + iqr[g] * zs[g] for g in range(k)])
            R = todos.max() - todos.min()
        dados = [med[g] + iqr[g] * zs[g] for g in range(k)]
        lo_ = min(d.min() for d in dados)
        a, b = int(pos[t]), int(pos[t + 1])
        mag = magnitude(r)
        K = float(r.uniform(1.2, 9.5)) * mag
        if spec.estrutura == "padrão":
            f = lambda v: (0.08 + 0.92 * (v - lo_) / R) * K
        elif spec.estrutura == "sem zero":
            base = float(r.uniform(1.5, 6))
            f = lambda v: (base + (v - lo_) / R) * K
        else:
            c0 = float(r.uniform(0.3, 0.7))
            f = lambda v: ((v - lo_) / R - c0) * K
        dados = [arredonda(f(d), K) for d in dados]
        todos = np.concatenate(dados)
        ss = [estat(d) for d in dados]
        ref = float(todos.max() - todos.min())
        iqrs = sorted((s["iqr"] for s in ss), reverse=True)
        exige(iqrs[0] - iqrs[1] >= 2.5 * PISO * ref, "caixas de mesmo tamanho")
        return {"cats": cats, "dados": dados, "ref": ref, "Z": Z, "tema": tema, "A": cats[a], "B": cats[b],
                "rotulo": escolhe(r, VARIAVEIS)}

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        ia, ib = D["cats"].index(D["A"]), D["cats"].index(D["B"])
        ma, mb = estat(D["dados"][ia])["med"], estat(D["dados"][ib])["med"]
        D2["dados"][ia] = D["dados"][ia] - 2 * (ma - mb)              # o grupo A passa para o outro lado da mediana de B
        return D2

    def parametros(self, r, D, spec):
        cats, ref = D["cats"], D["ref"]
        k = len(cats)
        DB = self.gemeo(D, None)
        par = (D["A"], D["B"]) if r.random() < 0.5 else (D["B"], D["A"])
        livres = [c for c in cats if c not in par] or list(cats)
        ss = [[estat(d) for d in Dx["dados"]] for Dx in (D, DB)]
        leg = [c for c in livres if abs(ss[0][cats.index(c)]["med"]) >= 0.15 * ref] or livres
        com_out = [c for c in leg if len(ss[0][cats.index(c)]["out"])]
        leitura = escolhe(r, com_out) if com_out and r.random() < 0.6 else escolhe(r, leg)
        P = {"par": par, "leitura": leitura,
             "Z": escolhe(r, [c for c in leg if c != leitura] or leg) if r.random() < 0.5 else D["Z"]}
        # sobreposição de caixas: decidida com folga nos dois gêmeos
        sobre = []
        for c in range(k):
            for d in range(c + 1, k):
                f = [min(s[c]["q3"], s[d]["q3"]) - max(s[c]["q1"], s[d]["q1"]) for s in ss]
                if min(abs(x) for x in f) >= 0.03 * ref and (f[0] > 0) == (f[1] > 0):
                    sobre.append((cats[c], cats[d], f[0] > 0))
        quer = r.random() < 0.5
        P["sobre"] = escolhe(r, [s for s in sobre if s[2] == quer] or sobre)[:2] if sobre else None
        difs = [(cats[c], cats[d]) for c in range(k) for d in range(k) if c != d
                and min(s[c]["med"] - s[d]["med"] for s in ss) >= 0.15 * ref]
        P["dif"] = escolhe(r, difs) if difs else None
        return P

    def valores_eixo(self, D):
        return np.concatenate(D["dados"])

    def perguntas(self, D, P, spec):
        cats, ref = D["cats"], D["ref"]
        k = len(cats)
        ss = {c: estat(d) for c, d in zip(cats, D["dados"])}
        out = []
        L = P["leitura"]
        s = ss[L]
        i = cats.index(L)
        viz = [ss[cats[x]]["med"] for x in (i - 1, i + 1) if 0 <= x < k]
        if abs(s["med"]) >= 0.1 * ref:
            out.append(Q("BOX-N1-1", {"A": L}, float(s["med"]), [s["q1"], s["q3"]] + viz))
        if abs(s["hi"]) >= 0.1 * ref:
            out.append(Q("BOX-N1-2", {"A": L}, float(s["hi"]), [s["q3"]] + list(s["out_hi"][:1])))
        out.append(Q("BOX-N1-3", {"A": L}, int(len(s["out"]))))
        out.append(Q("BOX-N1-4", {}, k))
        z = P["Z"]
        if z in ss:
            out.append(Q("BOX-N1-5", {"Z": z}, float(ss[z]["med"]), [ss[z]["q1"], ss[z]["q3"]]))
        else:
            out.append(Q("BOX-N1-5", {"Z": z}, "não há"))
        meds = {c: ss[c]["med"] for c in cats}
        o = sorted(cats, key=lambda c: -meds[c])
        out.append(Q("BOX-N2-1", {}, o[0], margem=margem(meds[o[0]], meds[o[1]], ref)))
        iq = {c: ss[c]["iqr"] for c in cats}
        o2 = sorted(cats, key=lambda c: -iq[c])
        out.append(Q("BOX-N2-2", {}, o2[0], margem=margem(iq[o2[0]], iq[o2[1]], ref)))
        if P["sobre"]:
            c, d = P["sobre"]
            f = min(ss[c]["q3"], ss[d]["q3"]) - max(ss[c]["q1"], ss[d]["q1"])
            out.append(Q("BOX-N2-3", {"C": c, "D": d}, "Sim" if f > 0 else "Não", margem=abs(f) / ref))
        A, B = P["par"]
        out.append(Q("BOX-N2-4", {"A": A, "B": B}, "Sim" if meds[A] > meds[B] else "Não",
                     margem=margem(meds[A], meds[B], ref)))
        out.append(Q("BOX-N3-1", {"A": L}, float(s["iqr"]), [s["q3"] - s["med"], s["med"] - s["q1"], s["hi"] - s["lo"]]))
        if P["dif"]:
            c, d = P["dif"]
            out.append(Q("BOX-N3-2", {"C": c, "D": d}, float(meds[c] - meds[d])))
        if abs(s["lim_hi"]) >= 0.1 * ref:
            out.append(Q("BOX-N3-3", {"A": L}, float(s["lim_hi"]), [s["hi"], s["q3"], s["q3"] + s["iqr"]]))
        return out

    def desenhar(self, D, E, spec):
        cats, dados = D["cats"], D["dados"]
        k = len(cats)
        horiz = E.r.random() < 0.3
        cores = E.cores(k) if E.r.random() < 0.5 else [E.cor()] * k
        larg = E.sorteia([0.45, 0.55, 0.65])
        nb = E.sorteia([5, 6, 7])
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            bp = ax.boxplot(dados, tick_labels=cats, orientation="horizontal" if horiz else "vertical", widths=larg,
                            patch_artist=True, whis=1.5,
                            medianprops={"color": E.tinta, "linewidth": 2},
                            flierprops={"marker": "o", "markersize": 4.5, "markerfacecolor": "white",
                                        "markeredgecolor": E.tinta})
            for caixa, cor in zip(bp["boxes"], cores):
                caixa.set_facecolor(cor)
                caixa.set_edgecolor(E.tinta)
            eixo_valores(ax, "x" if horiz else "y", D["ext"], spec.estrutura, nb, zero=False)
            (ax.set_xlabel if horiz else ax.set_ylabel)(D["rotulo"])
            ax.grid(axis="y" if horiz else "x", visible=False)
            if not horiz and (k > 5 or max(len(c) for c in cats) > 9):
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            titulo(ax, E.r, D["rotulo"], D["tema"])
        return fig

    def tabela(self, D):
        return ["grupo", "valor"], [(c, repr(float(v))) for c, d in zip(D["cats"], D["dados"]) for v in d]
