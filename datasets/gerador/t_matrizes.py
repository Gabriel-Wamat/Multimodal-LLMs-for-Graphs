# Tipos de matriz (séries × categorias): barras agrupadas (BAG), barras empilhadas (BEM) e mapa de calor (MCA).
# Nos três o gêmeo troca dois valores da matriz (a pergunta do par compara exatamente esses dois).
# Os parâmetros das outras perguntas são escolhidos com folga nos DOIS gêmeos, para que nenhuma fique ambígua no B.
import copy

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from base import (MESES, PISO, Q, ROTULOS, ROTULOS_NEG, anos, arredonda, eixo_valores, escolhe, exige, fmt_eixo, gap,
                  limiar, magnitude, margem, nomes, series, titulo, txt)
from t_categorias import tamanho

FOLGA = 2 * PISO          # diferença mínima (fração da referência) para uma comparação fora do par


def escolhe_ou_none(r, itens):
    return escolhe(r, itens) if itens else None


def gap2(M, MB, idx_a, idx_b, ref):
    """Menor diferença (fração da referência) entre duas células, nos dois gêmeos."""
    return min(abs(X[idx_a] - X[idx_b]) for X in (M, MB)) / ref


def topo(v):
    o = np.argsort(-np.asarray(v))
    return o[0], o[1]


def troca(D, chave="M"):
    D2 = copy.deepcopy(D)
    a, b = D["cel_a"], D["cel_b"]
    D2[chave][a], D2[chave][b] = D[chave][b], D[chave][a]
    return D2


# ================================================================ barras agrupadas
class BAG:
    sigla = "BAG"

    def dados(self, r, spec):
        poucos = spec.densidade == "poucos"
        n = tamanho(r, spec, (3, 5), (6, 9))
        k = int(r.integers(2, 4)) if poucos else int(r.integers(3, 5))
        cats, _, tema = nomes(r, n)
        S, Z = series(r, k)
        u = r.uniform(0.3, 1, n)[None, :] * r.uniform(0.5, 1, k)[:, None] + r.normal(0, 0.12, (k, n))
        if spec.estrutura == "padrão":
            u = np.clip(u, 0.08, None)
            u = u / u.max()                                   # referência: a maior barra
            faixa_ok = (0.06, 0.97)
        else:
            u = (u - u.min()) / (u.max() - u.min()) - float(r.uniform(0.3, 0.6))     # referência: a amplitude
            perto = np.abs(u) < 0.05
            u[perto] = np.where(u[perto] >= 0, 1, -1) * r.uniform(0.05, 0.1, perto.sum())
            faixa_ok = (u.min() + 0.02, u.max() - 0.02)
        c = int(r.integers(n))
        a, b = (int(x) for x in r.permutation(k)[:2])
        im = np.unravel_index(np.argmax(u), u.shape)
        exige(im not in ((a, c), (b, c)), "par na maior barra")
        exige(spec.estrutura == "padrão" or np.unravel_index(np.argmin(u), u.shape) != (b, c), "par na menor barra")
        novo = u[a, c] + (1 if r.random() < 0.5 else -1) * gap(r, spec.faixa)
        exige(faixa_ok[0] <= novo <= faixa_ok[1] and abs(novo) >= 0.05, "par fora do eixo")
        u[b, c] = novo
        K = float(r.uniform(1.2, 9.5)) * magnitude(r)
        M = arredonda(u * K, K)
        ref = float(M.max()) if spec.estrutura == "padrão" else float(M.max() - M.min())
        rot = escolhe(r, ROTULOS_NEG if spec.estrutura == "negativos" else ROTULOS)
        return {"cats": cats, "series": S, "M": M, "ref": ref, "Z": Z, "tema": tema, "rotulo": rot,
                "cel_a": (a, c), "cel_b": (b, c)}

    def gemeo(self, D, P):
        return troca(D)

    def parametros(self, r, D, spec):
        M, S, cats, ref = D["M"], D["series"], D["cats"], D["ref"]
        MB = self.gemeo(D, None)["M"]
        k, n = M.shape
        (a, c), (b, _) = D["cel_a"], D["cel_b"]
        cols = [j for j in range(n) if j != c] or list(range(n))
        P = {"par": (a, b) if r.random() < 0.5 else (b, a)}
        P["leitura"] = escolhe_ou_none(r, [(s, j) for s in range(k) for j in cols if abs(M[s, j]) >= 0.25 * ref])
        P["col_max"] = escolhe_ou_none(r, [j for j in cols if gap2(M, MB, (topo(M[:, j])[0], j), (topo(M[:, j])[1], j), ref) >= FOLGA])
        if r.random() < 0.5 and P["leitura"]:
            s0, j0 = P["leitura"]
            P["Z"] = escolhe_ou_none(r, [(s, j) for s in range(k) for j in cols if abs(M[s, j]) >= 0.25 * ref
                                          and (s, j) != (s0, j0)])
        else:
            P["Z"] = None
        P["Z_col"] = int(r.integers(n))
        P["ser_max"] = escolhe_ou_none(r, [s for s in range(k)
                                           if min(np.diff(np.sort(X[s]))[-1] for X in (M, MB)) >= FOLGA * ref])
        P["supera"] = escolhe_ou_none(r, [(s, t) for s in range(k) for t in range(k) if s != t
                                          and min(np.abs(X[s] - X[t]).min() for X in (M, MB)) >= 1.5 * PISO * ref])
        P["onde"] = escolhe_ou_none(r, [(s, j1, j2) for s in range(k) for j1 in range(n) for j2 in range(n)
                                        if j1 != j2 and gap2(M, MB, (s, j1), (s, j2), ref) >= FOLGA])
        P["dif"] = escolhe_ou_none(r, [(s, t, j) for s in range(k) for t in range(k) for j in cols
                                       if s != t and min(X[s, j] - X[t, j] for X in (M, MB)) >= 0.15 * ref])
        P["soma"] = int(escolhe(r, [j for j in range(n) if abs(M[:, j].sum()) >= 0.1 * k * ref] or list(range(n))))
        P["media"] = int(escolhe(r, [s for s in range(k) if abs(M[s].mean()) >= 0.1 * ref] or list(range(k))))
        return P

    def valores_eixo(self, D):
        return np.concatenate([[0.0], np.ravel(D["M"])])

    def perguntas(self, D, P, spec):
        M, S, cats, ref = D["M"], D["series"], D["cats"], D["ref"]
        k, n = M.shape
        out = []
        if P["leitura"]:
            s, j = P["leitura"]
            out.append(Q("BAG-N1-1", {"S": S[s], "C": cats[j]}, float(M[s, j]),
                         [M[t, j] for t in range(k) if t != s] + [M[s, x] for x in (j - 1, j + 1) if 0 <= x < n]))
        if P["col_max"] is not None:
            j = P["col_max"]
            i0, i1 = topo(M[:, j])
            out.append(Q("BAG-N1-2", {"C": cats[j]}, S[i0], margem=margem(M[i0, j], M[i1, j], ref)))
        out.append(Q("BAG-N1-3", {}, k))
        out.append(Q("BAG-N1-4", {}, n))
        if P["Z"]:
            s, j = P["Z"]
            out.append(Q("BAG-N1-5", {"Z": S[s], "C": cats[j]}, float(M[s, j]), [M[t, j] for t in range(k) if t != s]))
        else:
            out.append(Q("BAG-N1-5", {"Z": D["Z"], "C": cats[P["Z_col"]]}, "não há"))
        a, b = P["par"]
        c = D["cel_a"][1]
        out.append(Q("BAG-N2-1", {"C": cats[c], "S1": S[a], "S2": S[b]}, "Sim" if M[a, c] > M[b, c] else "Não",
                     margem=margem(M[a, c], M[b, c], ref)))
        if P["ser_max"] is not None:
            s = P["ser_max"]
            j0, j1 = topo(M[s])
            out.append(Q("BAG-N2-2", {"S": S[s]}, cats[j0], margem=margem(M[s, j0], M[s, j1], ref)))
        if P["supera"]:
            s, t = P["supera"]
            out.append(Q("BAG-N2-3", {"S3": S[s], "S4": S[t]}, int((M[s] > M[t]).sum()),
                         margem=float(np.abs(M[s] - M[t]).min() / ref)))
        if P["onde"]:
            s, j1, j2 = P["onde"]
            out.append(Q("BAG-N2-4", {"S": S[s], "C1": cats[j1], "C2": cats[j2]},
                         cats[j1] if M[s, j1] > M[s, j2] else cats[j2], margem=margem(M[s, j1], M[s, j2], ref)))
        if P["dif"]:
            s, t, j = P["dif"]
            out.append(Q("BAG-N3-1", {"S3": S[s], "S4": S[t], "C3": cats[j]}, float(M[s, j] - M[t, j]),
                         [M[s, j], M[s, j] + M[t, j]]))
        j = P["soma"]
        somas = M.sum(axis=0)
        if abs(somas[j]) >= 0.1 * ref:
            out.append(Q("BAG-N3-2", {"C": cats[j]}, float(somas[j]), [somas[x] for x in (j - 1, j + 1) if 0 <= x < n]))
        s = P["media"]
        medias = M.mean(axis=1)
        if abs(medias[s]) >= 0.1 * ref:
            out.append(Q("BAG-N3-3", {"S": S[s]}, float(medias[s]), [medias[t] for t in range(k) if t != s]))
        j0, j1 = topo(somas)
        out.append(Q("BAG-N3-4", {}, cats[j0], margem=margem(somas[j0], somas[j1], ref)))
        return out

    def desenhar(self, D, E, spec):
        M, S, cats = D["M"], D["series"], D["cats"]
        k, n = M.shape
        horiz = (n > 7 and E.r.random() < 0.5) or E.r.random() < 0.2
        cores = E.cores(k)
        larg = E.sorteia([0.75, 0.82]) / k
        borda = E.tinta if E.r.random() < 0.3 else "none"
        nb = E.sorteia([5, 6, 7, 8])
        x = np.arange(n)
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            for s in range(k):
                off = (s - (k - 1) / 2) * larg
                if horiz:
                    ax.barh(x + off, M[s], height=larg * 0.95, color=cores[s], edgecolor=borda, linewidth=0.5,
                            label=S[s], zorder=2)
                else:
                    ax.bar(x + off, M[s], width=larg * 0.95, color=cores[s], edgecolor=borda, linewidth=0.5,
                           label=S[s], zorder=2)
            if horiz:
                ax.set_yticks(x, cats)
                ax.invert_yaxis()
                eixo_valores(ax, "x", D["ext"], spec.estrutura, nb)
                ax.set_xlabel(D["rotulo"])
                ax.grid(axis="y", visible=False)
            else:
                ax.set_xticks(x, cats)
                eixo_valores(ax, "y", D["ext"], spec.estrutura, nb)
                ax.set_ylabel(D["rotulo"])
                ax.grid(axis="x", visible=False)
                if n > 5 or max(len(c) for c in cats) > 9:
                    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            ax.legend(loc="best", fontsize=plt.rcParams["font.size"] - 1)
            titulo(ax, E.r, D["rotulo"], D["tema"])
        return fig

    def tabela(self, D):
        return ["categoria"] + list(D["series"]), [[c] + [repr(float(v)) for v in D["M"][:, j]]
                                                   for j, c in enumerate(D["cats"])]


# ================================================================ barras empilhadas
class BEM:
    sigla = "BEM"

    def dados(self, r, spec):
        poucos = spec.densidade == "poucos"
        n = tamanho(r, spec, (3, 5), (8, 12))
        k = int(r.integers(2, 4)) if poucos else int(r.integers(3, 5))
        cats, _, tema = nomes(r, n)
        S, Z = series(r, k)
        L = np.maximum(r.uniform(0.2, 1, (k, n)) * r.uniform(0.45, 1, n)[None, :], 0.05)
        L = L / L.sum(axis=0).max()                            # referência: o maior total
        tot = L.sum(axis=0)
        o = np.argsort(-tot)
        teto = 1 - float(r.uniform(0.03, 0.08))                # o maior total sem empate
        for j in o[1:]:
            if tot[j] > teto:
                L[:, j] *= (teto - float(r.uniform(0, 0.02))) / tot[j]
        tot = L.sum(axis=0)
        c = int(escolhe(r, [int(j) for j in o[1:]]))
        a = int(r.integers(k - 1))
        a, b = (a, a + 1) if r.random() < 0.5 else (a + 1, a)   # dois segmentos vizinhos da mesma barra
        novo = L[a, c] + (1 if r.random() < 0.5 else -1) * gap(r, spec.faixa)
        exige(novo >= 0.04, "segmento fino demais")
        exige(tot[c] - L[b, c] + novo <= 1 - 2.5 * PISO, "a barra do par passaria a maior")
        L[b, c] = novo
        K = float(r.uniform(1.2, 9.5)) * magnitude(r)
        L = arredonda(L * K, K)
        return {"cats": cats, "series": S, "L": L, "ref": float(L.sum(axis=0).max()), "Z": Z, "tema": tema,
                "rotulo": escolhe(r, ROTULOS), "cel_a": (a, c), "cel_b": (b, c)}

    def gemeo(self, D, P):
        return troca(D, "L")

    def parametros(self, r, D, spec):
        L, ref = D["L"], D["ref"]
        LB = self.gemeo(D, None)["L"]
        k, n = L.shape
        (a, c), (b, _) = D["cel_a"], D["cel_b"]
        tot = L.sum(axis=0)
        cols = [j for j in range(n) if j != c] or list(range(n))
        P = {"par": (a, b) if r.random() < 0.5 else (b, a), "total": int(r.integers(n)),
             "Z": int(escolhe(r, cols)) if r.random() < 0.5 else None, "Z_col": int(r.integers(n))}
        P["seg_max"] = escolhe_ou_none(r, [j for j in range(n)
                                           if min(np.diff(np.sort(X[:, j]))[-1] for X in (L, LB)) >= FOLGA * ref])
        pares = [(i, j) for i in range(n) for j in range(n) if i != j and tot[i] - tot[j] >= FOLGA * ref]
        P["comp"] = escolhe_ou_none(r, [(i, j) if r.random() < 0.5 else (j, i) for i, j in pares])
        P["limiar"] = limiar(r, tot, ref)[0]
        P["seg"] = escolhe_ou_none(r, [(s, j) for s in range(1, k) for j in cols if L[s, j] >= 0.1 * ref])
        P["pct"] = (int(r.integers(k)), int(escolhe(r, cols)))
        P["dif"] = escolhe_ou_none(r, [(i, j) for i, j in pares if tot[i] - tot[j] >= 0.15 * ref])
        return P

    def valores_eixo(self, D):
        return np.concatenate([[0.0], D["L"].sum(axis=0)])

    def perguntas(self, D, P, spec):
        L, S, cats, ref = D["L"], D["series"], D["cats"], D["ref"]
        k, n = L.shape
        tot = L.sum(axis=0)
        cum = np.cumsum(L, axis=0)
        out = []
        j = P["total"]
        out.append(Q("BEM-N1-1", {"C": cats[j]}, float(tot[j]),
                     [tot[x] for x in (j - 1, j + 1) if 0 <= x < n] + [cum[-2, j]]))
        j0, j1 = topo(tot)
        out.append(Q("BEM-N1-2", {}, cats[j0], margem=margem(tot[j0], tot[j1], ref)))
        out.append(Q("BEM-N1-3", {}, k))
        out.append(Q("BEM-N1-4", {}, n))
        if P["Z"] is not None:
            j = P["Z"]
            out.append(Q("BEM-N1-5", {"Z": S[0], "C": cats[j]}, float(L[0, j]),
                         [cum[1, j]] + [L[0, x] for x in (j - 1, j + 1) if 0 <= x < n]))
        else:
            out.append(Q("BEM-N1-5", {"Z": D["Z"], "C": cats[P["Z_col"]]}, "não há"))
        a, b = P["par"]
        c = D["cel_a"][1]
        out.append(Q("BEM-N2-1", {"C": cats[c], "S1": S[a], "S2": S[b]}, "Sim" if L[a, c] > L[b, c] else "Não",
                     margem=margem(L[a, c], L[b, c], ref)))
        if P["seg_max"] is not None:
            j = P["seg_max"]
            s0, s1 = topo(L[:, j])
            out.append(Q("BEM-N2-2", {"C": cats[j]}, S[s0], margem=margem(L[s0, j], L[s1, j], ref)))
        if P["comp"]:
            i, j = P["comp"]
            out.append(Q("BEM-N2-3", {"C1": cats[i], "C2": cats[j]}, "Sim" if tot[i] > tot[j] else "Não",
                         margem=margem(tot[i], tot[j], ref)))
        v = P["limiar"]
        out.append(Q("BEM-N2-4", {"v": txt(v)}, int((tot > v).sum()), margem=min(margem(v, x, ref) for x in tot)))
        if P["seg"]:
            s, j = P["seg"]
            out.append(Q("BEM-N3-1", {"S": S[s], "C": cats[j]}, float(L[s, j]),
                         [cum[s, j], cum[s - 1, j]] + [L[s, x] for x in (j - 1, j + 1) if 0 <= x < n]))
        s, j = P["pct"]
        out.append(Q("BEM-N3-2", {"C": cats[j], "S": S[s]}, float(100 * L[s, j] / tot[j]),
                     [100 * L[t, j] / tot[j] for t in range(k) if t != s]))
        if P["dif"]:
            i, j = P["dif"]
            out.append(Q("BEM-N3-3", {"C3": cats[i], "C4": cats[j]}, float(tot[i] - tot[j])))
        out.append(Q("BEM-N3-4", {}, float(tot.mean())))
        return out

    def desenhar(self, D, E, spec):
        L, S, cats = D["L"], D["series"], D["cats"]
        k, n = L.shape
        horiz = (n > 8 and E.r.random() < 0.5) or E.r.random() < 0.2
        cores = E.cores(k)
        larg = E.sorteia([0.55, 0.65, 0.75])
        nb = E.sorteia([5, 6, 7, 8])
        x = np.arange(n)
        base = np.zeros(n)
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            for s in range(k):
                if horiz:
                    ax.barh(x, L[s], left=base, height=larg, color=cores[s], edgecolor="white", linewidth=0.7,
                            label=S[s], zorder=2)
                else:
                    ax.bar(x, L[s], bottom=base, width=larg, color=cores[s], edgecolor="white", linewidth=0.7,
                           label=S[s], zorder=2)
                base = base + L[s]
            if horiz:
                ax.set_yticks(x, cats)
                ax.invert_yaxis()
                eixo_valores(ax, "x", D["ext"], "padrão", nb)
                ax.set_xlabel(D["rotulo"])
                ax.grid(axis="y", visible=False)
                ax.legend(loc="best", fontsize=plt.rcParams["font.size"] - 1)
            else:
                ax.set_xticks(x, cats)
                eixo_valores(ax, "y", D["ext"], "padrão", nb)
                ax.set_ylabel(D["rotulo"])
                ax.grid(axis="x", visible=False)
                if n > 5 or max(len(c) for c in cats) > 9:
                    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
                ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), reverse=True,
                          fontsize=plt.rcParams["font.size"] - 1)
            titulo(ax, E.r, D["rotulo"], D["tema"])
        return fig

    def tabela(self, D):
        return ["categoria"] + list(D["series"]), [[c] + [repr(float(v)) for v in D["L"][:, j]]
                                                   for j, c in enumerate(D["cats"])]


# ================================================================ mapa de calor
SEQUENCIAIS = ["viridis", "Blues", "YlOrRd", "cividis", "Greens", "magma", "Purples"]
DIVERGENTES = ["RdBu_r", "coolwarm", "PuOr", "BrBG", "PiYG"]


class MCA:
    sigla = "MCA"

    def dados(self, r, spec):
        nl = tamanho(r, spec, (3, 5), (7, 10))
        nc = tamanho(r, spec, (3, 5), (7, 10))
        linhas, Z, tema = nomes(r, nl)
        if r.random() < 0.5:
            m0 = int(r.integers(0, 12 - nc + 1))
            cols = MESES[m0:m0 + nc]
        else:
            cols = [str(a) for a in anos(r, nc)]
        w1 = float(r.uniform(0.4, 0.8))
        u = w1 * r.uniform(0, 1, nl)[:, None] + (1 - w1) * r.uniform(0, 1, nc)[None, :] + r.normal(0, 0.12, (nl, nc))
        u = (u - u.min()) / (u.max() - u.min())
        # a maior célula sem rival em outra linha (pergunta "em qual linha está a maior célula")
        lm = int(np.unravel_index(np.argmax(u), u.shape)[0])
        teto = 1 - float(r.uniform(0.04, 0.08))
        outras = np.arange(nl) != lm
        u[outras] = np.minimum(u[outras], teto - r.uniform(0, 0.02, (outras.sum(), nc)) * (u[outras] > teto))
        # par: duas células em linhas e colunas diferentes, fora do mínimo e do máximo
        im, iM = np.unravel_index(np.argmin(u), u.shape), np.unravel_index(np.argmax(u), u.shape)
        livres = [(i, j) for i in range(nl) for j in range(nc) if (i, j) not in (im, iM)]
        c1 = livres[int(r.integers(len(livres)))]
        c2s = [x for x in livres if x[0] != c1[0] and x[1] != c1[1]]
        exige(c2s, "sem segunda célula")
        c2 = c2s[int(r.integers(len(c2s)))]
        novo = u[c1] + (1 if r.random() < 0.5 else -1) * gap(r, spec.faixa)
        exige(0.02 <= novo <= teto - 0.01, "par fora da escala")
        u[c2] = novo
        K = float(r.uniform(1.2, 9.5)) * magnitude(r)
        if spec.estrutura == "sequencial":
            M = (float(r.uniform(0, 0.6)) + u) * K
        else:
            M = (u - float(r.uniform(0.35, 0.65))) * K
        M = arredonda(M, K)
        return {"linhas": linhas, "cols": cols, "M": M, "ref": float(M.max() - M.min()), "Z": Z, "tema": tema,
                "rotulo": escolhe(r, ROTULOS_NEG if spec.estrutura == "divergente" else ROTULOS),
                "cel_a": tuple(int(x) for x in c1), "cel_b": tuple(int(x) for x in c2)}

    def gemeo(self, D, P):
        return troca(D)

    def parametros(self, r, D, spec):
        M, ref = D["M"], D["ref"]
        MB = self.gemeo(D, None)["M"]
        nl, nc = M.shape
        par_cels = (D["cel_a"], D["cel_b"])
        mx = np.abs(M).max()
        leg = [(i, j) for i in range(nl) for j in range(nc) if abs(M[i, j]) >= 0.3 * mx and (i, j) not in par_cels]
        exige(leg, "sem célula legível")
        lin_livres = [i for i in range(nl) if i not in (D["cel_a"][0], D["cel_b"][0])] or list(range(nl))
        P = {"par": par_cels if r.random() < 0.5 else par_cels[::-1], "leitura": escolhe(r, leg),
             "Z": escolhe(r, leg) if r.random() < 0.5 else None, "Z_col": int(r.integers(nc))}
        P["lin_max"] = escolhe_ou_none(r, [i for i in lin_livres
                                           if min(np.diff(np.sort(X[i]))[-1] for X in (M, MB)) >= FOLGA * ref])
        P["col_min"] = escolhe_ou_none(r, [j for j in range(nc)
                                           if min(np.diff(np.sort(X[:, j]))[0] for X in (M, MB)) >= FOLGA * ref])
        i = int(escolhe(r, lin_livres))
        P["lin_lim"] = i
        P["limiar"] = limiar(r, np.concatenate([M[i], MB[i]]), ref)[0]
        P["lin_med"] = int(escolhe(r, [i for i in range(nl) if abs(M[i].mean()) >= 0.1 * ref] or list(range(nl))))
        P["dif"] = escolhe_ou_none(r, [(j, a, b) for j in range(nc) for a in range(nl) for b in range(nl)
                                       if a != b and min(X[a, j] - X[b, j] for X in (M, MB)) >= 0.15 * ref])
        return P

    def valores_eixo(self, D):
        return D["M"]

    def perguntas(self, D, P, spec):
        M, Ls, Cs, ref = D["M"], D["linhas"], D["cols"], D["ref"]
        nl, nc = M.shape
        out = []
        i, j = P["leitura"]
        out.append(Q("MCA-N1-1", {"L": Ls[i], "C": Cs[j]}, float(M[i, j])))
        maxl = M.max(axis=1)
        i0, i1 = topo(maxl)
        out.append(Q("MCA-N1-2", {}, Ls[i0], margem=margem(maxl[i0], maxl[i1], ref)))
        out.append(Q("MCA-N1-3", {}, nl))
        out.append(Q("MCA-N1-4", {}, nc))
        if P["Z"]:
            i, j = P["Z"]
            out.append(Q("MCA-N1-5", {"Z": Ls[i], "C": Cs[j]}, float(M[i, j])))
        else:
            out.append(Q("MCA-N1-5", {"Z": D["Z"], "C": Cs[P["Z_col"]]}, "não há"))
        (a1, b1), (a2, b2) = P["par"]
        out.append(Q("MCA-N2-1", {"L1": Ls[a1], "C1": Cs[b1], "L2": Ls[a2], "C2": Cs[b2]},
                     "Sim" if M[a1, b1] > M[a2, b2] else "Não", margem=margem(M[a1, b1], M[a2, b2], ref)))
        if P["lin_max"] is not None:
            i = P["lin_max"]
            j0, j1 = topo(M[i])
            out.append(Q("MCA-N2-2", {"L": Ls[i]}, Cs[j0], margem=margem(M[i, j0], M[i, j1], ref)))
        if P["col_min"] is not None:
            j = P["col_min"]
            i0, i1 = topo(-M[:, j])
            out.append(Q("MCA-N2-3", {"C": Cs[j]}, Ls[i0], margem=margem(M[i0, j], M[i1, j], ref)))
        i, v = P["lin_lim"], P["limiar"]
        out.append(Q("MCA-N2-4", {"L": Ls[i], "v": txt(v)}, int((M[i] > v).sum()),
                     margem=min(margem(v, x, ref) for x in M[i])))
        i = P["lin_med"]
        if abs(M[i].mean()) >= 0.1 * ref:
            out.append(Q("MCA-N3-1", {"L": Ls[i]}, float(M[i].mean())))
        if P["dif"]:
            j, a, b = P["dif"]
            out.append(Q("MCA-N3-2", {"C": Cs[j], "L3": Ls[a], "L4": Ls[b]}, float(M[a, j] - M[b, j])))
        med = M.mean(axis=1)
        i0, i1 = topo(med)
        if margem(med[i0], med[i1], ref) >= 1.5 * PISO:
            out.append(Q("MCA-N3-3", {}, Ls[i0], margem=margem(med[i0], med[i1], ref)))
        return out

    def desenhar(self, D, E, spec):
        M, Ls, Cs = D["M"], D["linhas"], D["cols"]
        nl, nc = M.shape
        lo, hi = D["ext"]
        if spec.estrutura == "divergente":
            cmap = E.sorteia(DIVERGENTES)
            vm = max(abs(lo), abs(hi))
            lo, hi = -vm, vm
        else:
            cmap = E.sorteia(SEQUENCIAIS)
        borda = E.sorteia(["white", "none"])
        nb = E.sorteia([5, 6, 7])
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            im = ax.pcolormesh(M, cmap=cmap, vmin=lo, vmax=hi, edgecolors=borda, linewidth=0.8)
            ax.set_xticks(np.arange(nc) + 0.5, Cs)
            ax.set_yticks(np.arange(nl) + 0.5, Ls)
            ax.invert_yaxis()
            ax.grid(False)
            for lado in ax.spines.values():
                lado.set_visible(False)
            ax.tick_params(length=0)
            if nc > 6 or max(len(c) for c in Cs) > 4:
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            cb = fig.colorbar(im, ax=ax)
            loc = MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10])
            ticks = loc.tick_values(lo, hi)
            cb.ax.yaxis.set_major_locator(loc)
            cb.ax.yaxis.set_major_formatter(fmt_eixo(ticks[1] - ticks[0]))
            cb.set_label(D["rotulo"])
            titulo(ax, E.r, D["rotulo"], D["tema"])
        return fig

    def tabela(self, D):
        return ["linha"] + list(D["cols"]), [[l] + [repr(float(v)) for v in D["M"][i]] for i, l in enumerate(D["linhas"])]
