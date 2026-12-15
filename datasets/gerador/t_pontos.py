# Tipos de pontos: dispersão (DIS) e dispersão com grupos (DGR). Coordenadas de trabalho de 0 a 1 nos dois eixos;
# no fim viram valores na estrutura do eixo (padrão, sem zero, negativos). Nenhum ponto se sobrepõe a outro.
import copy
import math

import matplotlib.pyplot as plt
import numpy as np

from base import (PISO, Q, arredonda, br, eixo_valores, escolhe, exige, gap, limiar, margem, redondo, series, txt)
from t_categorias import tamanho

OPCOES_R = (-0.9, -0.5, 0.0, 0.5, 0.9)
MARCAS = ["o", "s", "^", "D", "v"]


# ---------------------------------------------------------------- auxiliares
def nuvem(r, m, rho):
    """m pontos (x, y) padronizados com correlação exatamente rho."""
    x = r.normal(size=m) if r.random() < 0.7 else r.uniform(-1.7, 1.7, m)
    e = r.normal(size=m)
    x = x - x.mean()
    e = e - e.mean()
    e = e - (e @ x) / (x @ x) * x
    x = x / np.linalg.norm(x) * math.sqrt(m)
    e = e / np.linalg.norm(e) * math.sqrt(m)
    return x, rho * x + math.sqrt(1 - rho ** 2) * e


def distancias(P):
    d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return d


def afasta(P, dmin, voltas=80):
    """Empurra os pontos que ficam a menos de dmin um do outro, até nenhum se sobrepor."""
    P = P.copy()
    for _ in range(voltas):
        ii, jj = np.where(np.triu(distancias(P) < dmin, 1))
        if len(ii) == 0:
            break
        for i, j in zip(ii, jj):
            v = P[i] - P[j]
            dist = float(np.hypot(*v))
            v = v / dist if dist > 1e-9 else np.array([1.0, 0.0])
            P[i] += v * (dmin - dist) * 0.55
            P[j] -= v * (dmin - dist) * 0.55
    return P


def normaliza(v):
    return (v - v.min()) / (v.max() - v.min())


def escala(r, w, estrutura, mag):
    """Leva valores de 0 a 1 para a estrutura do eixo. Devolve (valores, amplitude)."""
    K = float(r.uniform(1.2, 9.5)) * mag
    if estrutura == "padrão":
        v = (0.08 + 0.92 * w) * K
    elif estrutura == "sem zero":
        v = K * float(r.uniform(1.5, 6)) + w * K
    else:
        v = (w - float(r.uniform(0.3, 0.7))) * K
    v = arredonda(v, K)
    return v, float(v.max() - v.min())


def magnitudes(r):
    """Ordens de grandeza de X e de Y, perto o bastante para a inclinação ter algarismos legíveis."""
    ex = int(r.integers(0, 4))
    ey = int(np.clip(ex + int(r.integers(-1, 3)), -1, 6))
    return 10.0 ** ex, 10.0 ** ey


def tendencia(rv):
    if rv >= 0.4:
        return "sobe"
    if rv <= -0.4:
        return "cai"
    if abs(rv) <= 0.15:
        return "não muda"
    return None


def opcao_r(rv):
    o = min(OPCOES_R, key=lambda x: abs(x - rv))
    if abs(o - rv) >= 0.1:
        return None
    return "0" if o == 0 else br(o, 1)


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def casas_livres(v):
    """Casas para cerca de 3 algarismos significativos, sem o teto de 3 casas (inclinações pequenas)."""
    return int(min(6, max(0, 2 - math.floor(math.log10(abs(v))))))


def desenha_pontos(ax, E, X, Y, grupos, nomes_g, D, spec, tam):
    k = len(nomes_g)
    fonte = E.fortes if len(E.fortes) >= k else E.paleta
    cores = E.cores(k, fonte)
    varia = k > 1 and E.r.random() < 0.5
    borda = E.r.random() < 0.4
    for j in range(k):
        s = grupos == j
        ax.scatter(X[s], Y[s], s=tam, color=cores[j], marker=MARCAS[j] if varia else "o", label=nomes_g[j] if k > 1 else None,
                   edgecolors=E.tinta if borda else "none", linewidths=0.5, zorder=3, alpha=0.95)
    nb = E.sorteia([5, 6, 7])
    eixo_valores(ax, "x", (float(X.min()), float(X.max())), D["est_x"], nb, zero=False)
    eixo_valores(ax, "y", D["ext"], spec.estrutura, nb, zero=False)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")


# ================================================================ dispersão
class DIS:
    sigla = "DIS"

    def dados(self, r, spec):
        n = tamanho(r, spec, (8, 15), (40, 80))
        dmin = 0.05 if n <= 15 else 0.022
        # o par compara as duas pontas em X; numa tendência de ±0,9 com poucos pontos isso desmancharia a correlação
        alvo = escolhe(r, OPCOES_R if n >= 40 else (-0.5, 0.0, 0.5))
        x, y = nuvem(r, n, alvo)
        P = afasta(np.c_[normaliza(x), normaliza(y)], dmin)
        # pontas em X sem empate visual
        iL, iR = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
        outros = [i for i in range(n) if i not in (iL, iR)]
        P[iL, 0] = P[outros, 0].min() - float(r.uniform(1.5, 3)) * dmin
        P[iR, 0] = P[outros, 0].max() + float(r.uniform(1.5, 3)) * dmin
        P[:, 0] = normaliza(P[:, 0])
        # par: o ponto mais à direita fica a m (fração da amplitude de Y) acima ou abaixo do mais à esquerda
        o = [i for i in range(n) if i != iR]
        lo, hi = P[o, 1].min(), P[o, 1].max()
        P[:, 1] = (P[:, 1] - lo) / (hi - lo)
        m = gap(r, spec.faixa)
        d = m if r.random() < 0.5 else -m
        wR, wR2 = P[iL, 1] + d, P[iL, 1] - d
        exige(0.02 <= min(wR, wR2) and max(wR, wR2) <= 0.98, "sem espaço para o par")
        for w in (wR2, wR):
            P[iR, 1] = w
            exige(distancias(P).min() >= 0.85 * dmin, "pontos sobrepostos")
        mx, my = magnitudes(r)
        est_x = "padrão" if spec.estrutura == "negativos" else spec.estrutura
        X, rx = escala(r, P[:, 0], est_x, mx)
        Y, ry = escala(r, P[:, 1], spec.estrutura, my)
        return {"X": X, "Y": Y, "refx": rx, "refy": ry, "iL": iL, "iR": iR, "est_x": est_x, "dmin": dmin}

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        D2["Y"][D["iR"]] = 2 * D["Y"][D["iL"]] - D["Y"][D["iR"]]          # espelho em torno da altura do ponto da esquerda
        return D2

    def parametros(self, r, D, spec):
        X, Y = D["X"], D["Y"]
        Yb = self.gemeo(D, None)["Y"]
        return {"limiar_y": limiar(r, np.concatenate([Y, [Yb[D["iR"]]]]), D["refy"], minimo=4 * PISO)[0],
                "limiar_x": limiar(r, X, D["refx"], minimo=4 * PISO)[0],
                "x0": redondo(X.min() + 0.2 * D["refx"], X.max() - 0.2 * D["refx"])}

    def valores_eixo(self, D):
        return D["Y"]

    def perguntas(self, D, P, spec):
        X, Y, rx, ry = D["X"], D["Y"], D["refx"], D["refy"]
        out = [Q("DIS-N1-1", {}, len(X))]
        oy, ox = np.argsort(-Y), np.argsort(X)
        out.append(Q("DIS-N1-2", {}, float(Y[oy[0]]), [Y[oy[1]]]))
        out.append(Q("DIS-N1-3", {}, float(X[ox[0]]), [X[ox[1]]]))
        iL, iR = ox[0], ox[-1]
        if abs(Y[iR]) >= 0.1 * ry:
            out.append(Q("DIS-N1-4", {}, float(Y[iR]), [Y[ox[-2]], Y[iL]]))
        rv = corr(X, Y)
        t = tendencia(rv)
        if t:
            out.append(Q("DIS-N2-1", {}, t))
        out.append(Q("DIS-N2-2", {}, "Sim" if Y[iR] > Y[iL] else "Não", margem=margem(Y[iR], Y[iL], ry)))
        v = P["limiar_y"]
        out.append(Q("DIS-N2-3", {"v": txt(v)}, int((Y > v).sum()), margem=min(margem(v, y, ry) for y in Y)))
        v = P["limiar_x"]
        out.append(Q("DIS-N2-4", {"v": txt(v)}, int((X < v).sum()), margem=min(margem(v, x, rx) for x in X)))
        o = opcao_r(rv)
        if o:
            out.append(Q("DIS-N3-1", {}, o))
        if abs(Y.mean()) >= 0.1 * ry:
            out.append(Q("DIS-N3-2", {}, float(Y.mean())))
        if abs(rv) >= 0.4:
            b = float(((X - X.mean()) * (Y - Y.mean())).mean() / X.var())
            a = float(Y.mean() - b * X.mean())
            out.append(Q("DIS-N3-3", {}, b, casas=casas_livres(b)))
            yh = a + b * P["x0"]
            if abs(yh) >= 0.1 * ry:
                out.append(Q("DIS-N3-4", {"x0": txt(P["x0"])}, yh))
        return out

    def desenhar(self, D, E, spec):
        n = len(D["X"])
        tam = E.sorteia([30, 40, 50]) if n <= 15 else E.sorteia([16, 20, 24])
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            desenha_pontos(ax, E, D["X"], D["Y"], np.zeros(n, int), ["pontos"], D, spec, tam)
            if E.r.random() < 0.4:
                ax.set_title("Relação entre X e Y", fontsize=plt.rcParams["font.size"] + 1)
        return fig

    def tabela(self, D):
        return ["x", "y"], [(repr(float(a)), repr(float(b))) for a, b in zip(D["X"], D["Y"])]


# ================================================================ dispersão com grupos
class DGR:
    sigla = "DGR"

    def dados(self, r, spec):
        poucos = spec.densidade == "poucos"
        k = int(r.integers(2, 4)) if poucos else int(r.integers(3, 5))
        nomes_g, Z = series(r, k)
        tam = [int(r.integers(5, 11)) if poucos else int(r.integers(12, 26)) for _ in range(k)]
        dmin = 0.03 if poucos else 0.018
        partes, grp = [], []
        for j in range(k):
            x, y = nuvem(r, tam[j], escolhe(r, OPCOES_R))
            sx, sy = r.uniform(0.05, 0.12, 2)
            cx, cy = r.uniform(0.15, 0.85, 2)
            partes.append(np.c_[cx + sx * x, cy + sy * y])
            grp += [j] * tam[j]
        Pt, grp = np.vstack(partes), np.array(grp)
        # par: a média de Y do grupo 1 fica a m (fração da amplitude de Y) da média do grupo 0
        m = gap(r, spec.faixa)
        sinal = 1 if r.random() < 0.5 else -1
        for _ in range(6):
            Pt[:, 0], Pt[:, 1] = normaliza(Pt[:, 0]), normaliza(Pt[:, 1])
            d = Pt[grp == 1, 1].mean() - Pt[grp == 0, 1].mean()
            Pt[grp == 1, 1] += sinal * m - d
            Pt[:, 1] = normaliza(Pt[:, 1])
            Pt = afasta(Pt, dmin)
        Pt[:, 0], Pt[:, 1] = normaliza(Pt[:, 0]), normaliza(Pt[:, 1])
        exige(distancias(Pt).min() >= 0.85 * dmin, "pontos sobrepostos")
        mxg = sorted((Pt[grp == j, 0].mean() for j in range(k)), reverse=True)
        exige(mxg[0] - mxg[1] >= 2.5 * PISO, "médias de X empatadas")
        myg = sorted((Pt[grp == j, 1].max() for j in range(k)), reverse=True)
        exige(myg[0] - myg[1] >= 2.5 * PISO, "máximos de Y empatados")
        mx, my = magnitudes(r)
        est_x = "padrão" if spec.estrutura == "negativos" else spec.estrutura
        X, rx = escala(r, Pt[:, 0], est_x, mx)
        Y, ry = escala(r, Pt[:, 1], spec.estrutura, my)
        return {"X": X, "Y": Y, "g": grp, "grupos": nomes_g, "Z": Z, "refx": rx, "refy": ry, "est_x": est_x}

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        g = D["g"]
        D2["g"] = np.where(g == 0, 1, np.where(g == 1, 0, g))           # os grupos 0 e 1 trocam de cor e de nome
        return D2

    def parametros(self, r, D, spec):
        G, Y = D["grupos"], D["Y"]
        k = len(G)
        DB = self.gemeo(D, None)
        livres = list(range(2, k)) or list(range(k))              # fora do par, quando há grupos para isso
        P = {"par": (G[0], G[1]) if r.random() < 0.5 else (G[1], G[0]),
             "G_cont": escolhe(r, G), "G_tr": G[escolhe(r, livres)], "G_med": escolhe(r, G), "G_max": escolhe(r, G)}
        P["Z"] = escolhe(r, [x for x in G if x != P["G_max"]] or G) if r.random() < 0.5 else D["Z"]
        j = escolhe(r, livres)
        P["G_lim"] = G[j]
        ys = np.concatenate([Y[D["g"] == j], Y[DB["g"] == j]])
        P["limiar"] = limiar(r, ys, D["refy"], minimo=4 * PISO)[0]
        medias = [[Dx["Y"][Dx["g"] == t].mean() for t in range(k)] for Dx in (D, DB)]
        difs = [(a, b) for a in range(k) for b in range(k) if a != b
                and min(mm[a] - mm[b] for mm in medias) >= 0.15 * D["refy"]]
        P["dif"] = escolhe(r, difs) if difs else None
        return P

    def valores_eixo(self, D):
        return D["Y"]

    def perguntas(self, D, P, spec):
        X, Y, g, G, rx, ry = D["X"], D["Y"], D["g"], D["grupos"], D["refx"], D["refy"]
        k = len(G)
        maxg = np.array([Y[g == j].max() for j in range(k)])
        mxg = np.array([X[g == j].mean() for j in range(k)])
        myg = np.array([Y[g == j].mean() for j in range(k)])
        out = [Q("DGR-N1-1", {}, k)]
        o = np.argsort(-maxg)
        out.append(Q("DGR-N1-2", {}, G[o[0]], margem=margem(maxg[o[0]], maxg[o[1]], ry)))
        j = G.index(P["G_cont"])
        out.append(Q("DGR-N1-3", {"G": G[j]}, int((g == j).sum())))
        z = P["Z"]
        if z in G:
            j = G.index(z)
            ys = np.sort(Y[g == j])
            if abs(ys[-1]) >= 0.1 * ry:
                out.append(Q("DGR-N1-4", {"Z": z}, float(ys[-1]), [maxg[t] for t in range(k) if t != j] + [ys[-2]]))
        else:
            out.append(Q("DGR-N1-4", {"Z": z}, "não há"))
        o = np.argsort(-mxg)
        out.append(Q("DGR-N2-1", {}, G[o[0]], margem=margem(mxg[o[0]], mxg[o[1]], rx)))
        a, b = G.index(P["par"][0]), G.index(P["par"][1])
        out.append(Q("DGR-N2-2", {"G1": G[a], "G2": G[b]}, "Sim" if myg[a] > myg[b] else "Não",
                     margem=margem(myg[a], myg[b], ry)))
        j = G.index(P["G_tr"])
        rv = corr(X[g == j], Y[g == j])
        t = tendencia(rv)
        if t:
            out.append(Q("DGR-N2-3", {"G": G[j]}, t))
        j = G.index(P["G_lim"])
        v, ys = P["limiar"], Y[g == j]
        out.append(Q("DGR-N2-4", {"G": G[j], "v": txt(v)}, int((ys > v).sum()), margem=min(margem(v, y, ry) for y in ys)))
        j = G.index(P["G_med"])
        if abs(myg[j]) >= 0.1 * ry:
            out.append(Q("DGR-N3-1", {"G": G[j]}, float(myg[j]), [myg[t] for t in range(k) if t != j]))
        if P["dif"]:
            c, d = P["dif"]
            if myg[c] - myg[d] >= 0.1 * ry:
                out.append(Q("DGR-N3-2", {"G3": G[c], "G4": G[d]}, float(myg[c] - myg[d])))
        j = G.index(P["G_max"])
        ys = np.sort(Y[g == j])
        if abs(ys[-1]) >= 0.1 * ry:
            out.append(Q("DGR-N3-3", {"G": G[j]}, float(ys[-1]), [maxg[t] for t in range(k) if t != j] + [ys[-2]]))
        j = G.index(P["G_tr"])
        o = opcao_r(rv)
        if o:
            out.append(Q("DGR-N3-4", {"G": G[j]}, o))
        return out

    def desenhar(self, D, E, spec):
        tam = E.sorteia([28, 36]) if spec.densidade == "poucos" else E.sorteia([14, 18])
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            desenha_pontos(ax, E, D["X"], D["Y"], D["g"], D["grupos"], D, spec, tam)
            ax.legend(loc="best", title=E.sorteia([None, "Grupo"]))
            if E.r.random() < 0.4:
                ax.set_title("Relação entre X e Y por grupo", fontsize=plt.rcParams["font.size"] + 1)
        return fig

    def tabela(self, D):
        G = D["grupos"]
        return ["grupo", "x", "y"], [(G[j], repr(float(a)), repr(float(b))) for j, a, b in zip(D["g"], D["X"], D["Y"])]
