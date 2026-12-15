# Tipos ao longo do tempo: linhas (LIN) e área empilhada (ARE). O eixo X são anos seguidos.
import copy
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from base import (FAIXAS, PISO, Q, ROTULOS, ROTULOS_NEG, anos, arredonda, eixo_valores, escolhe, exige, gap,
                  limiar, magnitude, margem, series, titulo, txt)
from t_categorias import tamanho


def passeio(r, n):
    """Série suave em [0, 1]: tendência + passeio aleatório."""
    y = np.cumsum(r.normal(0, float(r.uniform(0.05, 0.18)), n)) + float(r.uniform(-1, 1)) * np.linspace(0, 1, n)
    return y


def normaliza(Y, lo=0.0, hi=1.0):
    a, b = Y.min(), Y.max()
    return lo + (Y - a) / (b - a) * (hi - lo)


def para_estrutura(r, Yn, estrutura):
    """Converte valores normalizados (amplitude 1) para a estrutura do eixo. Devolve (valores, referência, log?)."""
    mag = magnitude(r)
    K = float(r.uniform(1.2, 9.5)) * mag
    if estrutura == "padrão":
        return arredonda((0.15 + 0.85 * Yn) * K, K), 0.85 * K, False     # eixo de zero; a amplitude é 85% do maior
    if estrutura == "sem zero":
        return arredonda(K * float(r.uniform(1.5, 6)) + Yn * K, K), K, False
    if estrutura == "negativos":
        c = float(r.uniform(0.3, 0.7))
        Y = (Yn - c) * K
        perto = np.abs(Y) < 0.04 * K                     # nenhum valor colado no zero (leitura e tolerância relativa)
        Y[perto] = np.where(Y[perto] >= 0, 1, -1) * r.uniform(0.04, 0.07, perto.sum()) * K
        return arredonda(Y, K), K, False
    dec = float(r.uniform(2, 3.5))
    Y = 10 ** (math.log10(mag) - 1 + Yn * dec)
    return np.vectorize(lambda x: float(f"{x:.4g}"))(Y), dec, True


def leitura_eixo_x(ax, xs, E):
    n = len(xs)
    passo = 1 if n <= 12 else E.sorteia([2, 5]) if n <= 20 else 5
    ax.xaxis.set_major_locator(MultipleLocator(passo))
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _p: str(int(round(x)))))


# ================================================================ linhas
class LIN:
    sigla = "LIN"

    def dados(self, r, spec):
        n = tamanho(r, spec, (5, 6), (15, 30))
        k = int(r.integers(1, 5))
        xs = anos(r, n)
        nomes_s, Z = series(r, k)
        Yn = normaliza(np.array([passeio(r, n) for _ in range(k)]), 0.0, 1.0)
        # par: a série 0 sobe ou cai entre x1 e x2, com diferença na faixa
        g = gap(r, spec.faixa)
        i1 = int(r.integers(0, n - 1))
        i2 = int(r.integers(i1 + 1, n))
        sobe = r.random() < 0.5
        alvo = Yn[0, i1] + (g if sobe else -g)
        exige(0.0 <= Yn[0, i1] - g and Yn[0, i1] + g <= 1.0, "sem espaço para o par")
        Yn[0, i2] = alvo
        Y, ref, log = para_estrutura(r, Yn, spec.estrutura)
        rot = escolhe(r, ROTULOS_NEG if spec.estrutura == "negativos" else ROTULOS)
        return {"x": xs, "series": nomes_s, "Y": Y, "ref": ref, "log": log, "Z": Z, "rotulo": rot,
                "i1": i1, "i2": i2, "g": g, "tema": "ano"}

    def parametros(self, r, D, spec):
        xs, S, Y, ref, log = D["x"], D["series"], D["Y"], D["ref"], D["log"]
        n, k = len(xs), len(S)
        i2 = D["i2"]
        livres = [i for i in range(n) if i != i2]
        P = {"x1": D["i1"], "x2": i2, "leitura": (int(r.integers(k)), escolhe(r, livres)),
             "Z": (int(r.integers(k)) if r.random() < 0.5 else None, escolhe(r, livres)),
             "S": int(r.integers(k)), "limiar": None}
        P["limiar"] = limiar(r, Y[P["S"]], ref, log)[0]
        if k >= 2:
            cands = []
            for i in livres:
                col = Y[:, i]
                o = np.argsort(-col)
                if margem(col[o[0]], col[o[1]], ref, log) >= 2 * PISO:
                    cands.append(i)
            exige(cands, "séries empatadas")
            P["x_maior"] = escolhe(r, cands)
            lo, hi = FAIXAS[spec.faixa]
            pares = [(a, b, i) for i in livres for a in range(k) for b in range(k) if a != b and Y[a, i] > Y[b, i]]
            na_faixa = [p for p in pares if lo <= margem(Y[p[0], p[2]], Y[p[1], p[2]], ref, log) <= hi]
            ok = na_faixa or [p for p in pares if margem(Y[p[0], p[2]], Y[p[1], p[2]], ref, log) >= 2 * PISO]
            exige(ok, "sem par de séries")
            a, b, i = escolhe(r, ok)
            P["acima"] = (a, b, i) if r.random() < 0.5 else (b, a, i)
            dif = [(a, b, i) for (a, b, i) in pares if Y[a, i] - Y[b, i] >= 0.15 * ref * (1 if not log else 0)
                   and (not log or Y[a, i] >= 1.3 * Y[b, i])]
            exige(dif, "sem diferença grande entre séries")
            P["dif"] = escolhe(r, dif)
        if spec.estrutura != "negativos":
            s = P["S"]
            vp = [(a, b) for a in livres for b in livres if a < b and abs(Y[s, b] - Y[s, a]) >= 0.1 * abs(Y[s, a])]
            exige(vp, "sem variação")
            P["var"] = escolhe(r, vp)
        return P

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        Y = D["Y"]
        i1, i2 = P["x1"], P["x2"]
        if D["log"]:
            D2["Y"][0, i2] = float(f"{Y[0, i1] ** 2 / Y[0, i2]:.4g}")          # espelho em log
        else:
            D2["Y"][0, i2] = 2 * Y[0, i1] - Y[0, i2]
        return D2

    def valores_eixo(self, D):
        return D["Y"]

    def perguntas(self, D, P, spec):
        xs, S, Y, ref, log = D["x"], D["series"], D["Y"], D["ref"], D["log"]
        n, k = len(xs), len(S)
        out = []
        s, i = P["leitura"]
        viz = [Y[s, j] for j in (i - 1, i + 1) if 0 <= j < n] + [Y[t, i] for t in range(k) if t != s]
        out.append(Q("LIN-N1-1", {"S": S[s], "x": xs[i]}, float(Y[s, i]), viz))
        s = P["S"]
        y = Y[s]
        o = np.argsort(-y)
        out.append(Q("LIN-N1-2", {"S": S[s]}, str(xs[o[0]]), margem=margem(y[o[0]], y[o[1]], ref, log)))
        out.append(Q("LIN-N1-3", {"S": S[s]}, str(xs[o[-1]]), margem=margem(y[o[-1]], y[o[-2]], ref, log)))
        out.append(Q("LIN-N1-4", {}, k))
        z, i = P["Z"]
        nome_z = S[z] if z is not None else D["Z"]
        out.append(Q("LIN-N1-5", {"Z": nome_z, "x": xs[i]}, float(Y[z, i]) if z is not None else "não há",
                     [Y[t, i] for t in range(k) if t != z]))
        i1, i2 = P["x1"], P["x2"]
        out.append(Q("LIN-N2-1", {"S": S[0], "x1": xs[i1], "x2": xs[i2]}, "sobe" if Y[0, i2] > Y[0, i1] else "cai",
                     margem=margem(Y[0, i1], Y[0, i2], ref, log)))
        if k >= 2:
            i = P["x_maior"]
            col = Y[:, i]
            oo = np.argsort(-col)
            out.append(Q("LIN-N2-2", {"x": xs[i]}, S[oo[0]], margem=margem(col[oo[0]], col[oo[1]], ref, log)))
            a, b, i = P["acima"]
            out.append(Q("LIN-N2-3", {"x": xs[i], "S1": S[a], "S2": S[b]}, "Sim" if Y[a, i] > Y[b, i] else "Não",
                         margem=margem(Y[a, i], Y[b, i], ref, log)))
        v = P["limiar"]
        out.append(Q("LIN-N2-4", {"S": S[s], "v": txt(v)}, int((y > v).sum()), margem=min(margem(v, w, ref, log) for w in y)))
        if "var" in P:
            a, b = P["var"]
            vr = 100 * (y[b] - y[a]) / y[a]
            out.append(Q("LIN-N3-1", {"S": S[s], "x1": xs[a], "x2": xs[b]}, float(vr),
                         [100 * (y[c] - y[a]) / y[a] for c in (b - 1, b + 1) if 0 <= c < n and c != a]))
        if abs(y.mean()) >= 0.1 * (ref if not log else abs(y).max()):
            out.append(Q("LIN-N3-2", {"S": S[s]}, float(y.mean())))
        if k >= 2:
            a, b, i = P["dif"]
            out.append(Q("LIN-N3-3", {"S1": S[a], "S2": S[b], "x": xs[i]}, float(Y[a, i] - Y[b, i]),
                         [float(Y[a, j] - Y[b, j]) for j in (i - 1, i + 1) if 0 <= j < n]))
        d = np.diff(y)
        od = np.argsort(-d)
        out.append(Q("LIN-N3-4", {"S": S[s]}, str(xs[od[0] + 1]), margem=margem(d[od[0]], d[od[1]], ref) if not log
                     else abs(math.log10(y[od[0] + 1] / y[od[0]]) - math.log10(y[od[1] + 1] / y[od[1]])) / ref))
        return out

    def desenhar(self, D, E, spec):
        xs, S, Y = D["x"], D["series"], D["Y"]
        cores = E.cores(len(S), E.fortes)
        marcas = E.r.random() < 0.6
        mk = E.sorteia(["o", "s", "^", "D"])
        nb = E.sorteia([5, 6, 7, 8])
        estilos_linha = ["-", "--", "-.", ":"]
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            for i, s in enumerate(S):
                ax.plot(xs, Y[i], color=cores[i], linewidth=2, linestyle=estilos_linha[i] if len(S) > 1 else "-",
                        marker=mk if marcas else None, markersize=4.5, label=s, zorder=3)
            eixo_valores(ax, "y", D["ext"], spec.estrutura, nb, zero=spec.estrutura == "padrão")
            leitura_eixo_x(ax, xs, E)
            ax.set_ylabel(D["rotulo"])
            ax.set_xlabel("Ano")
            if len(S) > 1:
                ax.legend(loc="best")
            else:
                ax.set_title(f"Série {S[0]}")
        return fig

    def tabela(self, D):
        return ["ano"] + list(D["series"]), [[x] + [repr(float(v)) for v in D["Y"][:, j]] for j, x in enumerate(D["x"])]


# ================================================================ área empilhada
class ARE:
    sigla = "ARE"

    def dados(self, r, spec):
        n = tamanho(r, spec, (5, 6), (15, 25))
        k = int(r.integers(2, 5))
        xs = anos(r, n)
        nomes_s, _ = series(r, k)
        K = float(r.uniform(1.2, 9.5)) * magnitude(r)
        L = np.array([normaliza(passeio(r, n), *sorted(r.uniform(0.15, 1.0, 2))) for _ in range(k)])
        L = L / L.sum(axis=0).max() * 0.85 * K                     # o maior total fica em 85% de K
        R = 0.85 * K
        g = gap(r, spec.faixa)
        i1 = int(r.integers(0, n - 1))
        i2 = int(r.integers(i1 + 1, n))
        tot = L.sum(axis=0)
        sobe = r.random() < 0.5
        alvo = tot[i1] + (g if sobe else -g) * R
        L[-1, i2] += alvo - tot[i2]
        exige(L[-1, i2] - 2 * g * R >= 0.03 * R and L[-1, i2] + 2 * g * R > 0, "camada de cima fina demais")
        exige(L.sum(axis=0).max() <= 1.05 * K, "total alto demais")
        return {"x": xs, "series": nomes_s, "L": arredonda(L, K), "ref": float(L.sum(axis=0).max()),
                "i1": i1, "i2": i2, "rotulo": escolhe(r, ROTULOS)}

    def parametros(self, r, D, spec):
        xs, S, L, ref = D["x"], D["series"], D["L"], D["ref"]
        n, k = len(xs), len(S)
        tot = L.sum(axis=0)
        livres = [i for i in range(n) if i != D["i2"]]
        cam = [i for i in livres if (lambda c: margem(c[np.argsort(-c)[0]], c[np.argsort(-c)[1]], ref))(L[:, i]) >= 2 * PISO]
        exige(cam, "camadas empatadas")
        sim = r.random() < 0.5
        cresce = [(s, a, b) for s in range(k) for a in livres for b in livres if a < b
                  and abs(L[s, b] - L[s, a]) >= 2 * PISO * ref and (L[s, b] > L[s, a]) == sim]
        exige(cresce, "sem camada que cresce")
        var = [(a, b) for a in livres for b in livres if a < b and abs(tot[b] - tot[a]) >= 0.1 * tot[a]]
        exige(var, "sem variação do total")
        P = {"x1": D["i1"], "x2": D["i2"], "leitura": escolhe(r, livres), "base": escolhe(r, livres),
             "x_cam": escolhe(r, cam), "cresce": escolhe(r, cresce), "limiar": limiar(r, tot, ref)[0],
             "camada": (int(r.integers(1, k)), escolhe(r, livres)), "var": escolhe(r, var)}
        return P

    def gemeo(self, D, P):
        D2 = copy.deepcopy(D)
        tot = D["L"].sum(axis=0)
        i1, i2 = P["x1"], P["x2"]
        D2["L"][-1, i2] += 2 * (tot[i1] - tot[i2])
        return D2

    def valores_eixo(self, D):
        return np.concatenate([[0.0], D["L"].sum(axis=0)])

    def perguntas(self, D, P, spec):
        xs, S, L, ref = D["x"], D["series"], D["L"], D["ref"]
        n, k = len(xs), len(S)
        tot = L.sum(axis=0)
        cum = np.cumsum(L, axis=0)
        out = []
        i = P["leitura"]
        out.append(Q("ARE-N1-1", {"x": xs[i]}, float(tot[i]),
                     [tot[j] for j in (i - 1, i + 1) if 0 <= j < n] + list(cum[:-1, i])))
        o = np.argsort(-tot)
        out.append(Q("ARE-N1-2", {}, str(xs[o[0]]), margem=margem(tot[o[0]], tot[o[1]], ref)))
        out.append(Q("ARE-N1-3", {}, k))
        i = P["base"]
        out.append(Q("ARE-N1-4", {"S0": S[0], "x": xs[i]}, float(L[0, i]),
                     [L[0, j] for j in (i - 1, i + 1) if 0 <= j < n] + [cum[1, i]]))
        i1, i2 = P["x1"], P["x2"]
        out.append(Q("ARE-N2-1", {"x1": xs[i1], "x2": xs[i2]}, "sobe" if tot[i2] > tot[i1] else "cai",
                     margem=margem(tot[i1], tot[i2], ref)))
        i = P["x_cam"]
        oc = np.argsort(-L[:, i])
        out.append(Q("ARE-N2-2", {"x": xs[i]}, S[oc[0]], margem=margem(L[oc[0], i], L[oc[1], i], ref)))
        s, a, b = P["cresce"]
        out.append(Q("ARE-N2-3", {"S": S[s], "x3": xs[a], "x4": xs[b]}, "Sim" if L[s, b] > L[s, a] else "Não",
                     margem=margem(L[s, a], L[s, b], ref)))
        v = P["limiar"]
        out.append(Q("ARE-N2-4", {"v": txt(v)}, int((tot > v).sum()), margem=min(margem(v, w, ref) for w in tot)))
        s, i = P["camada"]
        out.append(Q("ARE-N3-1", {"S": S[s], "x": xs[i]}, float(L[s, i]),
                     [cum[s, i], cum[s - 1, i]] + [L[s, j] for j in (i - 1, i + 1) if 0 <= j < n]))
        out.append(Q("ARE-N3-2", {"S": S[s], "x": xs[i]}, float(100 * L[s, i] / tot[i]),
                     [100 * L[t, i] / tot[i] for t in range(k) if t != s]))
        a, b = P["var"]
        out.append(Q("ARE-N3-3", {"x3": xs[a], "x4": xs[b]}, float(100 * (tot[b] - tot[a]) / tot[a]),
                     [100 * (tot[c] - tot[a]) / tot[a] for c in (b - 1, b + 1) if 0 <= c < n and c != a]))
        out.append(Q("ARE-N3-4", {}, float(tot.mean())))
        return out

    def desenhar(self, D, E, spec):
        xs, S, L = D["x"], D["series"], D["L"]
        cores = E.cores(len(S))
        nb = E.sorteia([5, 6, 7, 8])
        contorno = E.r.random() < 0.5
        with plt.rc_context(E.rc):
            fig, ax = plt.subplots()
            ax.stackplot(xs, L, labels=S, colors=cores, alpha=0.9,
                         edgecolor=E.tinta if contorno else "none", linewidth=0.6)
            eixo_valores(ax, "y", D["ext"], "padrão", nb)
            leitura_eixo_x(ax, xs, E)
            ax.set_xlim(xs[0], xs[-1])
            ax.set_ylabel(D["rotulo"])
            ax.set_xlabel("Ano")
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), reverse=True)
            titulo(ax, E.r, D["rotulo"], "camada")
        return fig

    def tabela(self, D):
        return ["ano"] + list(D["series"]), [[x] + [repr(float(v)) for v in D["L"][:, j]] for j, x in enumerate(D["x"])]
