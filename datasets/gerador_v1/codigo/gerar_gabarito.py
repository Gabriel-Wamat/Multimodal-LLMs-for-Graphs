# Calcula o gabarito de todas as perguntas que se aplicam a cada gráfico, só a partir dos CSVs
# (dados/*.csv) e dos marcadores sorteados para cada gráfico (dados/parametros.json). Gera:
#   dados/gabarito.json – um item por pergunta (lido pela página de conferência e pelo código de avaliação)
#   gabarito.xlsx       – uma aba por tipo, uma linha por pergunta, com colunas para a conferência manual
#   conferencia.html    – página para conferir gráfico por gráfico (abre direto no navegador, sem internet)
# Antes de gravar, confere ambiguidades (empates, valores em cima de limites etc.) e para se achar alguma.
# Uso: python gerar_gabarito.py
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.cbook import boxplot_stats      # as mesmas estatísticas que o boxplot desenhado usa

import graf_dispersao
import graf_histograma
from perguntas import TIPOS, catalogo

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
TOLERANCIA = 0.05
CAT = {c[0]: c for c in catalogo()}             # id → (id, tipo, nível, pergunta, formato, correção, como obter)
P = json.loads((DADOS / "parametros.json").read_text(encoding="utf-8"))
AVISOS = []


# ---------------------------------------------------------------- utilidades
def br(v, casas=1, sinal=False):
    """Número no formato brasileiro (1.234,5), com o sinal de menos tipográfico."""
    s = f"{abs(v):,.{casas}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    if v < 0 and any(ch not in "0,." for ch in s):
        return "−" + s
    return ("+" + s) if sinal and v > 0 else s


def num(v):
    """Valor de referência sem casas decimais quando for inteiro (55 em vez de 55,0)."""
    return br(v, 0) if float(v).is_integer() else br(v, 1)


def checar(ok, gid, pid, msg):
    if not ok:
        AVISOS.append(f"{gid} {pid}: {msg}")


def ler(gid):
    with open(DADOS / f"{gid}.csv", encoding="utf-8") as f:
        linhas = list(csv.reader(f))
    return linhas[0], linhas[1:]


def item(gid, pid, valores, resposta, conferir, casas=1):
    """Monta um item do gabarito. Números com correção ±5% ganham o intervalo aceito."""
    _, tipo, nivel, modelo, formato, correcao, _ = CAT[pid]
    reg = {"id": f"{gid}-{pid[4:]}", "grafico": gid, "tipo": TIPOS[tipo], "estilo": P[gid]["estilo"],
           "nivel": nivel, "pergunta_id": pid, "pergunta": modelo.format(**valores), "formato": formato,
           "correcao": correcao, "conferir": conferir}
    if correcao == "±5%":
        v = float(resposta)
        f = 10 ** (casas + 1)                       # limites arredondados para fora, com uma casa a mais
        lo = math.floor((v - TOLERANCIA * abs(v)) * f) / f
        hi = math.ceil((v + TOLERANCIA * abs(v)) * f) / f
        reg.update(resposta=round(v, casas + 2), resposta_txt=br(v, casas), casas=casas, min=lo, max=hi,
                   aceita=f"{br(lo, casas + 1)} a {br(hi, casas + 1)}")
    else:
        txt = str(resposta) if not isinstance(resposta, float) else br(resposta, casas)
        reg.update(resposta=resposta, resposta_txt=txt, casas=None, min=None, max=None, aceita="exata")
    return reg


def lista(pares, casas=1, unidade=""):
    return " > ".join(f"{c} {br(v, casas)}{unidade}" for c, v in pares)


# ---------------------------------------------------------------- barras
def barras(gid, p):
    _, rows = ler(gid)
    val = {c: float(x) for c, x in rows}
    cats = list(val)
    ordem = sorted(cats, key=lambda c: -val[c])
    soma = sum(val.values())
    checar(len(set(val.values())) == len(val), gid, "BAR", "há barras com o mesmo valor")
    out = []

    a = p["BAR-N1-1"]["A"]
    out.append(item(gid, "BAR-N1-1", {"A": a}, val[a], f"{a} = {br(val[a])}"))
    m1, m2 = ordem[0], ordem[1]
    out.append(item(gid, "BAR-N1-2", {}, m1, f"Maior: {m1} ({br(val[m1])}) · 2ª maior: {m2} ({br(val[m2])})"))
    menor = ordem[-1]
    out.append(item(gid, "BAR-N1-3", {}, len(cats),
                    f"{len(cats)} categorias, de {cats[0]} a {cats[-1]}; a barra mais baixa é {menor} ({br(val[menor])})"))

    a, b = p["BAR-N2-1"]["A"], p["BAR-N2-1"]["B"]
    out.append(item(gid, "BAR-N2-1", {"A": a, "B": b}, "Sim" if val[a] > val[b] else "Não",
                    f"{a} = {br(val[a])} · {b} = {br(val[b])}"))
    out.append(item(gid, "BAR-N2-2", {}, ", ".join(ordem), lista([(c, val[c]) for c in ordem])))
    v = p["BAR-N2-3"]["v"]
    acima = sorted((c for c in cats if val[c] > v), key=lambda c: val[c])
    abaixo = sorted((c for c in cats if val[c] < v), key=lambda c: -val[c])
    checar(all(abs(val[c] - v) >= 0.5 for c in cats), gid, "BAR-N2-3", "barra quase em cima do limite")
    out.append(item(gid, "BAR-N2-3", {"v": num(v)}, len(acima),
                    f"{len(acima)} barras acima de {num(v)}; as mais próximas do limite: "
                    f"{acima[0]} {br(val[acima[0]])} (acima) e {abaixo[0]} {br(val[abaixo[0]])} (abaixo)"))

    a, b = p["BAR-N3-1"]["A"], p["BAR-N3-1"]["B"]
    out.append(item(gid, "BAR-N3-1", {"A": a, "B": b}, val[a] - val[b],
                    f"{a} {br(val[a])} − {b} {br(val[b])} = {br(val[a] - val[b])}"))
    out.append(item(gid, "BAR-N3-2", {}, soma / len(cats),
                    f"Soma {br(soma)} ÷ {len(cats)} barras = {br(soma / len(cats), 2)}"))
    a = p["BAR-N3-3"]["A"]
    out.append(item(gid, "BAR-N3-3", {"A": a}, 100 * val[a] / soma,
                    f"{a} {br(val[a])} ÷ soma {br(soma)} × 100 = {br(100 * val[a] / soma, 2)}%"))
    tabela = {"colunas": ["Categoria", "Valor"], "linhas": [[c, br(val[c])] for c in cats]}
    return out, tabela


# ---------------------------------------------------------------- linhas
def linhas(gid, p):
    cab, rows = ler(gid)
    series = cab[1:]
    anos = [int(r[0]) for r in rows]
    Y = {s: np.array([float(r[j + 1]) for r in rows]) for j, s in enumerate(series)}
    y = lambda s, ano: Y[s][anos.index(ano)]
    out = []

    s, x = p["LIN-N1-1"]["S"], p["LIN-N1-1"]["x"]
    out.append(item(gid, "LIN-N1-1", {"S": s, "x": x}, y(s, x), f"{s} em {x} = {br(y(s, x))}"))
    for pid, maior in (("LIN-N1-2", True), ("LIN-N1-3", False)):
        s = p[pid]["S"]
        o = np.argsort(-Y[s] if maior else Y[s], kind="stable")
        k1, k2 = int(o[0]), int(o[1])
        checar(Y[s][k1] != Y[s][k2], gid, pid, "empate no extremo")
        nome = ("Máximo", "2º maior") if maior else ("Mínimo", "2º menor")
        out.append(item(gid, pid, {"S": s}, anos[k1],
                        f"{s}: {nome[0].lower()} {br(Y[s][k1])} em {anos[k1]} · {nome[1]}: {br(Y[s][k2])} em {anos[k2]}"))

    s, x1, x2 = p["LIN-N2-1"]["S"], p["LIN-N2-1"]["x1"], p["LIN-N2-1"]["x2"]
    i1, i2 = anos.index(x1), anos.index(x2)
    y1, y2 = Y[s][i1], Y[s][i2]
    checar(y1 != y2, gid, "LIN-N2-1", "valores iguais nos dois anos")
    trecho = Y[s][i1:i2 + 1]
    if y2 > y1:
        k = i1 + int(np.argmin(trecho))
        desvio = f"; no caminho desce até {br(Y[s][k])} em {anos[k]}"
    else:
        k = i1 + int(np.argmax(trecho))
        desvio = f"; no caminho sobe até {br(Y[s][k])} em {anos[k]}"
    out.append(item(gid, "LIN-N2-1", {"S": s, "x1": x1, "x2": x2}, "sobe" if y2 > y1 else "cai",
                    f"{s}: {x1} = {br(y1)} → {x2} = {br(y2)} ({br(y2 - y1, sinal=True)}){desvio}"))

    x = p["LIN-N2-2"]["x"]
    no_ano = sorted(series, key=lambda s: -y(s, x))
    checar(y(no_ano[0], x) != y(no_ano[1], x), gid, "LIN-N2-2", "empate no ano")
    out.append(item(gid, "LIN-N2-2", {"x": x}, no_ano[0], f"Em {x}: " + lista([(s, y(s, x)) for s in no_ano])))

    s1, s2 = p["LIN-N2-3"]["S1"], p["LIN-N2-3"]["S2"]
    d = Y[s1] - Y[s2]
    checar(np.all(d != 0), gid, "LIN-N2-3", "as séries se tocam (diferença zero) em algum ano")
    k = next(j for j in range(1, len(d)) if np.sign(d[j]) != np.sign(d[0]))
    pos, antes = ("acima", "abaixo") if d[k] > 0 else ("abaixo", "acima")
    out.append(item(gid, "LIN-N2-3", {"S1": s1, "S2": s2, "pos": pos}, anos[k],
                    f"Até {anos[k - 1]} a {s1} fica {antes} da {s2} ({anos[k - 1]}: {br(Y[s1][k - 1])} e "
                    f"{br(Y[s2][k - 1])}); em {anos[k]}: {br(Y[s1][k])} e {br(Y[s2][k])}"))

    s, x1, x2 = p["LIN-N3-1"]["S"], p["LIN-N3-1"]["x1"], p["LIN-N3-1"]["x2"]
    y1, y2 = y(s, x1), y(s, x2)
    vp = 100 * (y2 - y1) / y1
    out.append(item(gid, "LIN-N3-1", {"S": s, "x1": x1, "x2": x2}, vp,
                    f"({br(y2)} − {br(y1)}) ÷ {br(y1)} × 100 = {br(vp, 2, sinal=True)}%"))
    s = p["LIN-N3-2"]["S"]
    out.append(item(gid, "LIN-N3-2", {"S": s}, Y[s].mean(),
                    f"Soma {br(Y[s].sum())} ÷ {len(anos)} anos = {br(Y[s].mean(), 2)}"))
    s1, s2, x = p["LIN-N3-3"]["S1"], p["LIN-N3-3"]["S2"], p["LIN-N3-3"]["x"]
    out.append(item(gid, "LIN-N3-3", {"S1": s1, "S2": s2, "x": x}, y(s1, x) - y(s2, x),
                    f"Em {x}: {s1} {br(y(s1, x))} − {s2} {br(y(s2, x))} = {br(y(s1, x) - y(s2, x))}"))
    tabela = {"colunas": ["Ano"] + series,
              "linhas": [[str(a)] + [br(Y[s][j]) for s in series] for j, a in enumerate(anos)]}
    return out, tabela


# ---------------------------------------------------------------- dispersão
OPCOES_R = [(-0.9, "−0,9"), (-0.5, "−0,5"), (0.0, "0"), (0.5, "0,5"), (0.9, "0,9")]


def dispersao(gid, p, i):
    _, rows = ler(gid)
    X = np.array([[float(a), float(b)] for a, b in rows])
    x, yv = X[:, 0], X[:, 1]
    n = len(X)
    D = np.hypot(x[:, None] - x[None, :], yv[:, None] - yv[None, :])
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1)
    med = float(np.median(nn))
    r = float(np.corrcoef(x, yv)[0, 1])
    ponto = lambda k: f"({br(x[k])}; {br(yv[k])})"
    out = []

    juntos = [(a, b) for a in range(n) for b in range(a + 1, n) if D[a, b] < 1.5]
    extra = ("; quase sobrepostos: " + " e ".join(f"{ponto(a)} com {ponto(b)}" for a, b in juntos)) if juntos else ""
    out.append(item(gid, "DIS-N1-1", {}, n, f"{n} pontos no CSV{extra}"))
    for pid, maior in (("DIS-N1-2", True), ("DIS-N1-3", False)):
        o = np.argsort(-yv if maior else yv, kind="stable")
        k1, k2 = int(o[0]), int(o[1])
        checar(yv[k1] != yv[k2], gid, pid, "empate no extremo")
        nome = ("Maior", "2º maior") if maior else ("Menor", "2º menor")
        out.append(item(gid, pid, {}, yv[k1],
                        f"{nome[0]} Y = {br(yv[k1])} (em X = {br(x[k1])}) · {nome[1]}: {br(yv[k2])} (em X = {br(x[k2])})"))

    tend = "sobe" if r >= 0.3 else "cai" if r <= -0.3 else "não muda"
    checar(not 0.2 <= abs(r) <= 0.4, gid, "DIS-N2-1", f"r = {r:.2f} perto do limite de 0,3")
    out.append(item(gid, "DIS-N2-1", {}, tend, f"Correlação r = {br(r, 2)}"))
    k = int(np.argmax(nn))
    razao, segunda = nn[k] / med, np.sort(nn)[-2] / med
    isolado = razao >= 4
    checar(isolado == graf_dispersao.isolado(i), gid, "DIS-N2-2", "ponto isolado não confere com o planejado")
    checar(segunda <= 2.5 and (razao >= 4 or razao <= 2.5), gid, "DIS-N2-2", "isolamento ambíguo")
    if isolado:
        txt = (f"Ponto {ponto(k)} fica a {br(nn[k])} do vizinho mais próximo: {br(razao)}× a distância típica "
               f"entre vizinhos ({br(med)}); o 2º mais afastado fica a {br(segunda)}×")
    else:
        txt = f"Nenhum ponto passa de {br(razao)}× a distância típica entre vizinhos ({br(med)})"
    out.append(item(gid, "DIS-N2-2", {}, "Sim" if isolado else "Não", txt))
    v = p["DIS-N2-3"]["v"]
    checar(np.abs(yv - v).min() >= 0.5, gid, "DIS-N2-3", "ponto quase em cima do limite")
    cima, baixo = yv[yv > v], yv[yv < v]
    lados = [f"{br(cima.min())} (acima)" if len(cima) else "nenhum acima",
             f"{br(baixo.max())} (abaixo)" if len(baixo) else "nenhum abaixo"]
    out.append(item(gid, "DIS-N2-3", {"v": num(v)}, int((yv > v).sum()),
                    f"{int((yv > v).sum())} de {n} pontos com Y > {num(v)}; os mais próximos do limite: "
                    f"{lados[0]} e {lados[1]}"))

    dist = sorted((abs(r - o), t) for o, t in OPCOES_R)
    checar(dist[1][0] - dist[0][0] >= 0.1, gid, "DIS-N3-1", "r no meio de duas opções")
    out.append(item(gid, "DIS-N3-1", {}, dist[0][1], f"Correlação r = {br(r, 2)} → mais perto de {dist[0][1]}"))
    out.append(item(gid, "DIS-N3-2", {}, yv.mean(), f"Soma de Y {br(yv.sum())} ÷ {n} pontos = {br(yv.mean(), 2)}"))
    b, a0 = np.polyfit(x, yv, 1)
    out.append(item(gid, "DIS-N3-3", {}, b,
                    f"Regressão linear de Y em X: Y = {br(a0, 1)} {'+' if b >= 0 else '−'} {br(abs(b), 3)} × X",
                    casas=3))
    tabela = {"colunas": ["X", "Y"], "linhas": [[br(a), br(c)] for a, c in sorted(zip(x, yv))]}
    return out, tabela


# ---------------------------------------------------------------- pizza
def pizza(gid, p):
    _, rows = ler(gid)
    val = {c: float(x) for c, x in rows}
    cats = list(val)
    ordem = sorted(cats, key=lambda c: -val[c])
    checar(len(set(val.values())) == len(val), gid, "PIZ", "fatias com o mesmo valor")
    checar(abs(sum(val.values()) - 100) < 0.05, gid, "PIZ", "percentuais não somam 100")
    out = []

    a = p["PIZ-N1-1"]["A"]
    out.append(item(gid, "PIZ-N1-1", {"A": a}, val[a], f"{a} = {br(val[a])}%"))
    m1, m2 = ordem[0], ordem[1]
    out.append(item(gid, "PIZ-N1-2", {}, m1, f"Maior: {m1} ({br(val[m1])}%) · 2ª maior: {m2} ({br(val[m2])}%)"))
    menor = ordem[-1]
    out.append(item(gid, "PIZ-N1-3", {}, len(cats),
                    f"{len(cats)} categorias, de {cats[0]} a {cats[-1]}; a menor fatia é {menor} ({br(val[menor])}%)"))

    a, b = p["PIZ-N2-1"]["A"], p["PIZ-N2-1"]["B"]
    out.append(item(gid, "PIZ-N2-1", {"A": a, "B": b}, "Sim" if val[a] > val[b] else "Não",
                    f"{a} = {br(val[a])}% · {b} = {br(val[b])}%"))
    out.append(item(gid, "PIZ-N2-2", {}, ", ".join(ordem), lista([(c, val[c]) for c in ordem], unidade="%")))
    a = p["PIZ-N2-3"]["A"]
    checar(abs(val[a] - 25) >= 1, gid, "PIZ-N2-3", "fatia quase igual a 25%")
    out.append(item(gid, "PIZ-N2-3", {"A": a}, "Sim" if val[a] > 25 else "Não",
                    f"{a} = {br(val[a])}% (um quarto do total = 25%)"))

    a, b = p["PIZ-N3-1"]["A"], p["PIZ-N3-1"]["B"]
    out.append(item(gid, "PIZ-N3-1", {"A": a, "B": b}, val[a] + val[b],
                    f"{a} {br(val[a])}% + {b} {br(val[b])}% = {br(val[a] + val[b])}%"))
    a, b = p["PIZ-N3-2"]["A"], p["PIZ-N3-2"]["B"]
    out.append(item(gid, "PIZ-N3-2", {"A": a, "B": b}, val[a] / val[b],
                    f"{a} {br(val[a])}% ÷ {b} {br(val[b])}% = {br(val[a] / val[b], 3)}", casas=2))
    a, T = p["PIZ-N3-3"]["A"], p["PIZ-N3-3"]["T"]
    out.append(item(gid, "PIZ-N3-3", {"A": a, "T": br(T, 0)}, T * val[a] / 100,
                    f"{br(T, 0)} × {br(val[a])}% = {br(T * val[a] / 100, 2)}"))
    tabela = {"colunas": ["Categoria", "Percentual"], "linhas": [[c, br(val[c]) + "%"] for c in cats]}
    return out, tabela


# ---------------------------------------------------------------- histograma
def histograma(gid, p, i):
    _, rows = ler(gid)
    ini = [int(r[0]) for r in rows]
    fim = [int(r[1]) for r in rows]
    c = np.array([int(r[2]) for r in rows])
    rot = [f"{a}–{b}" for a, b in zip(ini, fim)]
    k_de = {f: k for k, f in enumerate(rot)}
    total = int(c.sum())
    fora = p.get("nao_se_aplica", [])
    out = []

    f = p["HIS-N1-1"]["f"]
    out.append(item(gid, "HIS-N1-1", {"f": f}, float(c[k_de[f]]), f"Faixa {f}: {c[k_de[f]]}", casas=0))
    o = np.argsort(-c, kind="stable")
    checar(c[o[0]] != c[o[1]], gid, "HIS-N1-2", "empate na faixa mais alta")
    out.append(item(gid, "HIS-N1-2", {}, rot[o[0]],
                    f"Maior: {rot[o[0]]} ({c[o[0]]}) · 2ª maior: {rot[o[1]]} ({c[o[1]]})"))
    barras = int((c > 0).sum())
    vazias = [rot[k] for k in range(len(c)) if c[k] == 0]
    menor = int(np.argmin(np.where(c > 0, c, c.max() + 1)))
    extra = f"; as faixas {' e '.join(vazias)} estão vazias (sem barra)" if vazias else ""
    out.append(item(gid, "HIS-N1-3", {}, barras,
                    f"{barras} barras entre {ini[0]} e {fim[-1]} (faixas de largura {fim[0] - ini[0]}){extra}; "
                    f"a mais baixa é {rot[menor]} ({c[menor]})"))

    if "HIS-N2-1" not in fora:
        g = graf_histograma.assimetria(c)
        fm = graf_histograma.forma(i)
        confere = {"simétrica": abs(g) <= 0.15, "assimétrica à direita": g >= 0.45,
                   "assimétrica à esquerda": g <= -0.45}.get(fm, False)
        checar(confere, gid, "HIS-N2-1", f"forma '{fm}' não confere com a assimetria {g:.2f}")
        leitura = {"simétrica": "perto de zero", "assimétrica à direita": "positivo: cauda longa à direita",
                   "assimétrica à esquerda": "negativo: cauda longa à esquerda"}[fm]
        out.append(item(gid, "HIS-N2-1", {}, fm, f"Coeficiente de assimetria = {br(g, 2)} ({leitura})"))
    if "HIS-N2-2" not in fora:
        picos = [k for k in range(len(c))
                 if (k == 0 or c[k] > c[k - 1]) and (k == len(c) - 1 or c[k] > c[k + 1])]
        checar(len(picos) == graf_histograma._picos(c) and len(picos) == (2 if graf_histograma.forma(i) == "bimodal" else 1),
               gid, "HIS-N2-2", "nº de picos não confere")
        out.append(item(gid, "HIS-N2-2", {}, len(picos),
                        ("Picos em " if len(picos) > 1 else "Pico em ") + " e ".join(f"{rot[k]} ({c[k]})" for k in picos)))
    f1, f2 = p["HIS-N2-3"]["f1"], p["HIS-N2-3"]["f2"]
    c1, c2 = int(c[k_de[f1]]), int(c[k_de[f2]])
    checar(c1 != c2, gid, "HIS-N2-3", "faixas com a mesma contagem")
    out.append(item(gid, "HIS-N2-3", {"f1": f1, "f2": f2}, "Sim" if c1 > c2 else "Não", f"{f1}: {c1} · {f2}: {c2}"))

    out.append(item(gid, "HIS-N3-1", {}, float(total), f"Soma das {barras} barras = {total}", casas=0))
    v = p["HIS-N3-2"]["v"]
    checar(v in ini or v in fim, gid, "HIS-N3-2", "o limite não coincide com uma borda de faixa")
    abaixo = int(c[[k for k in range(len(c)) if fim[k] <= v]].sum())
    out.append(item(gid, "HIS-N3-2", {"v": num(v)}, 100 * abaixo / total,
                    f"Abaixo de {num(v)}: {abaixo} de {total} = {br(100 * abaixo / total, 2)}%"))
    acum = np.cumsum(c) / total
    k = int(np.argmax(acum >= 0.5))
    checar(min(abs(acum - 0.5)) >= 0.02, gid, "HIS-N3-3", "acumulado muito perto de 50% numa borda")
    antes = f"{br(100 * acum[k - 1])}% até {fim[k - 1]} · " if k > 0 else ""
    out.append(item(gid, "HIS-N3-3", {}, rot[k],
                    f"Acumulado: {antes}{br(100 * acum[k])}% até {fim[k]} → a mediana fica em {rot[k]}"))
    tabela = {"colunas": ["Faixa", "Contagem", "Acumulado"],
              "linhas": [[rot[k], str(c[k]), br(100 * acum[k]) + "%"] for k in range(len(c))]}
    return out, tabela


# ---------------------------------------------------------------- boxplot
def boxplot(gid, p):
    _, rows = ler(gid)
    grupos = {}
    for g, v in rows:
        grupos.setdefault(g, []).append(float(v))
    S = {g: boxplot_stats(np.array(v))[0] for g, v in grupos.items()}
    out = []

    a = p["BOX-N1-1"]["A"]
    out.append(item(gid, "BOX-N1-1", {"A": a}, S[a]["med"],
                    f"{a}: mediana {br(S[a]['med'])} (caixa de {br(S[a]['q1'])} a {br(S[a]['q3'])})"))
    a = p["BOX-N1-2"]["A"]
    lim = S[a]["q3"] + 1.5 * S[a]["iqr"]
    acima = sorted(f for f in S[a]["fliers"] if f > S[a]["q3"])
    extra = f"; acima dele só outliers: {', '.join(br(f) for f in acima)}" if acima else ""
    out.append(item(gid, "BOX-N1-2", {"A": a}, S[a]["whishi"],
                    f"{a}: o bigode superior termina em {br(S[a]['whishi'])}, o maior valor até o limite "
                    f"Q3 + 1,5 × IQR = {br(lim)}{extra}"))
    a = p["BOX-N1-3"]["A"]
    fl = sorted(S[a]["fliers"])
    juntos = [(u, w) for u, w in zip(fl, fl[1:]) if w - u < 1.5]
    if fl:
        txt = f"{a}: {len(fl)} outlier{'s' if len(fl) > 1 else ''}: {', '.join(br(f) for f in fl)}"
        txt += ("; quase sobrepostos: " + " e ".join(f"{br(u)}/{br(w)}" for u, w in juntos)) if juntos else ""
    else:
        txt = f"{a}: nenhum ponto fora dos bigodes"
    out.append(item(gid, "BOX-N1-3", {"A": a}, len(fl), txt))

    for pid, chave, nome in (("BOX-N2-1", "med", "mediana"), ("BOX-N2-2", "iqr", "caixa (IQR)")):
        o = sorted(S, key=lambda g: -S[g][chave])
        checar(S[o[0]][chave] != S[o[1]][chave], gid, pid, "empate")
        out.append(item(gid, pid, {}, o[0], f"Maior {nome}: {o[0]} ({br(S[o[0]][chave])}) · 2ª: {o[1]} ({br(S[o[1]][chave])})"))
    a, b = p["BOX-N2-3"]["A"], p["BOX-N2-3"]["B"]
    folga = min(S[a]["q3"], S[b]["q3"]) - max(S[a]["q1"], S[b]["q1"])
    checar(abs(folga) >= 0.3, gid, "BOX-N2-3", "caixas encostadas")
    out.append(item(gid, "BOX-N2-3", {"A": a, "B": b}, "Sim" if folga > 0 else "Não",
                    f"Caixa do {a}: {br(S[a]['q1'])} a {br(S[a]['q3'])} · caixa do {b}: {br(S[b]['q1'])} a "
                    f"{br(S[b]['q3'])} → {'sobrepõem' if folga > 0 else 'vão'} de {br(abs(folga))}"))

    a = p["BOX-N3-1"]["A"]
    out.append(item(gid, "BOX-N3-1", {"A": a}, S[a]["iqr"],
                    f"{a}: Q3 {br(S[a]['q3'])} − Q1 {br(S[a]['q1'])} = {br(S[a]['iqr'])}"))
    a, b = p["BOX-N3-2"]["A"], p["BOX-N3-2"]["B"]
    d = S[a]["med"] - S[b]["med"]
    out.append(item(gid, "BOX-N3-2", {"A": a, "B": b}, d,
                    f"Mediana do {a} {br(S[a]['med'])} − mediana do {b} {br(S[b]['med'])} = {br(d)}"))
    a = p["BOX-N3-3"]["A"]
    lim = S[a]["q3"] + 1.5 * S[a]["iqr"]
    out.append(item(gid, "BOX-N3-3", {"A": a}, lim,
                    f"{a}: Q3 {br(S[a]['q3'])} + 1,5 × IQR {br(S[a]['iqr'])} = {br(lim)}"))
    tabela = {"colunas": ["Grupo", "Mín. (bigode)", "Q1", "Mediana", "Q3", "Máx. (bigode)", "Outliers"],
              "linhas": [[g, br(s["whislo"]), br(s["q1"]), br(s["med"]), br(s["q3"]), br(s["whishi"]),
                          ", ".join(br(f) for f in sorted(s["fliers"])) or "—"] for g, s in S.items()]}
    return out, tabela


# ---------------------------------------------------------------- saídas
def gravar_planilha(itens):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    F, VERMELHO = "Arial", "DB1E2F"
    cab_fonte = Font(name=F, size=10, bold=True, color="FFFFFF")
    fonte = Font(name=F, size=10)
    negrito = Font(name=F, size=10, bold=True)
    link = Font(name=F, size=10, color="0563C1", underline="single")
    suave = Font(name=F, size=9.5, color="595959")
    faixas = [PatternFill("solid", start_color="FFFFFF"), PatternFill("solid", start_color="F3F5F8")]
    linha = Side(style="thin", color="DDE1E6")
    borda = Border(left=linha, right=linha, top=linha, bottom=linha)
    meio = Alignment(vertical="center", wrap_text=True)
    centro = Alignment(vertical="center", horizontal="center")
    colunas = [("Item", 15), ("Gráfico", 10), ("Estilo", 11), ("Nível", 6), ("Pergunta", 46), ("Resposta", 30),
               ("Aceita", 15), ("Como conferir", 62), ("Conferência", 12), ("Observação", 28)]
    formato = {0: "0", 1: "0.0", 2: "0.00", 3: "0.000"}

    wb = Workbook()
    wb.remove(wb.active)
    for cod, nome in TIPOS.items():
        ws = wb.create_sheet(nome)
        for j, (titulo, largura) in enumerate(colunas, 1):
            c = ws.cell(row=1, column=j, value=titulo)
            c.font, c.border, c.alignment = cab_fonte, borda, centro
            c.fill = PatternFill("solid", start_color=VERMELHO)
            ws.column_dimensions[c.column_letter].width = largura
        graf_anterior, faixa = None, 1
        for it in (x for x in itens if x["grafico"].startswith(cod)):
            if it["grafico"] != graf_anterior:
                graf_anterior, faixa = it["grafico"], 1 - faixa
            numerico = it["correcao"] == "±5%" or isinstance(it["resposta"], int)
            ws.append([it["id"], it["grafico"], it["estilo"], it["nivel"], it["pergunta"],
                       it["resposta"] if numerico else it["resposta_txt"],
                       it["aceita"], it["conferir"], None, None])
            r = ws.max_row
            for j in range(1, len(colunas) + 1):
                c = ws.cell(row=r, column=j)
                c.font, c.border, c.alignment, c.fill = fonte, borda, meio, faixas[faixa]
            g = ws.cell(row=r, column=2)
            g.hyperlink, g.font = f"graficos/{it['grafico']}.png", link
            ws.cell(row=r, column=4).font = negrito
            ws.cell(row=r, column=4).alignment = centro
            ws.cell(row=r, column=8).font = suave
            resp = ws.cell(row=r, column=6)
            resp.font = negrito
            if numerico:
                resp.number_format = formato[it["casas"] if it["casas"] is not None else 0]
                resp.alignment = Alignment(vertical="center", horizontal="left")
        dv = DataValidation(type="list", formula1='"Certo,Errado"', allow_blank=True)
        dv.add(f"I2:I{ws.max_row}")
        ws.add_data_validation(dv)
        ws.freeze_panes = "C2"
        ws.auto_filter.ref = f"A1:J{ws.max_row}"
    wb.save(RAIZ / "gabarito.xlsx")


def gravar_pagina(itens, tabelas):
    from graf_comum import NOMES_ESTILOS
    modelo = (Path(__file__).parent / "conferencia_modelo.html").read_text(encoding="utf-8")
    dados = {
        "itens": [{"i": it["id"], "g": it["grafico"], "n": it["nivel"], "p": it["pergunta_id"], "q": it["pergunta"],
                   "r": it["resposta_txt"], "a": it["aceita"], "k": it["correcao"], "c": it["conferir"]} for it in itens],
        "graficos": [{"id": gid, "tipo": TIPOS[gid[:3]], "estilo": P[gid]["estilo"]} for gid in P],
        "tabelas": tabelas, "tipos": list(TIPOS.values()), "estilos": NOMES_ESTILOS,
    }
    js = json.dumps(dados, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (RAIZ / "conferencia.html").write_text(modelo.replace("/*__DADOS__*/", js), encoding="utf-8")


# ---------------------------------------------------------------- execução
def calcular():
    itens, tabelas = [], {}
    for gid in P:
        tipo, i = gid[:3], int(gid[4:]) - 1
        p = P[gid]
        if tipo == "BAR":
            novos, tab = barras(gid, p)
        elif tipo == "LIN":
            novos, tab = linhas(gid, p)
        elif tipo == "DIS":
            novos, tab = dispersao(gid, p, i)
        elif tipo == "PIZ":
            novos, tab = pizza(gid, p)
        elif tipo == "HIS":
            novos, tab = histograma(gid, p, i)
        else:
            novos, tab = boxplot(gid, p)
        itens += novos
        tabelas[gid] = tab
    return itens, tabelas


if __name__ == "__main__":
    itens, tabelas = calcular()
    if AVISOS:
        print(f"{len(AVISOS)} avisos — nada foi gravado:")
        print("\n".join(AVISOS[:40]))
        sys.exit(1)
    (DADOS / "gabarito.json").write_text(json.dumps(itens, ensure_ascii=False, indent=1), encoding="utf-8")
    gravar_planilha(itens)
    gravar_pagina(itens, tabelas)
    print(f"ok: {len(itens)} itens em {len(tabelas)} gráficos, sem avisos")
