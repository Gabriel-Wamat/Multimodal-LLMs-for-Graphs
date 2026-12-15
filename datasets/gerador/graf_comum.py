# Estilo visual e funções comuns aos geradores de gráficos.
import csv
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
GRAFICOS = RAIZ / "graficos"
N_POR_TIPO = 120
SEMENTE = 20261025

FAMILIAS = [("Setor", "letra"), ("Grupo", "letra"), ("Lote", "numero"),
            ("Unidade", "numero"), ("Filial", "letra"), ("Turma", "letra")]

plt.rcParams.update({
    "figure.figsize": (8, 5), "savefig.dpi": 150, "font.size": 11,
    "axes.grid": True, "axes.axisbelow": True, "legend.frameon": False,
})


def _fonte(*opcoes):
    """Primeira fonte instalada da lista (cai na DejaVu, que vem com o matplotlib)."""
    instaladas = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in opcoes if f in instaladas), "DejaVu Sans")


def _bordas(top=False, right=False, left=True, bottom=True):
    return {"axes.spines.top": top, "axes.spines.right": right,
            "axes.spines.left": left, "axes.spines.bottom": bottom}


def _texto(cor, ticks):
    return {"text.color": cor, "axes.labelcolor": cor, "xtick.color": ticks, "ytick.color": ticks}


# 6 estilos visuais. "paleta" (9 cores bem distintas) serve às categorias da pizza;
# "fortes" (boa leitura sobre o fundo do estilo) serve a barras, linhas, pontos e caixas.
ESTILOS = {
    "clássico": dict(
        rc={"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#333333",
            "grid.color": "#D9D9D9", "grid.linestyle": "-", "grid.linewidth": 0.8,
            "font.family": _fonte("DejaVu Sans"), **_bordas(), **_texto("#222222", "#333333")},
        paleta=["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22"],
        fortes=["#1F77B4", "#2CA02C", "#9467BD", "#8C564B", "#FF7F0E"],
        tinta="#222222", destaque="#D62728"),
    "cinza": dict(
        rc={"figure.facecolor": "white", "axes.facecolor": "#EBEBEB", "axes.edgecolor": "#EBEBEB",
            "grid.color": "white", "grid.linestyle": "-", "grid.linewidth": 1.2,
            "font.family": _fonte("Arial"), **_bordas(left=False, bottom=False), **_texto("#262626", "#4D4D4D")},
        paleta=["#F8766D", "#7CAE00", "#00BFC4", "#C77CFF", "#E68613", "#0CB702", "#00A9FF", "#ED68ED", "#ABA300"],
        fortes=["#00A9FF", "#F8766D", "#7CAE00", "#C77CFF", "#E68613"],
        tinta="#333333", destaque="#E41A1C"),
    "escuro": dict(
        rc={"figure.facecolor": "#1C1F26", "axes.facecolor": "#252A33", "axes.edgecolor": "#8A8F98",
            "grid.color": "#3D4450", "grid.linestyle": "-", "grid.linewidth": 0.8,
            "font.family": _fonte("Segoe UI"), **_bordas(), **_texto("#E8E8E8", "#C8C8C8")},
        paleta=["#4CC9F0", "#F72585", "#FFD166", "#06D6A0", "#B388EB", "#FF9F1C", "#8AC926", "#EF476F", "#A0C4FF"],
        fortes=["#4CC9F0", "#06D6A0", "#FFD166", "#B388EB", "#FF9F1C"],
        tinta="#E8E8E8", destaque="#F72585"),
    "minimalista": dict(
        rc={"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#999999",
            "grid.color": "#BBBBBB", "grid.linestyle": ":", "grid.linewidth": 0.9,
            "xtick.major.size": 0, "ytick.major.size": 0,
            "font.family": _fonte("Tahoma", "Corbel"), **_bordas(left=False), **_texto("#333333", "#555555")},
        paleta=["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#666666", "#1F78B4"],
        fortes=["#1B9E77", "#7570B3", "#D95F02", "#666666", "#1F78B4"],
        tinta="#333333", destaque="#E7298A"),
    "editorial": dict(
        rc={"figure.facecolor": "#FBF8F1", "axes.facecolor": "#FBF8F1", "axes.edgecolor": "#555555",
            "grid.color": "#CFC8B8", "grid.linestyle": "--", "grid.linewidth": 0.7,
            "font.family": _fonte("Georgia", "DejaVu Serif"), **_bordas(), **_texto("#2B2B2B", "#444444")},
        paleta=["#1D3557", "#E63946", "#2A9D8F", "#E9C46A", "#6D597A", "#F4A261", "#457B9D", "#8D99AE", "#BC6C25"],
        fortes=["#1D3557", "#2A9D8F", "#6D597A", "#457B9D", "#BC6C25"],
        tinta="#2B2B2B", destaque="#E63946"),
    "pastel": dict(
        rc={"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#AAAAAA",
            "grid.color": "#E5E5E5", "grid.linestyle": "-", "grid.linewidth": 1.0,
            "font.family": _fonte("Trebuchet MS", "Verdana"), **_bordas(), **_texto("#3A3A3A", "#666666")},
        paleta=["#8DA0CB", "#FC8D62", "#66C2A5", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3", "#80B1D3"],
        fortes=["#6A8EC9", "#F07F55", "#4EB394", "#D46FB1", "#8DBF3F"],
        tinta="#555555", destaque="#B71C1C"),
}
NOMES_ESTILOS = list(ESTILOS)
TAMANHOS = [(8, 5), (8.5, 5), (7.5, 5.5), (9, 5.5), (7, 5)]


@dataclass
class Estilo:
    nome: str
    rc: dict
    paleta: list
    fortes: list
    tinta: str        # contornos e texto principal
    destaque: str     # cor de contraste (ex.: mediana do boxplot)
    r: np.random.Generator

    @property
    def fundo(self):
        return self.rc["axes.facecolor"]

    @contextmanager
    def contexto(self):
        with plt.rc_context(self.rc):
            yield

    def sorteia(self, opcoes):
        return opcoes[int(self.r.integers(len(opcoes)))]

    def cor(self):
        return self.sorteia(self.fortes)

    def cores(self, k, fonte=None):
        """k cores distintas, em ordem sorteada."""
        base = self.paleta if fonte is None else fonte
        return [base[int(j)] for j in self.r.permutation(len(base))[:k]]


def estilo(tipo, i):
    """Estilo visual do gráfico i: os 6 estilos aparecem 20 vezes em cada tipo, em ordem embaralhada.
    Tamanho, fonte, cores e marcadores vêm de um sorteio à parte, sem mexer nos dados."""
    s = sum(map(ord, tipo))
    ordem = np.random.default_rng([SEMENTE, s, 7, 7, 7]).permutation(N_POR_TIPO) % len(NOMES_ESTILOS)
    nome = NOMES_ESTILOS[int(ordem[i])]
    base = ESTILOS[nome]
    r = np.random.default_rng([SEMENTE, s, i, 1])
    rc = dict(base["rc"])
    rc["figure.figsize"] = TAMANHOS[int(r.integers(len(TAMANHOS)))]
    rc["font.size"] = float(r.choice([10, 11, 12]))
    return Estilo(nome, rc, list(base["paleta"]), list(base["fortes"]), base["tinta"], base["destaque"], r)


def gerador(tipo, i):
    """Gerador aleatório reprodutível dos dados do gráfico i de um tipo."""
    return np.random.default_rng([SEMENTE, sum(map(ord, tipo)), i])


def nomes(r, n, prefixo=None):
    pref, modo = FAMILIAS[int(r.integers(len(FAMILIAS)))] if prefixo is None else (prefixo, "letra")
    return [f"{pref} {chr(65 + k) if modo == 'letra' else k + 1}" for k in range(n)]


def grade(eixo, passo=10):
    eixo.set_major_locator(MultipleLocator(passo))


def teto(v, passo=10):
    return float(np.ceil(v / passo) * passo)


def longe_da_grade(v, passo=10):
    """True se o valor fica entre 30% e 70% do intervalo entre duas linhas de grade (exige interpolar)."""
    f = (v % passo) / passo
    return 0.3 <= f <= 0.7


def salvar_figura(fig, gid):
    GRAFICOS.mkdir(exist_ok=True)
    fig.savefig(GRAFICOS / f"{gid}.png", bbox_inches="tight")
    plt.close(fig)


def salvar_csv(gid, cabecalho, linhas):
    DADOS.mkdir(exist_ok=True)
    with open(DADOS / f"{gid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)


def escolher(r, itens):
    return itens[int(r.integers(len(itens)))]
