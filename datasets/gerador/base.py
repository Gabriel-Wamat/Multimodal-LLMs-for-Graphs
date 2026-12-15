# Base comum do gerador da v2: plano dos pares, temas e nomes, escalas, faixas de dificuldade, valores com diferenças
# controladas, tolerância segura, formatação em pt-BR e o item do gabarito.
import math
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

AQUI = Path(__file__).resolve().parent
V1_FONTE = AQUI.parent.parent / "Dataset_Graficos" / "_fonte"
if V1_FONTE.exists():                 # no repositório, graf_comum.py fica nesta mesma pasta
    sys.path.insert(0, str(V1_FONTE))
from graf_comum import ESTILOS, TAMANHOS  # noqa: E402  (os 6 estilos visuais)

from catalogo_v2 import CATALOGO, PERGUNTA_DO_PAR, TIPOS  # noqa: E402

SEMENTE = 20261205
SIGLAS = list(TIPOS)
NOMES_ESTILOS = list(ESTILOS)

# Faixas de dificuldade: tamanho da diferença que decide a resposta das perguntas de comparação,
# como fração da amplitude dos dados (ou do maior valor, quando o eixo começa em zero).
FAIXAS = {"fácil": (0.15, 0.30), "média": (0.05, 0.10), "difícil": (0.01, 0.04)}
NOMES_FAIXAS = list(FAIXAS)
PISO = 0.012            # menor diferença entre dois elementos quaisquer (evita empates visuais)
TOLS = (0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25)

# Estruturas de eixo possíveis em cada tipo (rodízio dentro do tipo).
ESTRUTURAS = {"BAR": ["padrão", "negativos", "log"], "LIN": ["padrão", "sem zero", "log", "negativos"],
              "DIS": ["padrão", "sem zero", "negativos"], "PIZ": ["padrão"], "HIS": ["padrão", "sem zero", "negativos"],
              "BOX": ["padrão", "sem zero", "negativos"], "BAG": ["padrão", "negativos"], "BEM": ["padrão"],
              "ARE": ["padrão"], "DGR": ["padrão", "sem zero", "negativos"], "MCA": ["sequencial", "divergente"],
              "RAD": ["padrão"]}

# ---------------------------------------------------------------- temas e nomes
TEMAS = {
    "países": ["Brasil", "Argentina", "Chile", "Peru", "Colômbia", "México", "Uruguai", "Paraguai", "Bolívia", "Equador",
               "Venezuela", "Canadá", "Portugal", "Espanha", "França", "Itália", "Alemanha", "Japão", "China", "Índia",
               "Egito", "Quênia", "Angola", "Moçambique", "Austrália", "Noruega", "Suécia", "Polônia", "Grécia",
               "Turquia", "Marrocos", "Nigéria", "Cuba", "Irlanda", "Bélgica", "Holanda", "Suíça", "Áustria", "Coreia",
               "Vietnã"],
    "cidades": ["Recife", "Salvador", "Fortaleza", "Natal", "Maceió", "Aracaju", "João Pessoa", "Teresina", "São Luís",
                "Belém", "Manaus", "Macapá", "Boa Vista", "Palmas", "Goiânia", "Brasília", "Cuiabá", "Campo Grande",
                "Curitiba", "Florianópolis", "Porto Alegre", "Vitória", "Rio de Janeiro", "São Paulo", "Belo Horizonte",
                "Campinas", "Santos", "Londrina", "Joinville", "Caruaru", "Petrolina", "Mossoró", "Sobral", "Imperatriz",
                "Juazeiro", "Itabuna", "Uberlândia", "Pelotas", "Blumenau", "Anápolis"],
    "produtos": ["Café", "Arroz", "Feijão", "Milho", "Soja", "Trigo", "Açúcar", "Leite", "Queijo", "Manteiga", "Ovos",
                 "Frango", "Carne", "Peixe", "Batata", "Tomate", "Cebola", "Alho", "Banana", "Maçã", "Laranja", "Uva",
                 "Manga", "Abacaxi", "Mamão", "Limão", "Cenoura", "Alface", "Farinha", "Óleo", "Sal", "Pão", "Biscoito",
                 "Macarrão", "Iogurte", "Chá", "Mel", "Aveia", "Castanha", "Cacau"],
    "setores": ["Indústria", "Comércio", "Serviços", "Agricultura", "Pecuária", "Mineração", "Energia", "Transporte",
                "Turismo", "Educação", "Saúde", "Construção", "Tecnologia", "Finanças", "Seguros", "Imóveis",
                "Telecomunicações", "Logística", "Varejo", "Atacado", "Têxtil", "Química", "Papel", "Metalurgia",
                "Automotivo", "Alimentos", "Bebidas", "Farmacêutico", "Cultura", "Esporte", "Pesca", "Florestal",
                "Saneamento", "Segurança", "Publicidade", "Jurídico", "Consultoria", "Design", "Pesquisa", "Moda"],
    "esportes": ["Futebol", "Vôlei", "Basquete", "Handebol", "Natação", "Atletismo", "Tênis", "Judô", "Boxe", "Remo",
                 "Ciclismo", "Ginástica", "Surfe", "Skate", "Xadrez", "Golfe", "Rúgbi", "Beisebol", "Esgrima", "Hipismo",
                 "Canoagem", "Vela", "Polo", "Badminton", "Squash", "Karatê", "Taekwondo", "Escalada", "Triatlo",
                 "Maratona", "Caratê", "Capoeira", "Patinação", "Hóquei", "Críquete", "Arco", "Tiro", "Luta", "Dança",
                 "Corrida"],
    "cursos": ["Direito", "Medicina", "Economia", "Física", "Química", "Biologia", "História", "Geografia", "Letras",
               "Filosofia", "Música", "Artes", "Arquitetura", "Engenharia", "Computação", "Matemática", "Estatística",
               "Psicologia", "Pedagogia", "Nutrição", "Enfermagem", "Farmácia", "Odontologia", "Veterinária",
               "Agronomia", "Zootecnia", "Jornalismo", "Publicidade", "Turismo", "Contabilidade", "Administração",
               "Sociologia", "Antropologia", "Oceanografia", "Geologia", "Astronomia", "Design", "Cinema", "Teatro",
               "Dança"],
}
SERIES = [["Norte", "Nordeste", "Sul", "Sudeste", "Centro-Oeste"], ["Online", "Loja física", "Atacado", "Revenda", "Exportação"],
          ["Plano A", "Plano B", "Plano C", "Plano D", "Plano E"], ["Manhã", "Tarde", "Noite", "Madrugada", "Integral"],
          ["Ouro", "Prata", "Bronze", "Básico", "Premium"], ["Grupo 1", "Grupo 2", "Grupo 3", "Grupo 4", "Grupo 5"]]
MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
ROTULOS = ["Valor", "Vendas", "Receita", "Produção", "Quantidade", "Índice", "Pontuação", "Consumo", "Exportações",
           "Matrículas"]
ROTULOS_NEG = ["Saldo", "Variação", "Lucro", "Resultado", "Balanço", "Diferença"]
TITULOS = ["{r} por {t}", "{r} em {t}", "Comparação de {r_min}", "{r}"]


# ---------------------------------------------------------------- plano dos pares
@dataclass
class Spec:
    tipo: str
    par: int
    faixa: str
    densidade: str
    estrutura: str
    estilo: str

    def rng(self, *extra):
        """Gerador reprodutível do par; textos viram números estáveis (crc32)."""
        partes = [zlib.crc32(x.encode()) if isinstance(x, str) else int(x) for x in extra]
        return np.random.default_rng([SEMENTE, self.par, *partes])

    @property
    def gid(self):
        return f"{self.tipo}-{self.par:05d}"


def plano(n_pares):
    """Lista fixa de Specs: tipo em rodízio, depois faixa, densidade e estrutura em rodízio dentro do tipo.
    O estilo é sorteado (semente própria). O mesmo número de pares por tipo e faixa, a menos de 1."""
    out = []
    for k in range(n_pares):
        tipo = SIGLAS[k % len(SIGLAS)]
        j = k // len(SIGLAS)
        est = ESTRUTURAS[tipo]
        out.append(Spec(tipo, k, NOMES_FAIXAS[j % 3], ("poucos", "muitos")[(j // 3) % 2], est[(j // 6) % len(est)],
                        NOMES_ESTILOS[int(np.random.default_rng([SEMENTE, 7, k]).integers(len(NOMES_ESTILOS)))]))
    return out


class Rejeita(Exception):
    """Dados sorteados não servem (empate, pergunta ambígua): o par é sorteado de novo."""


def exige(cond, msg=""):
    if not cond:
        raise Rejeita(msg)


# ---------------------------------------------------------------- números
def br(v, casas=1):
    """Número em pt-BR (1.234,5), com sinal de menos tipográfico."""
    s = f"{abs(v):,.{casas}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    return ("−" + s) if v < 0 and any(c not in "0,." for c in s) else s


def casas_para(v):
    """Casas decimais para escrever um número com cerca de 3 algarismos significativos."""
    if v == 0:
        return 0
    return int(min(3, max(0, 2 - math.floor(math.log10(abs(v))))))


def txt(v):
    """Número de referência citado na pergunta (limiar, total etc.), sem casas inúteis."""
    c = casas_para(v)
    s = br(v, c)
    if "," in s:
        s = s.rstrip("0").rstrip(",")
    return s


def arredonda(v, ref):
    """Arredonda para 4 algarismos significativos da referência (o CSV guarda o valor arredondado)."""
    res = 10 ** (math.floor(math.log10(abs(ref))) - 3)
    return np.round(np.asarray(v, dtype=float) / res) * res


def magnitude(r):
    """Ordem de grandeza dos dados: de décimos (0 a 1) até milhões."""
    return 10.0 ** int(r.integers(-1, 7))


def gap(r, faixa):
    return float(r.uniform(*FAIXAS[faixa]))


def ordenados(r, n, faixa, decisivos, fixos=None, amplitude=1.0):
    """n valores em ordem decrescente, de 1 até 1 − amplitude. As diferenças entre as posições k e k+1, para k em
    `decisivos`, ficam na faixa de dificuldade; as de `fixos` ({k: tamanho}) têm o tamanho pedido; as demais têm pelo
    menos PISO e dividem o que sobra. Todas as diferenças são frações do maior valor (ou da amplitude, se ela é 1)."""
    lo, hi = FAIXAS[faixa]
    fixos = dict(fixos or {})
    dec = [k for k in sorted(set(decisivos)) if 0 <= k < n - 1 and k not in fixos]
    livres = [k for k in range(n - 1) if k not in dec and k not in fixos]
    orc = 0.98 * amplitude - sum(fixos.values()) - PISO * len(livres)
    exige(orc >= lo * len(dec), "sem espaço para as diferenças decisivas")
    g = np.zeros(n - 1)
    for k, t in fixos.items():
        g[k] = t
    usado = 0.0
    for i, k in enumerate(dec):
        teto = min(hi, orc - usado - (len(dec) - i - 1) * lo)
        g[k] = r.uniform(lo, teto) if teto > lo else lo
        usado += g[k]
    sobra = amplitude - g.sum() - PISO * len(livres)
    if livres:
        g[livres] = PISO + r.dirichlet(np.ones(len(livres))) * sobra
    else:
        g = g * amplitude / g.sum()
    return 1 - np.concatenate([[0], np.cumsum(g)])


def valores_serie(r, n, faixa, decisivos, estrutura, mag=None):
    """n valores em ordem decrescente para a estrutura do eixo, com as diferenças decisivas na faixa.
    Devolve (valores, referência das margens, log?).
    padrão: de zero para cima, o menor entre 8% e 35% do maior (referência: o maior valor);
    sem zero: base longe de zero (referência: a amplitude); negativos: o zero cai no meio de uma diferença de 10% a 16%
    da amplitude, então nenhum valor fica perto de zero; log: de 2 a 4 ordens de grandeza (referência: a amplitude
    em log10)."""
    mag = magnitude(r) if mag is None else mag
    K = float(r.uniform(1.2, 9.5)) * mag
    nd = len({k for k in decisivos if 0 <= k < n - 1})
    precisa = (FAIXAS[faixa][0] * nd + PISO * (n - 1 - nd)) / 0.98      # menor amplitude que comporta as diferenças
    if estrutura == "padrão":
        amp_min = min(0.97, max(0.65, precisa + 0.02))
        s = ordenados(r, n, faixa, decisivos, amplitude=float(r.uniform(amp_min, max(amp_min, 0.92))))
        return arredonda(s * K, K), K, False
    if estrutura == "sem zero":
        s = ordenados(r, n, faixa, decisivos)
        return arredonda(K * float(r.uniform(1.5, 6)) + s * K, K), K, False
    if estrutura == "negativos":
        meio = [k for k in range(n - 1) if 0.25 <= (k + 0.5) / (n - 1) <= 0.75 and k not in decisivos]
        exige(meio, "sem lugar para o zero")
        k0 = escolhe(r, meio)
        z = min(float(r.uniform(0.10, 0.16)), 0.98 - precisa - 0.005)
        exige(z >= 0.06, "sem espaço para o zero")
        s = ordenados(r, n, faixa, decisivos, fixos={k0: z})
        c = s[k0 + 1] + z * float(r.uniform(0.4, 0.6))
        return arredonda((s - c) * K, K), K, False
    if estrutura == "log":
        s = ordenados(r, n, faixa, decisivos)
        dec = float(r.uniform(2, 4))
        v = 10 ** (math.log10(mag) - 1 + s * dec)
        return np.array([float(f"{x:.4g}") for x in v]), dec, True
    raise ValueError(estrutura)


def margem(a, b, ref, log=False):
    """Diferença entre dois valores como fração da referência (em log10 se o eixo é logarítmico)."""
    if log:
        return abs(math.log10(a) - math.log10(b)) / ref
    return abs(a - b) / ref


def redondo(lo, hi):
    """Número "redondo" entre lo e hi, longe das pontas (de 30% a 70% do intervalo)."""
    a, b = lo + 0.3 * (hi - lo), hi - 0.3 * (hi - lo)
    e = math.floor(math.log10(hi - lo))
    for ee in range(e + 1, e - 5, -1):
        for m in (5, 2, 1):
            passo = m * 10.0 ** ee
            v = round(((lo + hi) / 2) / passo) * passo
            if a <= v <= b:
                return float(f"{v:.10g}")
    return float(f"{(lo + hi) / 2:.4g}")


def limiar(r, valores, ref, log=False, minimo=2 * PISO):
    """Valor redondo entre dois valores vizinhos, para "quantos acima de v". Sorteia entre as diferenças grandes o bastante
    e devolve (v, margem até o valor mais próximo)."""
    s = np.sort(np.asarray(valores, dtype=float))
    cands = []
    for k in range(len(s) - 1):
        lo, hi = float(s[k]), float(s[k + 1])
        if margem(lo, hi, ref, log) >= minimo:
            v = redondo(lo, hi)
            cands.append((v, min(margem(v, lo, ref, log), margem(v, hi, ref, log))))
    exige(cands, "sem limiar")
    return cands[int(r.integers(len(cands)))]


def tol_segura(v, erradas):
    """Maior tolerância relativa (em TOLS) em que nenhuma resposta errada plausível seria aceita. Erradas a até 1% da
    resposta certa não contam (no desenho não se distinguem dela), então o resultado é no mínimo 1%."""
    erradas = [w for w in erradas if w is not None and abs(w - v) > TOLS[0] * abs(v)]
    ok = [t for t in TOLS if all(abs(w - v) > t * abs(v) for w in erradas)]
    return max(ok) if ok else 0.0


# ---------------------------------------------------------------- nomes
def nomes(r, n, tema=None):
    """n nomes de um tema, em ordem sorteada, e um nome do mesmo tema que não está no gráfico (para "não há")."""
    tema = tema or list(TEMAS)[int(r.integers(len(TEMAS)))]
    lista = TEMAS[tema]
    idx = r.permutation(len(lista))[:n + 1]
    return [lista[i] for i in idx[:n]], lista[idx[n]], tema


def series(r, n):
    lista = SERIES[int(r.integers(len(SERIES)))]
    idx = r.permutation(len(lista))[:n + 1]
    return [lista[i] for i in idx[:n]], lista[idx[n]]


def anos(r, n):
    a0 = int(r.integers(1980, 2026 - n))
    return list(range(a0, a0 + n))


def escolhe(r, itens):
    return itens[int(r.integers(len(itens)))]


# ---------------------------------------------------------------- desenho
@dataclass
class Estilo:
    nome: str
    rc: dict
    paleta: list
    fortes: list
    tinta: str
    destaque: str
    r: np.random.Generator

    def cor(self):
        return self.fortes[int(self.r.integers(len(self.fortes)))]

    def cores(self, k, fonte=None):
        base = self.paleta if fonte is None else fonte
        return [base[int(j)] for j in self.r.permutation(len(base))[:k]]

    def sorteia(self, opcoes):
        return opcoes[int(self.r.integers(len(opcoes)))]


def estilo(spec):
    """Estilo visual do par (os dois gêmeos ficam iguais): semente própria, separada dos dados."""
    base = ESTILOS[spec.estilo]
    r = spec.rng("visual")
    rc = dict(base["rc"])
    tam = TAMANHOS[int(r.integers(len(TAMANHOS)))]
    if spec.densidade == "muitos":
        tam = (tam[0] * 1.15, tam[1] * 1.1)
    rc["figure.figsize"] = tam
    rc["font.size"] = float(r.choice([10, 11, 12]))
    rc["savefig.dpi"] = 150
    return Estilo(spec.estilo, rc, list(base["paleta"]), list(base["fortes"]), base["tinta"], base["destaque"], r)


def fmt_eixo(passo_ref=None):
    """Rótulos dos eixos em pt-BR (1.000; 0,25), com as casas que o passo das marcas pede."""
    def f(x, _pos):
        if abs(x) < 1e-12:
            return "0"
        c = casas_para(passo_ref) if passo_ref else casas_para(x)
        s = br(x, max(0, c - 1) if passo_ref else c)
        return s.rstrip("0").rstrip(",") if "," in s else s
    return FuncFormatter(f)


def eixo_valores(ax, eixo, ext, estrutura, nbins=6, zero=True):
    """Limites, marcas e rótulos do eixo de valores. `ext` = (mínimo, máximo) dos dois gêmeos, para que o eixo seja o
    mesmo nos dois e a única diferença seja a mudança mínima."""
    a = ax.yaxis if eixo == "y" else ax.xaxis
    setlim = ax.set_ylim if eixo == "y" else ax.set_xlim
    vmin, vmax = float(ext[0]), float(ext[1])
    if estrutura == "log":
        (ax.set_yscale if eixo == "y" else ax.set_xscale)("log")
        setlim(10 ** math.floor(math.log10(vmin)), 10 ** math.ceil(math.log10(vmax)))
        a.set_major_formatter(FuncFormatter(lambda x, _p: txt(x)))
        return
    base0 = zero and vmin >= 0
    amp = vmax - (0 if base0 else vmin)
    lo = 0.0 if base0 else vmin - 0.08 * amp
    hi = vmax + 0.08 * amp if vmax > 0 else 0.0
    setlim(lo, hi)
    loc = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
    a.set_major_locator(loc)
    ticks = loc.tick_values(lo, hi)
    a.set_major_formatter(fmt_eixo(ticks[1] - ticks[0] if len(ticks) > 1 else amp))
    if lo < 0 < hi:
        (ax.axhline if eixo == "y" else ax.axvline)(0, color="#888888", linewidth=0.8, zorder=1)


def titulo(ax, r, rotulo, tema):
    if r.random() < 0.5:
        modelo = escolhe(r, TITULOS)
        ax.set_title(modelo.format(r=rotulo, t=tema, r_min=rotulo.lower()), fontsize=plt.rcParams["font.size"] + 1)


def salvar(fig, caminho):
    fig.savefig(caminho, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- perguntas
@dataclass
class Q:
    """Uma pergunta respondida: id da pergunta-modelo, valores do texto, resposta e informações para a correção."""
    pid: str
    params: dict
    resposta: object
    erradas: tuple = ()          # respostas erradas plausíveis (números), para a tolerância segura
    margem: float = None         # diferença que decide a resposta (comparações), como fração da referência
    casas: int = None


def item(spec, lado, Qi, redacao):
    """Linha do gabarito."""
    c = CATALOGO[Qi.pid]
    gid = f"{spec.gid}-{lado}"
    reg = {"id": f"{gid}-{Qi.pid[4:]}", "grafico": gid, "par": spec.par, "lado": lado, "tipo": TIPOS[spec.tipo],
           "faixa": spec.faixa, "densidade": spec.densidade, "estrutura": spec.estrutura, "estilo": spec.estilo,
           "nivel": c["nivel"], "pergunta_id": Qi.pid, "redacao": int(redacao),
           "pergunta": c["redacoes"][redacao].format(**Qi.params), "formato": c["formato"], "correcao": c["correcao"],
           "pergunta_do_par": c["par"], "margem": None if Qi.margem is None else round(float(Qi.margem), 4),
           "valor": None, "tol_segura": None}
    v = Qi.resposta
    if isinstance(v, (float, np.floating)) and c["correcao"] == "tolerância":
        v = float(v)
        casas = Qi.casas if Qi.casas is not None else casas_para(v)
        reg.update(resposta=br(v, casas), valor=float(f"{v:.12g}"),      # 12 algarismos: igual em qualquer máquina
                   tol_segura=tol_segura(v, Qi.erradas))
    else:
        reg["resposta"] = str(int(v)) if isinstance(v, (int, np.integer)) else str(v)
    return reg
