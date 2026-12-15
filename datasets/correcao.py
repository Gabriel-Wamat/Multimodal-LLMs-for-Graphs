# Regra de correção única do projeto: usada na anotação humana (etapas 1 e 4) e na correção dos modelos (etapa 8).
#   ±5%   → números: aceita se o valor lido estiver entre "min" e "max" do gabarito;
#   exata → contagens, anos, categorias, faixas, sim/não, sobe/cai e listas: igual ao gabarito, após normalizar o texto.
import re
import unicodedata

_NUM = re.compile(r"[-−–]?\s*\d[\d.,]*")


def normalizar(txt):
    """Minúsculas, sem acentos, sem espaços extras; traços unificados."""
    t = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode()
    t = t.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", t).strip().lower().strip(".;: ")


def ler_numeros(txt):
    """Leituras possíveis do primeiro número do texto. "1.234,5" e "1,234.5" têm uma leitura só; "1,234" ou
    "1.234" (um separador seguido de 3 dígitos) têm duas: decimal e milhar. Lista vazia se não houver número."""
    m = _NUM.search(str(txt).replace("−", "-").replace("–", "-"))
    if not m:
        return []
    s = m.group().replace(" ", "").rstrip(".,")
    neg = -1 if s.startswith("-") else 1
    s = s.lstrip("-")
    if "," in s and "." in s:                       # o último separador é o decimal
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        cands = [s.replace("." if dec == "," else ",", "").replace(dec, ".")]
    elif s.count(",") + s.count(".") > 1:            # 1.234.567 ou 1,234,567: milhar
        cands = [s.replace(",", "").replace(".", "")]
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        inteiro, frac = s.split(sep)
        cands = [f"{inteiro}.{frac}"]
        if len(frac) == 3 and inteiro not in ("", "0"):
            cands.append(inteiro + frac)            # também pode ser milhar
    else:
        cands = [s]
    out = []
    for c in cands:
        try:
            out.append(neg * float(c))
        except ValueError:
            pass
    return out


def ler_numero(txt):
    """Primeira leitura possível do número do texto (None se não houver)."""
    v = ler_numeros(txt)
    return v[0] if v else None


SIM = {"sim", "s", "yes", "verdadeiro", "true"}
NAO = {"nao", "n", "no", "falso", "false"}


def corrigir(item, resposta):
    """True se a resposta está certa segundo o item do gabarito (dicionário de gabarito.json)."""
    if resposta is None or str(resposta).strip() == "":
        return False
    fmt, gab = item["formato"], item["resposta"]
    if item["correcao"] == "±5%":
        return any(item["min"] - 1e-9 <= v <= item["max"] + 1e-9 for v in ler_numeros(resposta))
    r = normalizar(resposta)
    if fmt in ("número inteiro", "ano"):
        return any(float(v).is_integer() and int(v) == int(gab) for v in ler_numeros(resposta))
    if fmt == "sim/não":
        r = r.split()[0] if r else r
        return (r in SIM and gab == "Sim") or (r in NAO and gab == "Não")
    if fmt == "lista":
        itens = [normalizar(x) for x in re.split(r"[,;>\n]+", str(resposta)) if x.strip()]
        return itens == [normalizar(x) for x in str(gab).split(",")]
    if fmt.startswith("−0,9"):
        v = ler_numero(resposta)
        return v is not None and abs(v - ler_numero(gab)) < 1e-9
    return r == normalizar(gab)


# ---------------------------------------------------------------- v2
# Na v2 o gabarito traz, nos números, o valor exato ("valor") e a tolerância segura ("tol_segura"): a maior tolerância
# (1, 2, 3, 5, 10, 15, 20 ou 25%) que não aceita nenhuma resposta errada plausível. A correção padrão usa min(5%, tol_segura);
# a curva de acerto de 1% a 25% usa `tol`, só até a tol_segura do item.
TOLS_V2 = (0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25)
NAO_HA = ("nao ha", "nao existe", "nao aparece", "nao esta", "nao consta", "nenhum", "nenhuma", "inexistente", "ausente")
_PARADO = ("nao muda", "nao varia", "nao se altera", "estavel", "constante", "sem tendencia", "permanece")
_SOBE = r"\b(sobe|subiu|sobem|aumenta|aumentou|aumentam|cresce|cresceu|crescem|alta|positiva|positivo)\b"
_CAI = r"\b(cai|caiu|caem|diminui|diminuiu|diminuem|desce|desceu|decresce|queda|baixa|negativa|negativo)\b"


def _tendencia(r):
    achou = set()
    if any(p in r for p in _PARADO):
        achou.add("não muda")
    for p in _PARADO:
        r = r.replace(p, " ")
    if re.search(_SOBE, r):
        achou.add("sobe")
    if re.search(_CAI, r):
        achou.add("cai")
    return achou.pop() if len(achou) == 1 else None


def _faixa(txt):
    """Leituras possíveis dos dois números de uma faixa ("20 a 25", "20-25", "de −10 a −5")."""
    t = str(txt).replace("−", "-").replace("–", "-").replace("—", "-")
    t = re.sub(r"(\d)\s*-\s*", r"\1 a ", t)
    nums = [ler_numeros(m.group()) for m in re.finditer(r"-?\d[\d.,]*", t)]
    return nums[:2] if len(nums) >= 2 else None


def corrigir_v2(item, resposta, tol=None):
    """True se a resposta está certa segundo a linha do gabarito da v2 (gabarito.jsonl)."""
    if resposta is None or str(resposta).strip() == "":
        return False
    fmt, gab = item["formato"], str(item["resposta"])
    r = normalizar(resposta)
    nega = any(p in r for p in NAO_HA)
    if gab == "não há":
        return nega
    if item["correcao"] == "tolerância":
        if nega:
            return False
        v = float(item["valor"])
        t = tol if tol is not None else min(0.05, item.get("tol_segura") or 0.05)
        return any(abs(x - v) <= t * abs(v) + 1e-12 for x in ler_numeros(resposta))
    if fmt in ("número inteiro", "ano"):
        return any(float(x).is_integer() and int(x) == int(gab) for x in ler_numeros(resposta))
    if fmt == "sim/não":
        p = r.split()[0].strip(",.") if r else r
        return (p in SIM and gab == "Sim") or (p in NAO and gab == "Não")
    if fmt in ("sobe/cai", "sobe/cai/não muda"):
        return _tendencia(r) == gab
    if fmt == "lista":
        itens = [normalizar(x) for x in re.split(r"[,;>\n]+", str(resposta)) if x.strip()]
        return itens == [normalizar(x) for x in gab.split(",")]
    if fmt == "opção":
        g = ler_numero(gab)
        return any(abs(x - g) < 1e-9 for x in ler_numeros(resposta))
    if fmt == "faixa":
        a, g = _faixa(resposta), _faixa(gab)
        return a is not None and all(any(abs(x - gg[0]) < 1e-9 for x in aa) for aa, gg in zip(a, g))
    return r == normalizar(gab)


def curva_v2(item, resposta):
    """Acerto em cada tolerância de 1% a 25%, só até a tolerância segura do item (números); {} nos demais."""
    if item["correcao"] != "tolerância" or str(item["resposta"]) == "não há":
        return {}
    return {t: corrigir_v2(item, resposta, t) for t in TOLS_V2 if t <= (item.get("tol_segura") or TOLS_V2[-1]) + 1e-12}
