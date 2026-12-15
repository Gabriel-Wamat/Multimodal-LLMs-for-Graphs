"""Format-tolerant scorer V2.1. Same answer key and tolerances as ``graficos-v2-pt-v1``.

It only changes how an answer is *read*: surrounding markdown, a leading "resposta:", a
trailing "%" or an approximation word no longer make a correct value unreadable; lists may
use line breaks, bullets, brackets/quotes (Python-style lists) or a final " e "; ranges may be written "X-Y", "de X a Y" or
"entre X e Y"; verb forms of sobe/cai/não muda are mapped. A response holding two
different numbers where one is expected stays unreadable (no guessing).
"""
import re
from decimal import Decimal

from v2.storage import norm, number

SCORER = "graficos-v2-pt-v21"
NUM = r"[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[+-]?\d+(?:[.,]\d+)?"
APPROX = r"^(?:aproximadamente|aprox\.?|cerca de|em torno de|por volta de|quase|~|≈)\s*"


def clean(response):
    text = str(response).replace("−", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"[*`_]+", "", text).strip()
    text = re.sub(r"^\s*(?:resposta|answer)\s*[:\-]\s*", "", text, flags=re.I)
    return text.strip()


def number21(response):
    text = norm(clean(response))
    text = re.sub(APPROX, "", text).strip()
    text = re.sub(r"\s*%$", "", text).strip()
    value = number(text)
    if value is not None:
        return value
    if len(text.split()) > 8:
        return None  # a long explanation is not read as an answer, even with one number
    found = {number(m.group(0)) for m in re.finditer(NUM, text)}
    found.discard(None)
    return found.pop() if len(found) == 1 else None


def lista(response):
    text = clean(response)
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-•])\s*", "", line) for line in text.splitlines()]
    text = ", ".join(line for line in lines if line.strip())
    text = re.sub(r"\s+(?:e|and)\s+(?=[^,;>]*$)", ", ", norm(text))
    text = text.strip().strip("[](){}")
    parts = [norm(p).strip(" '\"[](){}") for p in re.split(r"[,;>]", text)]
    return tuple(p for p in parts if p)


def faixa(response):
    text = norm(clean(response))
    text = re.sub(r"^(?:entre|de|da faixa de|na faixa de|faixa)\s+", "", text)
    hit = re.fullmatch(rf"({NUM})\s*(?:a|-|ate|e)\s*({NUM})", text)
    if not hit:
        return None
    values = (number(hit.group(1)), number(hit.group(2)))
    return None if None in values else values


TREND = {"sobe": "sobe", "subir": "sobe", "subiu": "sobe", "sobem": "sobe", "aumenta": "sobe",
         "cai": "cai", "cair": "cai", "caiu": "cai", "caem": "cai", "diminui": "cai",
         "nao muda": "nao muda", "nao mudar": "nao muda", "nao mudou": "nao muda",
         "permanece": "nao muda", "se mantem": "nao muda", "estavel": "nao muda"}


def exact21(response, fmt):
    s = norm(clean(response))
    if fmt in ("número inteiro", "ano", "opção"):
        return number21(response)
    if fmt == "sim/não":
        first = re.split(r"[\s,.;:!]", s, maxsplit=1)[0]
        return {"yes": "sim", "no": "nao"}.get(first, first)
    if fmt == "lista":
        return lista(response)
    if fmt == "faixa":
        return faixa(response)
    if fmt in ("sobe/cai", "sobe/cai/não muda"):
        return TREND.get(s, s)
    return s


def grade(label, response):
    if not isinstance(response, str) or not response.strip():
        return False, "empty"
    if label["correcao"] == "tolerância":
        if label["valor"] is None:
            return norm(clean(response)).startswith("nao ha"), "not_applicable"
        predicted = number21(response)
        if predicted is None:
            return False, "invalid_number"
        target = Decimal(str(label["valor"]))
        tolerance = Decimal(str(label["tol_segura"]))
        return abs(predicted - target) <= abs(target) * tolerance, "numeric"
    target = exact21(label["resposta"], label["formato"])
    if target is None:
        raise ValueError(f"Invalid answer key for {label['id']}")
    candidate = exact21(response, label["formato"])
    return candidate == target, "exact" if candidate is not None else "invalid_format"
