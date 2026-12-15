"""Prompt versions. V2.0 is the frozen production prompt; V2.1 only clarifies three formats."""
import hashlib
import json

PROMPT = "{question}\nResponda diretamente em português. Formato da resposta: {fmt}."

# V2.1 keeps the question and the instruction skeleton. Only formats whose bare name does not
# say how to write the answer get an explicit description. Filled from the gold-answer audit.
FORMATS_V21 = {
    # Gold: "Música, Computação, História" (836 questions).
    "lista": "lista de nomes separados por vírgula, na ordem pedida",
    # Gold: "200 a 250" (693 questions).
    "faixa": "faixa no formato X a Y",
    # Gold: one of the values quoted in the question, e.g. "−0,5" (644 questions).
    "opção": "apenas um dos valores citados na pergunta",
}


def v20(row):
    return PROMPT.format(question=row["pergunta"], fmt=row["formato"])


def v21(row):
    return PROMPT.format(question=row["pergunta"], fmt=FORMATS_V21.get(row["formato"], row["formato"]))


VERSIONS = {"v20": v20, "v21": v21}


def describe(version):
    if version not in VERSIONS:
        raise ValueError(f"Unknown prompt version {version}")
    spec = {"version": version, "template": PROMPT,
            "formats": FORMATS_V21 if version == "v21" else {}}
    spec["sha256"] = hashlib.sha256(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return spec
