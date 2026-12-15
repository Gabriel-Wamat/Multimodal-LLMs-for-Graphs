# Compara um dataset gerado com o do artigo (somas.json).
#   python verificar.py --saida dataset
# Dados e gabarito: têm de ser iguais. Imagens: só são idênticas com as mesmas fontes e a mesma versão do matplotlib.
import argparse
import hashlib
import json
from pathlib import Path


def soma_pasta(pasta, padrao):
    h = hashlib.sha256()
    arqs = sorted(Path(pasta).glob(padrao), key=lambda p: p.name)
    for p in arqs:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return {"arquivos": len(arqs), "sha256": h.hexdigest()}


def somas(pasta):
    pasta = Path(pasta)
    return {"gabarito": {"arquivos": 1, "sha256": hashlib.sha256((pasta / "gabarito.jsonl").read_bytes()).hexdigest()},
            "dados": soma_pasta(pasta / "dados", "*.csv"), "imagens": soma_pasta(pasta / "graficos", "*.png")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    a = ap.parse_args()
    ref = json.loads((Path(__file__).resolve().parent / "somas.json").read_text(encoding="utf-8"))
    for nome, s in somas(a.saida).items():
        print(f"{nome}: {s['arquivos']} arquivo(s), {'igual ao do artigo' if s == ref[nome] else 'DIFERENTE'}")
