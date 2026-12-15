# Gera os gráficos da v2 em pares contrastivos: cada par tem dois gêmeos (A e B) iguais a menos de uma mudança mínima
# que inverte a resposta da pergunta do par. O plano dos 50 mil pares é fixo (base.plano); dá para gerar qualquer trecho.
#
# Saída (na pasta --saida):
#   graficos/<id>.png      imagem de cada gêmeo (ex.: BAR-00012-A.png)
#   dados/<id>.csv         dados do gêmeo (o gabarito sai só daqui)
#   gabarito/parte_*.jsonl uma linha por pergunta, escrita por trecho (permite retomar)
#   gabarito.jsonl e gabarito.csv  tudo unido no fim (e gabarito.parquet, se o pyarrow estiver instalado)
#   perguntas.jsonl        só o que o modelo pode ver: id, gráfico, pergunta e formato da resposta
#
# Uso:
#   python gerar_v2.py --saida dataset --pares 2500 --processos 8       # o dataset do artigo: 5.000 gráficos (~300 MB)
#   python gerar_v2.py --saida maior --pares 50000 --processos 16       # até 100 mil gráficos (~6 GB), mesmo plano
#   python gerar_v2.py --saida piloto --pares 600                       # piloto: os 600 primeiros pares (1.200 gráficos)
#   python gerar_v2.py --saida teste --pares 24 --sem-imagens           # só o gabarito, para testar rápido
import argparse
import csv
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import base
from base import CATALOGO, PERGUNTA_DO_PAR, PISO, FAIXAS, Rejeita, estilo, item, plano, salvar
import t_categorias
import t_tempo
import t_pontos
import t_distrib
import t_matrizes

TIPOS_MOD = {"BAR": t_categorias.BAR(), "PIZ": t_categorias.PIZ(), "RAD": t_categorias.RAD(),
             "LIN": t_tempo.LIN(), "ARE": t_tempo.ARE(), "DIS": t_pontos.DIS(), "DGR": t_pontos.DGR(),
             "HIS": t_distrib.HIS(), "BOX": t_distrib.BOX(),
             "BAG": t_matrizes.BAG(), "BEM": t_matrizes.BEM(), "MCA": t_matrizes.MCA()}
COMPARACAO = {"categoria", "ano", "faixa", "sim/não", "sobe/cai", "sobe/cai/não muda", "lista", "número inteiro", "opção"}
TENTATIVAS = 400


def validar(spec, QA, QB):
    """Regras que todo par precisa cumprir; se falhar, o par é sorteado de novo."""
    pid_par = PERGUNTA_DO_PAR[spec.tipo]
    ra = {q.pid: q for q in QA}
    rb = {q.pid: q for q in QB}
    base.exige(pid_par in ra and pid_par in rb, "sem pergunta do par")
    base.exige(str(ra[pid_par].resposta) != str(rb[pid_par].resposta), "o gêmeo não inverteu a resposta")
    lo, hi = FAIXAS[spec.faixa]
    for q in (ra[pid_par], rb[pid_par]):
        base.exige(q.margem is not None and lo * 0.97 <= q.margem <= hi * 1.03, "pergunta do par fora da faixa")
    piso = 0.9 * min(PISO, lo)            # na faixa difícil a diferença decisiva pode ser de 1%
    for q in QA + QB:
        if q.margem is not None:
            base.exige(q.margem >= piso, f"{q.pid}: diferença decisiva pequena demais")
        if isinstance(q.resposta, float):
            base.exige(math.isfinite(q.resposta) and q.resposta != 0, f"{q.pid}: número inválido")


def gerar_par(spec, saida=None, imagens=True):
    """Gera os dois gêmeos de um par. Devolve as linhas do gabarito."""
    T = TIPOS_MOD[spec.tipo]
    for tentativa in range(TENTATIVAS):
        r = spec.rng("dados", tentativa)
        try:
            DA = T.dados(r, spec)
            P = T.parametros(r, DA, spec)
            DB = T.gemeo(DA, P)
            QA, QB = T.perguntas(DA, P, spec), T.perguntas(DB, P, spec)
            validar(spec, QA, QB)
            break
        except Rejeita:
            continue
    else:
        raise RuntimeError(f"{spec.gid}: nenhum sorteio válido em {TENTATIVAS} tentativas")
    ext = np.concatenate([np.ravel(T.valores_eixo(DA)), np.ravel(T.valores_eixo(DB))])
    DA["ext"] = DB["ext"] = (float(ext.min()), float(ext.max()))
    pids = [p for p in CATALOGO if p.startswith(spec.tipo + "-")]
    red = dict(zip(pids, spec.rng("redacao").integers(3, size=len(pids))))
    linhas = []
    for lado, D, Qs in (("A", DA, QA), ("B", DB, QB)):
        gid = f"{spec.gid}-{lado}"
        if saida is not None:
            if imagens:
                salvar(T.desenhar(D, estilo(spec), spec), saida / "graficos" / f"{gid}.png")
            cab, rows = T.tabela(D)
            with open(saida / "dados" / f"{gid}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(cab)
                w.writerows(rows)
        linhas += [item(spec, lado, q, red[q.pid]) for q in Qs]
    return linhas


def trecho(args):
    """Gera um trecho de pares e grava a parte do gabarito (o arquivo só é gravado no fim: dá para retomar)."""
    ks, saida, imagens = args
    specs = plano(max(ks) + 1)
    parte = saida / "gabarito" / f"parte_{ks[0]:05d}_{ks[-1]:05d}.jsonl"
    if parte.exists():
        return len(ks), 0.0
    t0 = time.time()
    linhas, falhas = [], []
    for k in ks:
        if specs[k].tipo in TIPOS_MOD:
            try:
                linhas += gerar_par(specs[k], saida, imagens)
            except RuntimeError as e:                    # registra e segue: um par difícil não para a geração
                falhas.append(str(e))
    if falhas:
        (saida / "gabarito" / f"falhas_{ks[0]:05d}_{ks[-1]:05d}.txt").write_text("\n".join(falhas) + "\n",
                                                                                 encoding="utf-8")
    tmp = parte.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    tmp.replace(parte)
    return len(ks), time.time() - t0


def unir(saida):
    linhas = []
    for p in sorted((saida / "gabarito").glob("parte_*.jsonl")):
        linhas += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    linhas.sort(key=lambda l: (l["par"], l["lado"], l["pergunta_id"]))
    with open(saida / "gabarito.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    with open(saida / "perguntas.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for l in linhas:
            f.write(json.dumps({k: l[k] for k in ("id", "grafico", "pergunta", "formato")}, ensure_ascii=False) + "\n")
    import pandas as pd
    df = pd.DataFrame(linhas)
    df.to_csv(saida / "gabarito.csv", index=False, sep=";", encoding="utf-8-sig", lineterminator="\n")
    try:
        df.to_parquet(saida / "gabarito.parquet", index=False)
    except ImportError:
        pass
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--pares", type=int, default=50000, help="gera os pares 0 .. pares−1 do plano")
    ap.add_argument("--inicio", type=int, default=0)
    ap.add_argument("--processos", type=int, default=1)
    ap.add_argument("--trecho", type=int, default=60, help="pares por arquivo de gabarito")
    ap.add_argument("--sem-imagens", action="store_true")
    a = ap.parse_args()
    saida = Path(a.saida).resolve()
    for sub in ("graficos", "dados", "gabarito"):
        (saida / sub).mkdir(parents=True, exist_ok=True)
    ks = list(range(a.inicio, a.pares))
    trechos = [(ks[i:i + a.trecho], saida, not a.sem_imagens) for i in range(0, len(ks), a.trecho)]
    t0, feitos = time.time(), 0
    if a.processos > 1:
        with Pool(a.processos) as pool:
            for n, _ in pool.imap_unordered(trecho, trechos):
                feitos += n
                print(f"\r{feitos}/{len(ks)} pares · {time.time() - t0:.0f} s", end="", flush=True)
    else:
        for tr in trechos:
            n, _ = trecho(tr)
            feitos += n
            print(f"\r{feitos}/{len(ks)} pares · {time.time() - t0:.0f} s", end="", flush=True)
    df = unir(saida)
    print(f"\nok: {df['grafico'].nunique()} gráficos, {len(df)} perguntas em {saida} ({time.time() - t0:.0f} s)")
    falhas = [l for p in (saida / "gabarito").glob("falhas_*.txt") for l in p.read_text(encoding="utf-8").splitlines()]
    if falhas:
        print(f"{len(falhas)} pares sem sorteio válido (lista em gabarito/falhas_*.txt):", *falhas[:10], sep="\n  ")


if __name__ == "__main__":
    main()
