# Checagens de um conjunto gerado por gerar_v2.py. Grava checagem.md e checagem.json na pasta e sai com código 1 se
# houver falha grave (arquivo faltando, par que não inverte ou fora da faixa, recálculo diferente do gabarito).
#
#   python checar_v2.py --saida <pasta do conjunto> [--sem-imagens]
#
# O que confere:
#   1. arquivos: um CSV (e um PNG) por gráfico do gabarito;
#   2. pares: a pergunta do par existe nos dois gêmeos, a resposta muda e a diferença decisiva está na faixa;
#   3. equilíbrio: pares por tipo × faixa, densidade e estrutura; perguntas por tipo × nível;
#   4. respostas: parcela da resposta mais comum nas perguntas de resposta fechada (sim/não, sobe/cai, opção...);
#   5. cobertura: em quantos gráficos cada pergunta-modelo aparece (algumas são puladas quando ficariam ambíguas);
#   6. tolerância segura: distribuição por tipo;
#   7. recálculo independente, só a partir dos CSVs, das perguntas que não dependem de parâmetros.
import argparse
import collections
import json
import sys
from pathlib import Path

import pandas as pd

from base import FAIXAS
from catalogo_v2 import CATALOGO, PERGUNTA_DO_PAR

FECHADAS = {"sim/não", "sobe/cai", "sobe/cai/não muda", "opção"}


def recalcula(tipo, df):
    """Respostas calculadas só do CSV, sem o código do gerador."""
    out = {}
    if tipo == "BAR":
        v = df.set_index("categoria")["valor"].sort_values(ascending=False)
        out.update({"BAR-N1-2": v.index[0], "BAR-N1-3": v.index[-1], "BAR-N1-4": str(len(v)), "BAR-N2-4": v.index[1],
                    "BAR-N2-2": ", ".join(v.index[:3]), "BAR-N3-2": float(v.mean())})
    elif tipo == "PIZ":
        v = df.set_index("categoria")["percentual"].sort_values(ascending=False)
        out.update({"PIZ-N1-2": v.index[0], "PIZ-N1-3": v.index[-1], "PIZ-N1-4": str(len(v)),
                    "PIZ-N2-3": ", ".join(v.index[:3])})
    elif tipo == "LIN":
        out["LIN-N1-4"] = str(df.shape[1] - 1)
    elif tipo == "ARE":
        tot = df.drop(columns="ano").sum(axis=1)
        out.update({"ARE-N1-2": str(int(df["ano"][tot.idxmax()])), "ARE-N1-3": str(df.shape[1] - 1),
                    "ARE-N3-4": float(tot.mean())})
    elif tipo == "RAD":
        out.update({"RAD-N1-3": str(len(df)), "RAD-N1-4": str(df.shape[1] - 1)})
        if df.shape[1] > 2:
            out["RAD-N3-4"] = df.drop(columns="eixo").mean().idxmax()
    elif tipo == "DIS":
        out.update({"DIS-N1-1": str(len(df)), "DIS-N1-2": float(df["y"].max()), "DIS-N1-3": float(df["x"].min())})
    elif tipo == "DGR":
        out.update({"DGR-N1-1": str(df["grupo"].nunique()), "DGR-N1-2": df["grupo"][df["y"].idxmax()],
                    "DGR-N2-1": df.groupby("grupo")["x"].mean().idxmax()})
    elif tipo == "HIS":
        out.update({"HIS-N1-3": str(len(df)), "HIS-N3-1": float(df["frequencia"].sum()),
                    "HIS-N1-4": float(df["fim"][0] - df["inicio"][0])})
    elif tipo == "BOX":
        g = df.groupby("grupo", sort=False)["valor"]
        q = g.quantile([0.25, 0.75]).unstack()
        out.update({"BOX-N1-4": str(df["grupo"].nunique()), "BOX-N2-1": g.median().idxmax(),
                    "BOX-N2-2": (q[0.75] - q[0.25]).idxmax()})
    elif tipo == "BAG":
        m = df.set_index("categoria")
        out.update({"BAG-N1-3": str(m.shape[1]), "BAG-N1-4": str(len(m)), "BAG-N3-4": m.sum(axis=1).idxmax()})
    elif tipo == "BEM":
        t = df.set_index("categoria").sum(axis=1)
        out.update({"BEM-N1-2": t.idxmax(), "BEM-N1-3": str(df.shape[1] - 1), "BEM-N1-4": str(len(df)),
                    "BEM-N3-4": float(t.mean())})
    elif tipo == "MCA":
        m = df.set_index("linha")
        out.update({"MCA-N1-2": m.max(axis=1).idxmax(), "MCA-N1-3": str(len(m)), "MCA-N1-4": str(m.shape[1])})
        med = m.mean(axis=1).sort_values(ascending=False)
        if (med.iloc[0] - med.iloc[1]) / (m.values.max() - m.values.min()) >= 0.018:
            out["MCA-N3-3"] = med.index[0]
    return out


def confere(linha, esperado):
    if isinstance(esperado, float):
        v = linha["valor"]
        return v is not None and abs(v - esperado) <= 1e-6 * max(1.0, abs(esperado))
    return str(linha["resposta"]) == str(esperado)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sem-imagens", action="store_true")
    a = ap.parse_args()
    pasta = Path(a.saida)
    linhas = [json.loads(l) for l in (pasta / "gabarito.jsonl").read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(linhas)
    graves, rel = [], {}
    sigla = {v: k for k, v in __import__("catalogo_v2").TIPOS.items()}

    # 1. arquivos
    graf = sorted(df["grafico"].unique())
    falta_csv = [g for g in graf if not (pasta / "dados" / f"{g}.csv").exists()]
    falta_png = [] if a.sem_imagens else [g for g in graf if not (pasta / "graficos" / f"{g}.png").exists()]
    rel["arquivos"] = {"graficos": len(graf), "pares": int(df["par"].nunique()), "perguntas": len(df),
                       "csv_faltando": falta_csv[:20], "png_faltando": falta_png[:20]}
    if falta_csv or falta_png:
        graves.append(f"arquivos faltando: {len(falta_csv)} CSV, {len(falta_png)} PNG")

    # 2. pares
    pp = df[df["pergunta_do_par"]]
    problemas = []
    for par, g in pp.groupby("par"):
        lados = dict(zip(g["lado"], g["resposta"]))
        faixa = g["faixa"].iloc[0]
        lo, hi = FAIXAS[faixa]
        if set(lados) != {"A", "B"}:
            problemas.append((par, "falta um gêmeo"))
        elif lados["A"] == lados["B"]:
            problemas.append((par, "resposta não inverte"))
        if not all(lo * 0.97 <= m <= hi * 1.03 for m in g["margem"]):
            problemas.append((par, "diferença fora da faixa"))
    rel["pares"] = {"conferidos": int(pp["par"].nunique()), "problemas": problemas[:20], "n_problemas": len(problemas),
                    "resposta_A": pp[pp["lado"] == "A"]["resposta"].value_counts().to_dict()}
    if problemas:
        graves.append(f"{len(problemas)} pares com problema")

    # 3. equilíbrio
    um = df.drop_duplicates("par")
    rel["equilibrio"] = {
        "pares_tipo_faixa": um.groupby(["tipo", "faixa"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "pares_densidade": um["densidade"].value_counts().to_dict(),
        "pares_estrutura": um.groupby(["tipo", "estrutura"]).size().to_dict(),
        "perguntas_tipo_nivel": df.groupby(["tipo", "nivel"]).size().unstack(fill_value=0).to_dict(orient="index")}
    rel["equilibrio"]["pares_estrutura"] = {f"{k[0]} / {k[1]}": int(v) for k, v in rel["equilibrio"]["pares_estrutura"].items()}

    # 4. respostas fechadas
    fech = {}
    for pid, g in df[df["formato"].isin(FECHADAS)].groupby("pergunta_id"):
        vc = g["resposta"].value_counts(normalize=True)
        fech[pid] = {"mais_comum": vc.index[0], "parcela": round(float(vc.iloc[0]), 3), "n": len(g)}
    rel["respostas_fechadas"] = fech
    rel["nao_ha"] = {pid: round(float((g["resposta"] == "não há").mean()), 3)
                     for pid, g in df[df["formato"] == "número ou não há"].groupby("pergunta_id")}

    # 5. cobertura
    n_graf = df.groupby("tipo")["grafico"].nunique()
    cob = df.groupby(["tipo", "pergunta_id"])["grafico"].nunique()
    rel["cobertura"] = {pid: round(float(v / n_graf[t]), 3) for (t, pid), v in cob.items()}
    ausentes = [p for p in CATALOGO if p.split("-")[0] in {sigla[t] for t in df["tipo"].unique()} and p not in rel["cobertura"]]
    rel["perguntas_nunca_geradas"] = ausentes

    # 6. tolerância segura
    tol = df[df["tol_segura"].notna()]
    rel["tol_segura"] = {t: g["tol_segura"].value_counts(normalize=True).round(3).sort_index().to_dict()
                         for t, g in tol.groupby("tipo")}
    rel["tol_segura"] = {t: {str(k): v for k, v in d.items()} for t, d in rel["tol_segura"].items()}

    # 7. recálculo pelos CSVs
    dif, conf = [], 0
    por_graf = {g: sub for g, sub in df.groupby("grafico")}
    for g in graf:
        if g in falta_csv:
            continue
        tipo = g.split("-")[0]
        tab = pd.read_csv(pasta / "dados" / f"{g}.csv", keep_default_na=False)
        esperado = recalcula(tipo, tab)
        sub = por_graf[g].set_index("pergunta_id")
        for pid, e in esperado.items():
            if pid in sub.index:
                conf += 1
                if not confere(sub.loc[pid], e):
                    dif.append((g, pid, str(sub.loc[pid]["resposta"]), str(e)))
    rel["recalculo"] = {"conferidas": conf, "diferentes": len(dif), "exemplos": dif[:20]}
    if dif:
        graves.append(f"{len(dif)} respostas diferentes no recálculo pelos CSVs")

    rel["graves"] = graves
    (pasta / "checagem.json").write_text(json.dumps(rel, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # relatório legível
    L = [f"# Checagem do conjunto v2 ({pasta.name})", "",
         f"- {rel['arquivos']['graficos']} gráficos, {rel['arquivos']['pares']} pares, {rel['arquivos']['perguntas']} perguntas",
         f"- arquivos faltando: {len(falta_csv)} CSV, {len(falta_png)} PNG",
         f"- pares conferidos: {rel['pares']['conferidos']}; com problema: {len(problemas)}",
         f"- resposta da pergunta do par no gêmeo A: {rel['pares']['resposta_A']}",
         f"- recálculo pelos CSVs: {conf} respostas conferidas, {len(dif)} diferentes", "",
         "## Pares por tipo e faixa", "", "| tipo | fácil | média | difícil |", "|---|---|---|---|"]
    for t, d in rel["equilibrio"]["pares_tipo_faixa"].items():
        L.append(f"| {t} | {d.get('fácil', 0)} | {d.get('média', 0)} | {d.get('difícil', 0)} |")
    L += ["", "## Respostas fechadas: parcela da resposta mais comum (acima de 65% merece olhar)", ""]
    for pid, d in sorted(fech.items()):
        marca = " ⚠" if d["parcela"] > 0.65 else ""
        L.append(f"- {pid}: {d['mais_comum']} em {d['parcela']:.0%} de {d['n']}{marca}")
    L += ["", "## Perguntas-modelo que aparecem em menos de 60% dos gráficos do tipo", ""]
    L += [f"- {p}: {v:.0%}" for p, v in sorted(rel["cobertura"].items()) if v < 0.6] or ["- nenhuma"]
    if ausentes:
        L += ["", "## Perguntas-modelo nunca geradas", ""] + [f"- {p}" for p in ausentes]
    L += ["", "## Tolerância segura (parcela dos itens numéricos em cada valor)", ""]
    for t, d in rel["tol_segura"].items():
        L.append(f"- {t}: " + ", ".join(f"{float(k):.0%}: {v:.0%}" for k, v in d.items()))
    L += ["", "## Falhas graves", ""] + ([f"- {g}" for g in graves] or ["- nenhuma"])
    (pasta / "checagem.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    sys.exit(1 if graves else 0)


if __name__ == "__main__":
    main()
