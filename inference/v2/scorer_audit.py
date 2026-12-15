"""Audit the frozen Portuguese scorer against the original V2 labels, paired CSVs and real smoke journals."""
import argparse
from collections import Counter,defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
from zipfile import ZipFile

from .data import file_hash,read_jsonl,ZIP_HASH
from .models import atomic_json,require_cpu_job
from .milestones import write_md
from .storage import grade,number,SCORER

PREFIX="Dataset_Graficos_v2/"
PILOTS=("qwen3-5-0-8b","llava-ov-0-5b")


def independent_numeric(text):
    # The answer key is written in Brazilian Portuguese. A full stop groups thousands.
    s=text.strip().replace("−","-")
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:\.\d{3})+)(?:,\d+)?",s):return None
    return Decimal(s.replace(".","").replace(",","."))


def selected_pairs(by_pair):
    grouped=defaultdict(list)
    for pair,labs in by_pair.items():grouped[(labs[0]["tipo"],labs[0]["faixa"])].append(pair)
    if len(grouped)!=36:raise ValueError("Unexpected strata")
    return sorted(min(ps,key=lambda p:hashlib.sha256(f"scorer-audit-v1:{p}".encode()).digest()) for ps in grouped.values())


def csv_count(qid,fields,data):
    if qid in {"BAR-N1-4","PIZ-N1-4","HIS-N1-3","DIS-N1-1","BAG-N1-4","BEM-N1-4","MCA-N1-3","RAD-N1-3"}:
        return len(data)
    if qid in {"LIN-N1-4","BAG-N1-3","BEM-N1-3","ARE-N1-3","MCA-N1-4","RAD-N1-4"}:
        return len(fields)-1
    if qid in {"BOX-N1-4","DGR-N1-1"}:return len({r["grupo"] for r in data})
    return None


def sample_csv(z,by_pair):
    sample=[]
    for pair in selected_pairs(by_pair):
        for side in ("A","B"):
            labels=[r for r in by_pair[pair] if r["lado"]==side]
            name=labels[0]["grafico"]
            content=z.read(PREFIX+"dados/"+name+".csv")
            reader=csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
            rows=list(reader)
            checks=[]
            for r in labels:
                count=csv_count(r["pergunta_id"],reader.fieldnames,rows)
                if count is not None:checks.append(dict(id=r["id"],count=count,expected=r["resposta"],matches=independent_numeric(r["resposta"])==count))
            if not checks:raise ValueError("No independent CSV count in "+name)
            sample.append(dict(pair=pair,side=side,chart=name,chart_type=labels[0]["tipo"],difficulty=labels[0]["faixa"],
                               csv_sha256=hashlib.sha256(content).hexdigest(),checks=checks))
    return sample


def pair_audit(z,by_pair):
    official=json.loads(z.read(PREFIX+"checagem.json"))["pares"]
    counts=Counter()
    bad=[]
    for pair,rows in by_pair.items():
        designated=sorted((r for r in rows if r["pergunta_do_par"]),key=lambda r:r["lado"])
        if (len(designated)!=2 or [r["lado"] for r in designated]!=["A","B"] or
                len({r["grafico"][:-1] for r in rows})!=1 or
                any(r["grafico"].split("-")[-1]!=r["lado"] or int(r["grafico"].split("-")[1])!=pair for r in rows)):
            bad.append(pair);continue
        a,b=designated
        if (a["pergunta"]!=b["pergunta"] or a["pergunta_id"]!=b["pergunta_id"] or
                a["resposta"]==b["resposta"] or grade(a,b["resposta"])[0] or grade(b,a["resposta"])[0]):
            bad.append(pair)
        counts[a["resposta"]]+=1
    return dict(n=len(by_pair),designated_questions=sum(bool(r["pergunta_do_par"]) for g in by_pair.values() for r in g),
                problems=bad,side_a=dict(counts),official_matches=(official['conferidos']==len(by_pair) and official['n_problemas']==len(bad) and official['resposta_A']==dict(counts)))


def oracle(labels):
    by_format=defaultdict(Counter)
    separators=Counter()
    errors=[]
    boundary=Counter()
    for r in labels.values():
        ok,rule=grade(r,r["resposta"])
        fmt=r["formato"]
        by_format[fmt]["n"]+=1;by_format[fmt]["passed"]+=int(ok)
        if not ok:errors.append(r["id"])
        if r["correcao"]!="tolerância" or r["valor"] is None:continue
        expected=independent_numeric(r["resposta"])
        if expected is None or expected!=number(r["resposta"]):
            errors.append("locale:"+r["id"])
        s=r["resposta"]
        separators["both" if "." in s and "," in s else "grouping_dot" if "." in s else "decimal_comma" if "," in s else "integer"]+=1
        if re.fullmatch(r"[+-]?\d{1,3}\.\d{3}",s):separators["single_group_potentially_ambiguous_across_locales"]+=1
        ref,tol=Decimal(str(r["valor"])),Decimal(str(r["tol_segura"]))
        for sign in (-1,1):
            limit=ref+sign*abs(ref)*tol
            tiny=Decimal(1).scaleb(min(limit.as_tuple().exponent,-8)-1)
            def pt(value):return format(value,"f").replace(".",",")
            boundary["inclusive"]+=1;boundary["inclusive_pass"]+=int(grade(r,pt(limit))[0])
            boundary["outside"]+=1;boundary["outside_rejected"]+=int(not grade(r,pt(limit+sign*tiny))[0])
    return dict(n=len(labels),passed=sum(x['passed'] for x in by_format.values()),by_format=dict(by_format),
                errors=errors,numeric_categories=dict(separators),boundaries=dict(boundary))


def parser_probes():
    tests=[]
    def probe(fmt,expected,response,reason):
        r=dict(id="probe",formato=fmt,correcao="exata",resposta=expected)
        accepted,rule=grade(r,response)
        tests.append(dict(format=fmt,key=expected,answer=response,accepted=accepted,rule=rule,scope=reason))
    for a,b in [("73.870","73870"),("0,9","0.9"),("−0,9","-0,9"),("1.234,5","1234,5"),
                ("1.234","1,234"),("12","12%")]:
        probe("opção",a,b,"locale_or_unit")
    for s in ["Alfa, Beta, Gama","Alfa; Beta; Gama","Alfa > Beta > Gama","Beta, Alfa, Gama","Alfa\nBeta\nGama","1. Alfa\n2. Beta\n3. Gama"]:
        probe("lista","Alfa, Beta, Gama",s,"ordered_list")
    for s in ["200–250","200-250","200 a 250"]:
        probe("faixa","200 a 250",s,"range")
    return tests


def journal(root,slug,labels):
    p=root/"runs/apuana-pilot-01"/slug/"smoke"
    marker=json.loads((p/"complete.json").read_text())
    meta=json.loads((p/"run.json").read_text())
    mpath=p/"metrics.json"
    path=p/"predictions.jsonl"
    if (marker["sha256"]!=file_hash(path) or marker["metrics_sha256"]!=file_hash(mpath) or
            meta["run_digest"]!=marker["run_digest"] or meta["mode"]!="smoke"):
        raise ValueError("Damaged smoke journal for "+slug)
    rows=list(read_jsonl(path))
    ids={r["id"] for r in read_jsonl(root/"data/smoke.jsonl")}
    if (len(rows)!=len(ids) or {r["id"] for r in rows}!=ids or
            meta["items_sha256"]!=file_hash(root/"data/smoke.jsonl")):raise ValueError("Different smoke sample")
    results=[]
    for r in rows:
        if r["status"]!="ok" or r["run_digest"]!=marker["run_digest"]:raise ValueError("Unexpected journal record")
        label=labels[r["id"]]
        ok,rule=grade(label,r["response"]);notes=[]
        if "%" in r["response"]:notes.append("percent_symbol")
        if "\n" in r["response"].strip():notes.append("multiline")
        if len(r["response"].split())>5:notes.append("extended_text")
        results.append(dict(id=r["id"],format=label["formato"],response=r["response"],key=label["resposta"],
                            chart=label["grafico"],correct=ok,reason=rule,format_flags=notes))
    return dict(slug=slug,revision=rows[0]["revision"],scorer=SCORER,n=len(rows),correct=sum(r["correct"] for r in results),
                source=str(path.relative_to(root)),sha256=file_hash(path),rule_frequency=dict(Counter(r["reason"] for r in results)),
                format_flags=dict(Counter(f for r in results for f in r["format_flags"])),records=results)


def audit(root,zip_path):
    if file_hash(zip_path)!=ZIP_HASH:raise ValueError("Different ZIP")
    ds=json.loads((root/"data/manifest.json").read_text())
    path=root/"data/evaluation/answers.jsonl"
    if ds["dataset_sha256"]!=ZIP_HASH or file_hash(path)!=ds["files"]["evaluation/answers.jsonl"]:
        raise ValueError("Prepared labels differ from frozen manifest")
    with ZipFile(zip_path) as z:
        with z.open(PREFIX+"gabarito.jsonl") as f:labels={r["id"]:r for r in map(json.loads,f)}
        if len(labels)!=58607:raise ValueError("Incomplete key")
        seen=set()
        for r in read_jsonl(path):
            if r["id"] in seen or labels.get(r["id"])!=r:raise ValueError("Prepared key differs from ZIP")
            seen.add(r["id"])
        if seen!=labels.keys():raise ValueError("Incomplete prepared key")
        by_pair=defaultdict(list)
        for r in labels.values():by_pair[r["par"]].append(r)
        pair=pair_audit(z,by_pair)
        sample=sample_csv(z,by_pair)
    report=dict(zip_sha256=ZIP_HASH,scorer=SCORER,scorer_source_sha256=file_hash(Path(__file__).with_name("storage.py")),
                job=os.environ["SLURM_JOB_ID"],node=socket.gethostname(),prepared_rows_equal_original=len(seen),
                oracle=oracle(labels),pairs=pair,csv_sample=sample,parser_probes=parser_probes(),
                smokes=[journal(root,m,labels) for m in PILOTS])
    nums=report["oracle"]["boundaries"];checks=[c for s in sample for c in s["checks"]]
    passed=(not report["oracle"]["errors"] and report["oracle"]["passed"]==58607 and
            nums["inclusive"]==nums["inclusive_pass"] and nums["outside"]==nums["outside_rejected"] and
            pair["n"]==2500 and pair["designated_questions"]==5000 and pair["official_matches"] and not pair["problems"] and
            len(sample)==72 and all(c["matches"] for c in checks))
    report["passed"]=passed
    atomic_json(root/"reports/scorer-audit.json",report)
    lines=["# Auditoria do corretor do Dataset V2","",
        f"Job CPU {report['job']} em {report['node']}. Corretor `{SCORER}`. A auditoria conferiu as 58.607 linhas da chave preparada com o gabarito do ZIP.",
        "",f"O próprio gabarito recebeu {report['oracle']['passed']:,} acertos em 58.607 perguntas.".replace(",","."),"",
        "| Formato | Gabaritos aceitos | Total |","|---|---:|---:|"]
    for fmt,x in report["oracle"]["by_format"].items():lines.append(f"| {fmt} | {x['passed']} | {x['n']} |")
    lines+=["",f"As duas fronteiras inclusivas de tolerância passaram em {nums['inclusive_pass']}/{nums['inclusive']} testes. O corretor rejeitou {nums['outside_rejected']}/{nums['outside']} respostas imediatamente fora delas.","",
        f"Os {pair['n']} pares cobriram {pair['designated_questions']} perguntas designadas. A auditoria encontrou {len(pair['problems'])} inconsistências e comparou as respostas A com a contagem publicada no ZIP.","",
        f"Em 36 estratos de tipo × dificuldade, uma seleção por hash extraiu 72 CSVs originais dos dois lados. A recontagem independente de pontos, séries, grupos, categorias e outras dimensões coincidiu em {sum(c['matches'] for c in checks)}/{len(checks)} perguntas.","",
        "| Smoke | Acertos | Perguntas |","|---|---:|---:|"]
    for m in report["smokes"]:lines.append(f"| {m['slug']} | {m['correct']} | {m['n']} |")
    lines+=["","Os números acima descrevem os mesmos 24 itens de um único par. O JSON inclui cada resposta bruta, a decisão e a regra aplicada.","",
      "O ponto em `1.234` indica o milhar em pt-BR. A vírgula em `1,234` indica decimal. Um sufixo percentual, texto explicativo e uma lista enumerada em múltiplas linhas podem transmitir conteúdo correto e ser rejeitados pelo formato estrito. Para listas, o protocolo aceita itens na ordem solicitada separados por vírgula, ponto e vírgula ou `>`. Os testes também registram o tratamento de intervalos e do sinal de menos Unicode.","",
      "A definição do corretor foi mantida para os dois modelos. Os IDs e o SHA-256 do ZIP e dos journals constam no relatório JSON.",""]
    write_md(root/"reports/scorer-audit.md","\n".join(lines))
    if not passed:raise ValueError("Source, parsing or pair audit failed; examine scorer-audit.json")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--zip",type=Path)
    a=p.parse_args();require_cpu_job()
    root=a.root.resolve()
    result=audit(root,a.zip or root/"inputs/Dataset_Graficos_v2.zip")
    print(json.dumps({"passed":result["passed"],"oracle":result["oracle"]["passed"],"job":result["job"]}))
