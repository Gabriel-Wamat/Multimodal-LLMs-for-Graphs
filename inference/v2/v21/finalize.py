"""Score completed V2.1 runs and refresh the four-model milestone reports (CPU only).

The answer key is read here and never by the inference processes. The frozen V2 scorer
(``graficos-v2-pt-v1``) is always reported; the format-tolerant V2.1 scorer is reported
alongside it when ``v2/v21/scorer.py`` is present.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from .produce import CAMPAIGN, EXPECTED_N, atomic_json, read_jsonl
from .engine import file_sha

TARGETS = (*range(4, 37, 4), 37)


def labels_for(root):
    manifest = json.loads((root / "data/manifest.json").read_text())
    path = root / "data/evaluation/answers.jsonl"
    if file_sha(path) != manifest["files"]["evaluation/answers.jsonl"]:
        raise RuntimeError("The frozen answer key changed")
    labels = {r["id"]: r for r in read_jsonl(path)}
    if len(labels) != EXPECTED_N:
        raise RuntimeError("Answer key size differs")
    return labels


def scorers():
    from v2 import storage
    found = {storage.SCORER: storage.grade}
    try:
        from . import scorer
        found[scorer.SCORER] = scorer.grade
    except ImportError:
        pass
    return found


def score(root, campaign, slug, labels):
    from v2 import storage
    home = root / "runs" / campaign / slug
    production = home / "production"
    marker = json.loads((production / "complete.json").read_text())
    journal = production / "predictions.jsonl"
    if file_sha(journal) != marker["predictions_sha256"]:
        raise RuntimeError(f"{slug}: journal differs from its completion marker")
    preds = read_jsonl(journal)
    ids = [p["id"] for p in preds]
    if len(ids) != EXPECTED_N or set(ids) != set(labels):
        raise RuntimeError(f"{slug}: journal does not hold every question exactly once")
    if {p["protocol_digest"] for p in preds} != {marker["protocol_digest"]}:
        raise RuntimeError(f"{slug}: mixed protocols in one journal")
    run = json.loads((production / "run.json").read_text())
    metrics = {}
    scored = {}
    for name, grade in scorers().items():
        rows = []
        for p in preds:
            label = labels[p["id"]]
            if label["grafico"] != p["grafico"]:
                raise RuntimeError(f"{slug}: chart mismatch at {p['id']}")
            correct, reason = grade(label, p["response"])
            rows.append({"id": p["id"], "grafico": label["grafico"], "par": label["par"],
                         "pergunta_do_par": label["pergunta_do_par"], "tipo": label["tipo"],
                         "faixa": label["faixa"], "nivel": label["nivel"], "formato": label["formato"],
                         "score_reason": reason, "correct": bool(correct)})
        summary = storage.summaries(rows, 2000)
        summary["scorer"] = name
        metrics[name] = summary
        scored[name] = {r["id"]: [r["correct"], r["score_reason"]] for r in rows}
    out = home / "validated"
    out.mkdir(parents=True, exist_ok=True)
    stats = [p for p in preds]
    timing = {"output_tokens_mean": sum(p["output_tokens"] for p in stats) / len(stats),
              "stop_eos_share": sum(p["stop_reason"] == "eos" for p in stats) / len(stats),
              "input_tokens_max": max(p["input_tokens"] for p in stats)}
    atomic_json(out / "metrics.json", {"slug": slug, "repo_id": run["scientific"]["repo_id"],
                                       "revision": run["scientific"]["revision"],
                                       "protocol_digest": marker["protocol_digest"], "n": len(preds),
                                       "scorers": metrics, "outputs": timing})
    with (out / "scores.jsonl.tmp").open("w", encoding="utf-8") as stream:
        for p in preds:
            stream.write(json.dumps({"id": p["id"], **{k: v[p["id"]] for k, v in scored.items()}},
                                    ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(out / "scores.jsonl.tmp", out / "scores.jsonl")
    atomic_json(out / "complete.json", {"slug": slug, "validated_unix_s": time.time(),
                                        "predictions_sha256": marker["predictions_sha256"],
                                        "metrics_sha256": file_sha(out / "metrics.json"),
                                        "scores_sha256": file_sha(out / "scores.jsonl")})
    return metrics


def pct(x):
    return f"{100 * x:.2f}%".replace(".", ",")


def milestones(root, campaign, catalog):
    names = {r["slug"]: r["model"] for r in catalog}
    done = []
    for marker in (root / "runs" / campaign).glob("*/validated/complete.json"):
        info = json.loads(marker.read_text())
        done.append((info["validated_unix_s"], info["slug"]))
    done.sort()
    order = [s for _, s in done]
    base = root / "reports" / "v21"
    base.mkdir(parents=True, exist_ok=True)
    fresh = []
    for count in TARGETS:
        if count > len(order):
            break
        path = base / f"marco-{count:02d}.md"
        if path.exists():
            continue
        lines = [f"# Inferência V2.1 · {count} de 37 modelos completos", "",
                 "| # | Modelo | Acurácia (corretor V2) | Acurácia (corretor V2.1) | Pares A/B | Saída média (tokens) |",
                 "|---:|---|---:|---:|---:|---:|"]
        for i, slug in enumerate(order[:count], 1):
            m = json.loads((root / "runs" / campaign / slug / "validated/metrics.json").read_text())
            s = m["scorers"]
            v1 = s.get("graficos-v2-pt-v1", {})
            v21 = next((v for k, v in s.items() if k != "graficos-v2-pt-v1"), None)
            lines.append(f"| {i} | {names.get(slug, slug)} | {pct(v1['overall']['accuracy'])} | "
                         f"{pct(v21['overall']['accuracy']) if v21 else '—'} | "
                         f"{v1['contrastive']['correct']}/{v1['contrastive']['n']} | "
                         f"{m['outputs']['output_tokens_mean']:.1f} |")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        fresh.append(count)
    atomic_json(base / "estado.json", {"order": order, "count": len(order), "new_milestones": fresh,
                                       "updated_unix_s": time.time()})
    return order, fresh


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--campaign", default=CAMPAIGN)
    p.add_argument("--slug", action="append")
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args(argv)
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    catalog = json.loads((root / "data/catalog.json").read_text())
    slugs = a.slug or sorted(d.parent.parent.name for d in (root / "runs" / a.campaign).glob("*/production/complete.json"))
    labels = None
    for slug in slugs:
        home = root / "runs" / a.campaign / slug
        if (home / "validated/complete.json").exists() and not a.rescore:
            continue
        labels = labels or labels_for(root)
        metrics = score(root, a.campaign, slug, labels)
        print(json.dumps({"slug": slug, **{k: v["overall"] for k, v in metrics.items()}}), flush=True)
    order, fresh = milestones(root, a.campaign, catalog)
    print(json.dumps({"validated": len(order), "new_milestones": fresh}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
