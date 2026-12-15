"""Build the public tables from validated aggregates. No GPU or network required."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/published"
T = OUT / "training"
I = OUT / "inference"
INF = ROOT / "inference"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent evidence: {label}")


def inference():
    catalog = read(INF / "catalog.json")
    plan = {m["slug"]: m for m in read(INF / "manifests/v21/plan.snapshot.json")["models"]}
    require(
        len(plan) == len(catalog) == 37 and set(plan) == {c["slug"] for c in catalog}, "catalog"
    )
    store = I / "validated_runs"
    require({d.name for d in store.iterdir() if d.is_dir()} <= set(plan), "unknown model")
    rows = []
    for item in catalog:
        slug = item["slug"]
        model = plan[slug]
        name = item["model"]
        folder = store / slug
        require(item["repo_id"] == model["repo_id"], slug)
        row = [name, "Adiado" if model.get("deferred") else "Sem validação"]
        if folder.exists():
            file = folder / "validated/metrics.json"
            marker = read(folder / "validated/complete.json")
            info, run = read(file), read(folder / "run.json")
            spec = run["scientific"]
            digest = hashlib.sha256(
                json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            require(marker["metrics_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest(), slug)
            require(marker["slug"] == slug == info["slug"], slug)
            require(info["protocol_digest"] == run["protocol_digest"] == digest, slug)
            require(info["revision"] == spec["revision"] == model["revision"], slug)
            require(info["repo_id"] == spec["repo_id"] == item["repo_id"], slug)
            require(spec["prompt"]["version"] == "v21" and info["n"] == 58607, slug)
            s = info["scorers"]["graficos-v2-pt-v21"]
            old = info["scorers"]["graficos-v2-pt-v1"]["overall"]
            overall, pair = s["overall"], s["contrastive"]
            for metric, n in [(overall, 58607), (old, 58607), (pair, 2500)]:
                require(
                    metric["n"] == n
                    and 0 <= metric["correct"] <= n
                    and abs(metric["correct"] / n - metric["accuracy"]) < 1e-10,
                    slug,
                )
            row = [
                name,
                "Validado",
                overall["correct"],
                overall["n"],
                overall["accuracy"],
                pair["correct"],
                pair["n"],
                pair["accuracy"],
                old["accuracy"],
                *s["bootstrap"]["overall_ci95"],
                info["outputs"]["output_tokens_mean"],
                spec["engine"],
                ", ".join(spec["gpu_class"]),
            ]
        rows.append(row + [None] * (14 - len(row)) + [slug, item["repo_id"], model["revision"]])
    return sorted(rows, key=lambda r: (r[4] is None, -(r[4] or 0)))


def training():
    meta = read(T / "resumo.json")
    old = {
        (m["model"], m["arm"]): m["after"]["correct"]
        for m in read(OUT / "summary.json")["pilot_results"]
        if m["after"]
    }
    with (T / "acertos_por_grupo.csv").open(encoding="utf-8-sig") as stream:
        groups = list(csv.DictReader(stream))
    rows, epochs = [], []
    for key, hits in meta["correct"].items():
        base, arm = key.split("_", 1)
        model = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2-VL-2B"}[base]
        visual = {
            "clip_single": "CLIP único",
            "clip_double": "CLIP duplicado",
            "clip_dino": "CLIP + DINOv3",
        }[arm]
        for kind in ("tipo", "nivel"):
            subset = [r for r in groups if r["agrupamento"] == kind]
            require(
                sum(int(r[key]) for r in subset) == hits
                and sum(int(r["n"]) for r in subset) == meta["questions"] == 3173,
                key,
            )
        folder = T / "history" / f"{base}-{arm}"
        history, best = read(folder / "history.json"), read(folder / "best.json")
        steps = [e for e in history if e["epoch"]]
        require(
            [(e["stage"], e["epoch"]) for e in steps]
            == [(i, j) for i in (1, 2) for j in (1, 2, 3)],
            key,
        )
        require(
            max(e["development"]["accuracy"] for e in steps[3:])
            == steps[2 + best["epoch"]]["development"]["accuracy"]
            == best["score"][0],
            key,
        )
        prior = old.get((model, arm))
        rows.append(
            [
                model,
                visual,
                3173,
                prior,
                prior / 3173 if prior is not None else None,
                hits,
                hits / 3173,
                100 * (hits - prior) / 3173 if prior is not None else None,
                best["epoch"],
                best["score"][0],
                sum(e["train_seconds"] for e in steps) / 3600,
                max(e["peak_gpu_bytes"] for e in steps) / 2**30,
                steps[0]["trainable_parameters"],
                steps[-1]["trainable_parameters"],
            ]
        )
        for e in history:
            dev = e.get("development") or {}
            epochs.append(
                [
                    model,
                    visual,
                    e["stage"],
                    e["epoch"],
                    e.get("train_loss"),
                    dev.get("loss"),
                    dev.get("accuracy"),
                    e.get("updates"),
                    e.get("train_seconds"),
                    e["peak_gpu_bytes"] / 2**30 if e.get("peak_gpu_bytes") else None,
                ]
            )
    require(len(rows) == 6, "training arms")
    return rows, epochs


def tables():
    train, epochs = training()
    return [
        (
            T / "protocolos.csv",
            "Modelo|Visão|Perguntas|Acertos proj.|Só projetores|Acertos E2|Duas etapas|Δ (p.p.)|Época|Acurácia dev.|Horas|Pico GiB|Parâmetros E1|Parâmetros E2",
            train,
        ),
        (
            T / "epocas.csv",
            "Modelo|Visão|Etapa|Época|Loss treino|Loss dev.|Acurácia dev.|Atualizações|Segundos|Pico GiB",
            epochs,
        ),
        (
            I / "modelos.csv",
            "Modelo|Estado|Acertos|Perguntas|V2.1|Pares certos|Pares|A/B|Corretor V2|IC 95% inf.|IC 95% sup.|Tokens médios|Motor|GPU|ID|Repositório|Revisão",
            inference(),
        ),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, headers, rows in tables():
        records = [headers.split("|"), *rows]
        if args.check:
            with path.open(encoding="utf-8", newline="") as f:
                require(
                    list(csv.reader(f))
                    == [["" if x is None else str(x) for x in row] for row in records],
                    path,
                )
        else:
            with path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(records)
        print(path.name, len(rows))
