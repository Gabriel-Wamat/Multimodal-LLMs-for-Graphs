"""Optional offline vLLM diagnostic against a committed HF batch-one reference.

Inventory without loading weights:
    python -m v2.backend_probe inspect
Diagnostic inside an allocated GPU job (the project root defaults to cwd):
    python -m v2.backend_probe run --model-id ORG/ID --reference REF_DIR --out NEW_DIR
"""
import argparse
from collections import defaultdict
from importlib import metadata
from importlib.util import find_spec
import json
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

from .adapters import PROMPT, rgb_image
from .calibration import scientific_source
from .models import atomic_json, lease, read
from .worker import digest, file_sha


def inventory():
    packages = {}
    for name in ("vllm", "transformers", "torch", "tokenizers", "Pillow"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.executable, "packages": packages,
            "vllm_module_present": find_spec("vllm") is not None,
            "production_approved": False}


def stratified_pairs(rows, seed):
    """Choose one common question on A/B per chart type/difficulty, independently of labels."""
    by_stratum = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in rows:
        by_stratum[(row["tipo"], row["faixa"])][row["par"]][row["pergunta"]][row["lado"]] = row
    selected = []
    for stratum in sorted(by_stratum):
        eligible = [(pair, question, sides) for pair, qs in by_stratum[stratum].items()
                    for question, sides in qs.items() if set(sides) == {"A", "B"}]
        if not eligible:
            raise ValueError(f"No common A/B question in stratum {stratum}")
        pair, question, sides = min(eligible, key=lambda q: digest([seed, stratum, q[0], q[1]]))
        selected.extend((sides["A"], sides["B"]))
    if not selected or len({r["id"] for r in selected}) != len(selected):
        raise ValueError("Invalid diagnostic sample")
    return selected


def reference_bundle(path, item_path, model_id):
    manifest, complete = read(path / "run.json"), read(path / "complete.json")
    scores = read(path / "metrics.json")
    committed = {key: value for key, value in manifest.items() if key not in ("run_digest", "protocol_digest")}
    if digest(committed) != manifest["run_digest"] or digest(manifest["protocol"]) != manifest["protocol_digest"]:
        raise ValueError("Invalid HF reference protocol manifest")
    if (manifest["mode"] != "benchmark" or manifest["batch_size"] != 1
            or manifest["protocol"]["model_id"] != model_id or manifest["protocol"]["backend"] != "transformers"
            or complete["run_digest"] != manifest["run_digest"] or scores["run_digest"] != complete["run_digest"]
            or scores["parity_passed"] is not True
            or file_sha(item_path) != manifest["items_sha256"]
            or file_sha(path / "predictions.jsonl") != complete["sha256"]
            or file_sha(path / "metrics.json") != complete["metrics_sha256"]):
        raise ValueError("Reference must be an intact successful HF batch-one benchmark on these public items")
    with (path / "predictions.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    refs = {r["id"]: r for r in records}
    if len(refs) != len(records) or len(refs) != complete["n"]:
        raise ValueError("Invalid reference ID coverage")
    for record in records:
        if record["run_digest"] != manifest["run_digest"] or record["status"] != "ok":
            raise ValueError("Foreign or unsuccessful reference record")
    return manifest, refs


def compare(row, ref, output):
    if len(output.outputs) != 1:
        raise ValueError("Expected exactly one generated sequence per input")
    seq = output.outputs[0]
    input_ids = list(output.prompt_token_ids) if output.prompt_token_ids is not None else None
    output_ids = list(seq.token_ids)
    return {"id": row["id"], "grafico": row["grafico"], "image_sha256": row["image_sha256"],
            "input_ids_hash": digest(input_ids) if input_ids is not None else None,
            "same_input_ids": input_ids is not None and digest(input_ids) == ref["input_ids_hash"],
            "same_output_ids": output_ids == ref["output_token_ids"],
            "same_decoded_text": seq.text == ref["response"], "output_token_ids": output_ids,
            "response": seq.text, "finish_reason": seq.finish_reason}


def run_child(args, report):
    import torch
    from .dispatch import require_allocation
    require_allocation(torch, gpu_count=1)
    from .offline import disable_downloads
    disable_downloads()
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    root = args.root.resolve()
    item_path = args.items or (root / "data/benchmark.jsonl")
    manifest, refs = reference_bundle(args.reference, item_path, args.model_id)
    protocol = manifest["protocol"]
    if (protocol.get("prompt") != PROMPT or protocol.get("adapter_sha256") != file_sha(scientific_source("adapters.py"))
            or protocol.get("generate") != "greedy"
            or protocol.get("enable_thinking") is not False):
        raise ValueError("HF reference uses another prompt or generation protocol")
    if protocol.get("cpu_offload_gib") or protocol.get("gpu_weight_gib"):
        raise ValueError("V2 does not run or calibrate CPU-offloaded model profiles")
    if args.model_id.lower() == "qwen/qwen-vl-chat" or args.model_id.lower().startswith("lmms-lab/llava-onevision-1.5-"):
        raise ValueError("This architecture requires custom vision or ChatML preprocessing; probe has no equivalent adapter")
    with item_path.open() as stream:
        pool = [json.loads(line) for line in stream]
    selected = stratified_pairs(pool, args.seed)
    config = {"backend": "vllm", "diagnostic_only": True, "production_approved": False,
              "model_id": args.model_id, "revision": protocol["revision"],
              "reference_run": manifest["run_digest"], "sample_seed": args.seed,
              "items_sha256": file_sha(item_path), "selected_ids": [row["id"] for row in selected],
              "strata": sorted({(r["tipo"], r["faixa"]) for r in selected}), "seed": protocol["seed"],
              "dtype_request": protocol["dtype"], "max_new_tokens": protocol["max_new_tokens"],
              "visible_gpu": torch.cuda.get_device_name(0), "warmup_requests": 1,
              "max_num_seqs": args.concurrency, "gpu_memory_utilization": args.gpu_memory_utilization,
              "prefix_cache": False, "multimodal_processor_cache_gb": 0,
              "vision_tensor_equivalence": "Engine-internal processed tensors not audited",
              "engine_measurement": "blocking offline generate, excluding warm-up and host input preparation"}
    atomic_json(args.out / "diagnostic.json", dict(report, **config))
    with lease(root, args.model_id) as artifact:
        if artifact["revision"] != protocol["revision"]:
            raise ValueError("HF reference and leased checkpoint have different revisions")
        snapshot = (root / artifact["snapshot"]).resolve(strict=True)
        proc = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True,
                                             trust_remote_code=protocol["trust_remote_code"])
        backend_inputs = []
        for row in selected:
            ref = refs[row["id"]]
            for key in ("id", "grafico", "pergunta", "formato", "image_sha256"):
                if row[key] != ref[key]:
                    raise ValueError(f"Changed input {row['id']} / {key}")
            path = root / row["image"]
            if file_sha(path) != row["image_sha256"]:
                raise ValueError(f"Changed PNG for {row['id']}")
            image = rgb_image(str(path))
            message = [{"role": "user", "content": [{"type": "image", "image": image},
                       {"type": "text", "text": PROMPT.format(question=row["pergunta"], fmt=row["formato"])}]}]
            prompt = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            backend_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
        maximum = max(refs[r["id"]]["input_tokens"] for r in selected) + protocol["max_new_tokens"]
        start = time.monotonic()
        engine = LLM(model=str(snapshot), tokenizer=str(snapshot), dtype=protocol["dtype"],
                     trust_remote_code=protocol["trust_remote_code"], seed=protocol["seed"],
                     tensor_parallel_size=1, cpu_offload_gb=0, gpu_memory_utilization=args.gpu_memory_utilization,
                     max_model_len=maximum, max_num_seqs=args.concurrency, limit_mm_per_prompt={"image": 1},
                     enable_prefix_caching=False, mm_processor_cache_gb=0)
        loaded = time.monotonic()
        params = SamplingParams(n=1, temperature=0, max_tokens=protocol["max_new_tokens"], seed=protocol["seed"])
        engine.generate(backend_inputs[:1], params, use_tqdm=False)
        torch.cuda.synchronize()
        warm = time.monotonic()
        output = engine.generate(backend_inputs, params, use_tqdm=False)
        torch.cuda.synchronize()
        end = time.monotonic()
        if len(output) != len(selected):
            raise ValueError("Engine returned a different number of records")
        # Offline LLM.generate returns outputs in input order. Also check the emitted prompt when available.
        records = []
        for row, request, generated in zip(selected, backend_inputs, output):
            record = compare(row, refs[row["id"]], generated)
            record["same_prompt_text"] = generated.prompt == request["prompt"] if generated.prompt is not None else None
            records.append(record)
        atomic_json(args.out / "comparisons.json", records)
        matched = all(r["same_output_ids"] and r["same_input_ids"] and r["same_decoded_text"] and r["same_prompt_text"] is not False for r in records)
        atomic_json(args.out / "diagnostic.json", dict(report, **config,
            status="sample_matched" if matched else "mismatch", all_sample_tokens_and_text_match=matched,
            n=len(selected), mismatch_ids=[r["id"] for r in records if not all((
                r["same_input_ids"], r["same_output_ids"], r["same_decoded_text"], r["same_prompt_text"] is not False))],
            load_s=loaded-start, warmup_s=warm-loaded, elapsed_s=end-warm,
            throughput_questions_s=len(selected)/(end-warm)))
        return 0 if matched else 3


def supervise(args):
    args.out.mkdir(parents=True, exist_ok=False)
    report_path = args.out / "diagnostic.json"
    base = inventory()
    if not base["vllm_module_present"]:
        atomic_json(report_path, dict(base, status="unavailable", reason="vllm is not installed in this interpreter"))
        return 2
    cmd = [sys.executable, "-m", "v2.backend_probe", "_run", *sys.argv[2:]]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
               HF_HUB_DISABLE_TELEMETRY="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    env.update({k:str(args.out.resolve() / "cache" / name) for k, name in {
        "HF_HOME":"hf", "HF_MODULES_CACHE":"hf-modules", "TORCH_HOME":"torch", "TRITON_CACHE_DIR":"triton",
        "VLLM_CACHE_ROOT":"vllm", "VLLM_CONFIG_ROOT":"vllm-config", "TORCHINDUCTOR_CACHE_DIR":"inductor"}.items()})
    with (args.out / "engine.log").open("w") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            atomic_json(report_path, dict(base, status="timeout", timeout_s=args.timeout, production_approved=False))
            return 124
    report = read(report_path) if report_path.exists() else base
    if "status" not in report:
        atomic_json(report_path, dict(report, status="engine_exit", exit_code=code, production_approved=False))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("inspect")
    for action in ("run", "_run"):
        launch = sub.add_parser(action)
        launch.add_argument("--root", type=Path, default=Path.cwd())
        launch.add_argument("--model-id", required=True)
        launch.add_argument("--reference", type=Path, required=True)
        launch.add_argument("--items", type=Path)
        launch.add_argument("--out", type=Path, required=True)
        launch.add_argument("--timeout", type=int, default=900)
        launch.add_argument("--concurrency", type=int, default=4)
        launch.add_argument("--gpu-memory-utilization", type=float, default=.85)
        launch.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.action == "inspect":
        print(json.dumps(inventory(), ensure_ascii=False, indent=2))
        return 0
    if args.concurrency < 1 or args.timeout < 1 or not 0 < args.gpu_memory_utilization < 1:
        parser.error("invalid gpu-memory-utilization, concurrency or timeout")
    if args.action == "run":
        return supervise(args)
    try:
        return run_child(args, inventory())
    except Exception as exc:
        report_path = args.out / "diagnostic.json"
        partial = read(report_path) if report_path.is_file() else inventory()
        atomic_json(report_path, dict(partial, status="incompatible_or_failed", error=type(exc).__name__, reason=str(exc)))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
