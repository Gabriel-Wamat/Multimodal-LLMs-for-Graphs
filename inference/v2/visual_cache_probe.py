"""Paired B1 visual-feature-cache diagnostic for sealed Qwen pilots."""

import argparse
import gc
import hashlib
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

from .adapters import PROMPT, load_adapter, rgb_image
from .calibration import SEALS
from .data import ZIP_HASH, XLS_HASH
from .models import atomic_json, lease, read
from .worker import digest, file_sha

DEFAULT_SLUG = "qwen3-5-0-8b"
PROFILES = {
    DEFAULT_SLUG: dict(repo_id="Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17", campaign="apuana-pilot-01"),
    "qwen3-vl-2b": dict(repo_id="Qwen/Qwen3-VL-2B-Instruct", revision="89644892e4d85e24eaac8bacfd4f463576704203", campaign="apuana-v2-main"),
}
# Compatibility with the single-pilot dispatcher.
MODEL, REVISION = PROFILES[DEFAULT_SLUG]['repo_id'], PROFILES[DEFAULT_SLUG]['revision']
FIELDS = (
    "input_ids_hash",
    "position_ids_hash",
    "visual_input_sha256",
    "response",
    "response_with_special_tokens",
    "output_token_ids",
)
HISTORICAL = ("input_ids_hash", "response", "response_with_special_tokens", "output_token_ids")


class CacheSlot:
    def __init__(self):
        self.key = self.value = None
        self.hits = self.misses = 0

    def get(self, key, encode):
        if self.value is not None and self.key == key:
            self.hits += 1
            return self.value
        self.value = None
        self.key = None
        self.value = encode()
        self.key = key
        self.misses += 1
        return self.value


def schedule(repeats):
    if repeats < 2 or repeats % 2:
        raise ValueError("The paired experiment requires an even number of repeats")
    return [(r, v) for r in range(repeats) for v in (("cached", "native") if r % 2 else ("native", "cached"))]


def compare_rows(reference, candidate, fields=FIELDS):
    ids = [r["id"] for r in reference]
    if len(ids) != len(set(ids)) or ids != [r["id"] for r in candidate]:
        raise ValueError("Different input order, coverage or duplicated ID")
    return [a["id"] for a, b in zip(reference, candidate) if any(a[k] != b[k] for k in fields)]


def verify_sample(root, sample):
    if sample not in {"smoke", "benchmark"}:
        raise ValueError("Unknown sample")
    base = root / "data"
    item = base / (sample + ".jsonl")
    m = read(base / "manifest.json")
    index = base / "images.json"
    n = 24 if sample == "smoke" else 846
    if (
        m["dataset_sha256"] != ZIP_HASH
        or m["workbook_sha256"] != XLS_HASH
        or m[sample + "_questions"] != n
        or m["files"][item.name] != file_sha(item)
        or m["files"]["images.json"] != file_sha(index)
    ):
        raise ValueError("Invalid sample manifest")
    rows = [json.loads(line) for line in item.read_text().splitlines()]
    images = read(index)
    if len(rows) != n or len({r["id"] for r in rows}) != n:
        raise ValueError("Invalid sample coverage")
    checked = set()
    for r in rows:
        g = r["grafico"]
        path = root / r["image"]
        if (
            "resposta" in r
            or "valor" in r
            or path != base / "images" / (g + ".png")
            or path.resolve().parent != (base / "images").resolve()
            or r["image_sha256"] != images[g]["sha256"]
        ):
            raise ValueError("Unexpected or unbound sample image")
        if g not in checked:
            if file_sha(path) != r["image_sha256"]:
                raise ValueError("Image bytes differ from the sealed PNG")
            checked.add(g)
    return rows, item


def sealed_profile(root, slug):
    spec = PROFILES[slug]
    home = root / 'runs' / spec['campaign'] / slug
    path = home / 'bench/profile.json'
    profile = read(path)
    config = profile['inputs']['profile']
    if (profile['selected']['batch_size'] != 1 or profile['inputs']['dataset_sha256'] != ZIP_HASH
            or profile['inputs']['sources'] != SEALS or config['repo_id'] != spec['repo_id'] or config['revision'] != spec['revision']
            or (root / profile['selected']['metrics']).resolve() != (home / 'bench/batch-001/metrics.json').resolve()):
        raise ValueError('Selected B1 checkpoint differs from the sealed profile')
    return home, profile


def pilot(root, sample, item, rows, slug=DEFAULT_SLUG):
    home, profile = sealed_profile(root, slug)
    folder = home / ("smoke" if sample == "smoke" else "bench/batch-001")
    manifest = read(folder / "run.json")
    mark = read(folder / "complete.json")
    metrics = read(folder / "metrics.json")
    p = manifest["protocol"]
    if (
        digest({k: v for k, v in manifest.items() if k not in ("run_digest", "protocol_digest")})
        != manifest["run_digest"]
        or digest(p) != manifest["protocol_digest"]
        or mark["run_digest"] != manifest["run_digest"]
        or mark["sha256"] != file_sha(folder / "predictions.jsonl")
        or mark["metrics_sha256"] != file_sha(folder / "metrics.json")
        or mark["n"] != len(rows)
        or manifest["items_sha256"] != file_sha(item)
        or manifest["batch_size"] != 1
        or sample != manifest['mode'] or sample != metrics['mode'] or metrics['run_digest'] != manifest['run_digest']
        or manifest["worker_sha256"] != SEALS["worker.py"]
        or (sample == "benchmark" and metrics["parity_passed"] is not True)
    ):
        raise ValueError("Invalid original B1 evidence")
    fixed = dict(
        revision=PROFILES[slug]['revision'],
        model_id=PROFILES[slug]['repo_id'],
        backend="transformers",
        dtype="auto",
        attention=None,
        enable_thinking=False,
        prompt=PROMPT,
        seed=42,
        generate="greedy",
        max_new_tokens=48,
        trust_remote_code=False,
        cpu_offload_gib=0,
        gpu_weight_gib=0,
        device_map="single",
        adapter_sha256=SEALS["adapters.py"],
    )
    if any(p.get(k) != v for k, v in fixed.items()) or any(
        metadata.version(k) != v for k, v in p["packages"].items()
    ):
        raise ValueError("This probe requires the sealed pilot's generation environment")
    old = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
    if [r["id"] for r in old] != [r["id"] for r in rows]:
        raise ValueError("Original B1 journal changed order or coverage")
    return manifest, old, profile


def tensor_stamp(t, torch):
    a = t.detach().contiguous()
    raw = a.reshape(-1).view(torch.uint8).cpu().numpy()
    return {"dtype": str(t.dtype), "shape": list(t.shape), "sha256": hashlib.sha256(memoryview(raw)).hexdigest()}


class Observer:
    """Read-only hooks capture the real vision-invocation count and first-forward positions."""

    def __init__(self, model):
        self.calls = 0
        self.position_ids = None
        self.vision = model.model.visual.register_forward_hook(self.on_vision)
        self.language = model.register_forward_pre_hook(self.on_forward, with_kwargs=True)

    def on_vision(self, module, args, output):
        self.calls += 1

    def on_forward(self, module, args, kwargs):
        if self.position_ids is None:
            self.position_ids = kwargs["position_ids"].detach()

    def close(self):
        self.vision.remove()
        self.language.remove()


def question(row, variant, slot, adapter, obs, scope, torch):
    torch.cuda.synchronize()
    began = time.perf_counter()
    inputs = adapter.prepare([row])
    prepared = time.perf_counter()
    if any(
        k not in inputs
        for k in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw", "pixel_values")
    ):
        raise ValueError("Expected the official multimodal processor fields")
    # Match GenerationMixin._prepare_multimodal_encoder_kwargs_for_generation exactly.
    encoder = adapter.model.base_model.get_image_features
    keys = [k for k in inspect.signature(encoder).parameters if k != "kwargs" and k in inputs]
    if "pixel_values" not in keys or "image_grid_thw" not in keys:
        raise ValueError("Unsupported multimodal encoder signature")
    visual = {k: tensor_stamp(inputs[k], torch) for k in keys}
    visual_key = digest({"processor_model": scope, "image_sha256": row["image_sha256"], "tensors": visual})
    ids = digest(inputs["input_ids"][0][inputs["attention_mask"][0].bool()].tolist())
    mask = digest(tensor_stamp(inputs["attention_mask"], torch))
    types = digest(tensor_stamp(inputs["mm_token_type_ids"], torch))
    audit_done = time.perf_counter()
    before = obs.calls
    obs.position_ids = None
    with torch.inference_mode():
        if variant == "cached":

            def encode():
                gpu_args = {k: inputs[k].to(adapter.device, non_blocking=True) for k in keys}
                output = encoder(**gpu_args, return_dict=True)
                # Qwen3-VL reinjects each DeepStack level into its language decoder.
                # Preserve the native ModelOutput intact; pooled image tokens alone are insufficient.
                if adapter.model.config.model_type == 'qwen3_vl':
                    levels = getattr(output, 'deepstack_features', None)
                    if not levels or len(levels) != len(adapter.model.config.vision_config.deepstack_visual_indexes):
                        raise ValueError('Qwen3-VL visual output lacks configured DeepStack levels')
                return output

            encoded = slot.get(visual_key, encode)
            # Preserve the grid, masks and token IDs for the question-specific 3D RoPE positions.
            del inputs["pixel_values"]
            inputs["mm_encoder_outputs"] = {"image": encoded}
        result = adapter.generate(inputs)[0]
    torch.cuda.synchronize()
    finished = time.perf_counter()
    if obs.position_ids is None:
        raise ValueError("Generation did not expose the actual prefill positions")
    pos = digest(tensor_stamp(obs.position_ids, torch))
    return dict(
        row,
        **result,
        input_ids_hash=ids,
        position_ids_hash=pos,
        visual_input_sha256=visual_key,
        pixel_tensors=visual,
        attention_mask_hash=mask,
        mm_token_type_ids_hash=types,
        encoder_calls=obs.calls - before,
        prepare_s=prepared - began,
        input_audit_s=audit_done - prepared,
        generation_s=finished - audit_done,
        question_s=finished - began,
    )


def run_pass(adapter, obs, scope, rows, variant, repeat, out, torch):
    rgb_image.cache_clear()
    warm_start = time.perf_counter()
    question(rows[0], variant, CacheSlot(), adapter, obs, scope, torch)
    warm_s = time.perf_counter() - warm_start
    # Warm-up neither populates the measured slot nor leaves reusable encoded features.
    obs.position_ids = None
    rgb_image.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    slot = CacheSlot()
    before = obs.calls
    records = []
    start = time.perf_counter()
    with (out / (variant + ".jsonl")).open("a", encoding="utf-8") as f:
        for r in rows:
            record = question(r, variant, slot, adapter, obs, scope, torch)
            record.update(repeat=repeat, variant=variant, job=os.environ["SLURM_JOB_ID"])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            records.append(record)
        os.fsync(f.fileno())
    elapsed = time.perf_counter() - start
    expected = (
        sum(
            i == 0 or rec["visual_input_sha256"] != records[i - 1]["visual_input_sha256"]
            for i, rec in enumerate(records)
        )
        if variant == "cached"
        else len(records)
    )
    calls = obs.calls - before
    if calls != expected or (variant == "cached" and (slot.misses != calls or slot.hits != len(rows) - calls)):
        raise ValueError(f"Unexpected encoder count for {variant}: {calls}/{expected}")
    service = sum(r["question_s"] for r in records)
    return records, dict(
        repeat=repeat,
        variant=variant,
        n=len(rows),
        encoder_calls=calls,
        hits=slot.hits,
        misses=slot.misses,
        warmup_s=warm_s,
        wall_s=elapsed,
        service_s=service,
        questions_s=len(rows) / elapsed,
        summed_prepare_s=sum(r["prepare_s"] for r in records),
        summed_input_hash_s=sum(r["input_audit_s"] for r in records),
        summed_generation_s=sum(r["generation_s"] for r in records),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def previous_smoke(path, identity=None, *, slug=DEFAULT_SLUG):
    mark = read(path / "complete.json")
    if (
        mark.get("sample") != "smoke"
        or mark.get("n") != 24
        or mark.get("passed") is not True
        or mark.get("files", {}).keys() != {"run.json", "metrics.json", "native.jsonl", "cached.jsonl"}
        or any(file_sha(path / name) != value for name, value in mark["files"].items())
    ):
        raise ValueError("Benchmark requires a complete passing smoke probe")
    run = read(path / "run.json")
    metrics = read(path / "metrics.json")
    spec = PROFILES[slug]
    signature = run['identity']
    if (
        digest(signature) != mark["identity"]
        or signature.get('slug') != slug or signature.get('campaign') != spec['campaign']
        or signature.get('model') != spec['repo_id'] or signature.get('revision') != spec['revision']
        or signature.get('probe_sha256') != file_sha(Path(__file__))
        or run["sample"] != "smoke"
        or run["n"] != 24
        or metrics["passed"] is not True
        or metrics["mismatching_ids"]
        or metrics["historical_mismatching_ids"]
        or (identity is not None and digest(identity) != mark["identity"])
    ):
        raise ValueError("Smoke identity, same-allocation parity or historical B1 evidence differs")
    return mark["identity"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--slug", choices=tuple(PROFILES), default=DEFAULT_SLUG)
    p.add_argument("--sample", choices=("smoke", "benchmark"), default="smoke")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke-proof", type=Path)
    args = p.parse_args(argv)
    root = args.root.resolve()
    out = args.out.resolve()
    if not out.is_relative_to(root / "reports") or out == root / "reports":
        p.error("--out must be a fresh directory inside the campaign reports/")
    if args.sample == "benchmark" and not args.smoke_proof:
        p.error("--sample benchmark requires --smoke-proof PATH_TO_PASSING_SMOKE")
    import torch
    from .dispatch import require_allocation
    from .offline import configure

    devices = require_allocation(torch, gpu_count=1)
    spec = PROFILES[args.slug]
    model_id, revision = spec['repo_id'], spec['revision']
    configure(root, model_id, revision)
    if out.exists():
        raise FileExistsError(f"Choose a fresh diagnostic directory: {out}")
    smoke_identity = previous_smoke(args.smoke_proof.resolve(), slug=args.slug) if args.sample == "benchmark" else None
    rows, item = verify_sample(root, args.sample)
    baseline, historical, profile = pilot(root, args.sample, item, rows, args.slug)
    expected_python = Path(profile['inputs']['profile']['python'])
    if Path(sys.prefix).resolve() != expected_python.parent.parent.resolve() or Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f"Use the sealed pilot interpreter: {expected_python}")
    if ([[d['name'], d['bytes']] for d in devices] != profile['machine']['gpus']
            or torch.version.cuda != profile['machine']['cuda'] or str(torch.__version__) != profile['machine']['torch']):
        raise ValueError('The allocated GPUs or CUDA stack differ from the selected B1 profile')
    calibration_home = root / 'runs' / spec['campaign'] / args.slug
    sample_manifest = read(root / 'data/manifest.json')
    options = baseline["protocol"]
    with lease(root, model_id) as receipt:
        if receipt["revision"] != revision:
            raise ValueError("Snapshot revision differs from the sealed pilot")
        snap = (root / receipt["snapshot"]).resolve(strict=True)
        config_hashes = {
            path.name: file_sha(path)
            for path in snap.iterdir()
            if path.is_file() and (path.suffix in {".json", ".jinja"} and not path.name.endswith(".index.json"))
        }
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        started = time.perf_counter()
        adapter = load_adapter(
            SimpleNamespace(
                snapshot=snap,
                model_id=model_id,
                revision=revision,
                images=root / "data/images",
                max_new_tokens=48,
                dtype="auto",
                device_map="single",
                trust_remote_code=False,
                cpu_offload_gib=0,
                gpu_weight_gib=0,
                attention=None,
            )
        )
        torch.cuda.synchronize()
        load_s = time.perf_counter() - started
        config = adapter.model.config
        prop = torch.cuda.get_device_properties(0)
        identity = dict(
            model=model_id,
            revision=revision,
            slug=args.slug,
            campaign=spec['campaign'],
            profile_sha256=file_sha(calibration_home / 'bench/profile.json'),
            benchmark_items_sha256=sample_manifest['files']['benchmark.jsonl'],
            protocol=options,
            configs=config_hashes,
            environment=dict(
                gpu=devices[0],
                cuda=torch.version.cuda,
                torch=str(torch.__version__),
                capability=[prop.major, prop.minor],
                driver=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                ).splitlines()[0],
            ),
            adapter=adapter.provenance(),
            attention={
                "text": config.text_config._attn_implementation,
                "vision": config.vision_config._attn_implementation,
            },
            probe_sha256=file_sha(Path(__file__)),
        )
        if smoke_identity is not None and digest(identity) != smoke_identity:
            raise ValueError("The benchmark GPU, runtime or configuration differs from the passing smoke")
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(
            out / "run.json",
            dict(
                identity=identity,
                sample=args.sample,
                items_sha256=file_sha(item),
                n=len(rows),
                allocation=os.environ["SLURM_JOB_ID"],
                host=socket.gethostname(),
                uuid=str(prop.uuid),
                load_s=load_s,
                source_pilot_run=baseline["run_digest"],
                order=schedule(2),
                smoke_proof=str(args.smoke_proof) if args.smoke_proof else None,
            ),
        )
        obs = Observer(adapter.model)
        canonical = None
        windows = []
        mismatches = set()
        historical_drift = set()
        try:
            for repeat, variant in schedule(2):
                generated, window = run_pass(adapter, obs, digest(identity), rows, variant, repeat, out, torch)
                windows.append(window)
                if canonical is None:
                    canonical = generated
                mismatches.update(
                    compare_rows(canonical, generated, FIELDS + ("attention_mask_hash", "mm_token_type_ids_hash"))
                )
                historical_drift.update(compare_rows(historical, generated, HISTORICAL))
        finally:
            obs.close()
        passed = not mismatches and not historical_drift
        atomic_json(
            out / "metrics.json",
            dict(
                passed=passed,
                production_approved=False,
                n=len(rows),
                windows=windows,
                mismatching_ids=sorted(mismatches),
                historical_mismatching_ids=sorted(historical_drift),
                timing="B1 sequential, fresh one-chart cache per measured pass. Wall includes input audit and raw journal. Generation includes first visual extraction, CUDA transfer and sync.",
            ),
        )
        names = ("run.json", "metrics.json", "native.jsonl", "cached.jsonl")
        atomic_json(
            out / "complete.json",
            dict(
                sample=args.sample,
                n=len(rows),
                identity=digest(identity),
                passed=passed,
                files={name: file_sha(out / name) for name in names},
            ),
        )
        return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
