"""Prepare V2-only Python overlays in a CPU Slurm job, reusing the existing Torch installation."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
from urllib.request import Request, urlopen


PINS = {
    "modern": ["accelerate==1.10.1"],
    "zero": ["accelerate==1.10.1", "deepspeed==0.18.3", "ninja==1.11.1.4", "wheel==0.45.1"],
    "custom": ["transformers==4.53.0", "qwen-vl-utils==0.0.14", "einops==0.8.1", "timm==1.0.19", "av==15.1.0"],
    "legacy": [
        "transformers==4.31.0",
        "tokenizers==0.13.3",
        "tiktoken==0.7.0",
        "einops==0.8.1",
        "transformers-stream-generator==0.0.5",
        "matplotlib==3.8.4",
    ],
}
REPOS = {
    "custom": ("lmms-lab/LLaVA-OneVision-1.5-4B-Instruct", "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"),
    "legacy": ("Qwen/Qwen-VL-Chat",),
    "modern": (),
    "zero": (),
}


def cmd(*args, capture=False):
    return (
        subprocess.check_output([str(x) for x in args], text=True).strip()
        if capture
        else subprocess.run([str(x) for x in args], check=True)
    )


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        json.dump(payload, out, indent=2, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def guard_cpu():
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit() or not re.fullmatch(r"cluster-node\d+", socket.gethostname().split(".")[0]):
        raise RuntimeError("Prepare the overlays in a CPU-only Apuana allocation")
    info = dict(
        item.split("=", 1)
        for item in cmd("scontrol", "show", "job", job, "-o", capture=True).split()
        if "=" in item
    )
    allocation = info.get("AllocTRES") or info.get("TRES")
    if not allocation or re.search(r"gres/gpu(?:[:=]|,|$)", allocation) or info.get("JobState") != "RUNNING":
        raise RuntimeError("Slurm did not verify a running CPU-only allocation")
    nodes = cmd("scontrol", "show", "hostnames", info["NodeList"], capture=True).splitlines()
    if socket.gethostname().split(".")[0] not in nodes:
        raise RuntimeError("CPU preparation is outside its allocation")


def fetch_bytes(url):
    with urlopen(Request(url, headers={"User-Agent": "Apuana-V2-compatibility"}), timeout=40) as response:
        result = response.read(6_000_001)
    if len(result) > 6_000_000:
        raise ValueError("Metadata exceeds the inspection limit")
    return result


def pinned_sources(root, name):
    registry = json.loads((root / "manifests/registry.json").read_text())["models"].values()
    inspected = []
    for repo in REPOS[name]:
        record = next(r for r in registry if r["repo_id"] == repo)
        revision = record["revision"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("A fixed revision is required")
        target = root / "manifests/overlay_sources" / repo.replace("/", "--") / revision
        target.mkdir(parents=True, exist_ok=True)
        stored = target / "sources.json"
        if stored.is_file():
            files = json.loads(stored.read_text())
            if "config.json" in files and all(
                (target / leaf).is_file()
                and hashlib.sha256((target / leaf).read_bytes()).hexdigest() == record["sha256"]
                for leaf, record in files.items()
            ):
                inspected.append((repo, target))
                continue
        api = f"https://huggingface.co/api/models/{repo}/revision/{revision}"
        listing = json.loads(fetch_bytes(api))
        if listing["sha"] != revision:
            raise ValueError("The metadata revision changed")
        files = {}
        for entry in listing["siblings"]:
            leaf = entry["rfilename"]
            if not re.fullmatch(r"[\w.-]+\.(?:py|json|md|txt)", leaf) or not (
                leaf.endswith(".py")
                or leaf
                in (
                    "README.md",
                    "requirements.txt",
                    "config.json",
                    "preprocessor_config.json",
                    "processor_config.json",
                )
            ):
                continue
            path = target / leaf
            body = fetch_bytes(f"https://huggingface.co/{repo}/resolve/{revision}/{leaf}")
            path.write_bytes(body)
            deps = set()
            if leaf.endswith(".py"):
                tree = ast.parse(body)
                for item in ast.walk(tree):
                    if isinstance(item, ast.Import):
                        deps.update(x.name.split(".")[0] for x in item.names)
                    elif isinstance(item, ast.ImportFrom) and not item.level and item.module:
                        deps.add(item.module.split(".")[0])
            files[leaf] = {"sha256": hashlib.sha256(body).hexdigest(), "imports": sorted(deps)}
        write_json(target / "sources.json", files)
        inspected.append((repo, target))
    return inspected


def prepare_font(root):
    guard_cpu()
    from huggingface_hub import HfApi, hf_hub_download

    repo = "Qwen/Qwen-VL-Chat"
    record = next(
        r
        for r in json.loads((root / "manifests/registry.json").read_text())["models"].values()
        if r["repo_id"] == repo
    )
    rev = record["revision"]
    cache = root / ".v2-cache/legacy-hub"
    fonts = cache / "models--Qwen--Qwen-VL-Chat"
    dst = fonts / "snapshots" / rev / "SimSun.ttf"
    receipt = root / "profiles/legacy-font.json"
    if receipt.is_file() and dst.is_file():
        saved = json.loads(receipt.read_text())
        if saved["revision"] == rev and saved["sha256"] == hashlib.sha256(dst.read_bytes()).hexdigest():
            return
        raise ValueError("The cached legacy font differs from the CPU receipt")
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    entry = next((s for s in info.siblings if s.rfilename == "SimSun.ttf"), None)
    if not entry or info.sha != rev:
        raise RuntimeError("SimSun.ttf is absent from the fixed HF snapshot; review source provenance")
    fetched = Path(hf_hub_download(repo, "SimSun.ttf", revision=rev, cache_dir=str(cache)))
    content = fetched.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if entry.lfs:
        if entry.lfs.sha256 != digest:
            raise ValueError("Font SHA256 differs from the pinned LFS entry")
    else:
        git = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\x00" + content).hexdigest()
        if git != entry.blob_id:
            raise ValueError("Font bytes differ from the pinned Git blob")
    # The upstream tokenizer looks up this asset via the default branch, regardless of
    # the revision supplied for model weights. This private cache pins that lookup.
    (fonts / "refs").mkdir(exist_ok=True)
    (fonts / "refs/main").write_text(rev)
    write_json(
        receipt,
        dict(
            repo_id=repo,
            revision=rev,
            sha256=digest,
            bytes=len(content),
            file=str(dst.relative_to(root)),
            cpu_job=os.environ["SLURM_JOB_ID"],
        ),
    )


def prepare(root, name):
    guard_cpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if name == "font":
        prepare_font(root)
        return
    if name == "legacy-import":
        font = json.loads((root / "profiles/legacy-font.json").read_text())
        repo, rev = font["repo_id"], font["revision"]
        path = root / "manifests/overlay_sources" / repo.replace("/", "--") / rev
        script = (
            "import importlib,json,sys; from pathlib import Path; from v2.offline import configure;"
            "root=Path(sys.argv[1]); configure(root,sys.argv[2],sys.argv[3]);"
            "from transformers.dynamic_module_utils import get_class_from_dynamic_module;"
            "cls=get_class_from_dynamic_module('tokenization_qwen.QWenTokenizer',sys.argv[4],local_files_only=True);"
            "p=Path(importlib.import_module(cls.__module__).FONT_PATH); assert p.samefile(root/sys.argv[5]);"
            "print(str(p))"
        )
        out = cmd(root / "envs/legacy/bin/python", "-c", script, root, repo, rev, path, font["file"], capture=True)
        write_json(
            root / "profiles/legacy-tokenizer-offline.json",
            dict(
                tokenizer="QWenTokenizer",
                font_path=out,
                revision=rev,
                font_sha256=font["sha256"],
                cpu_job=os.environ["SLURM_JOB_ID"],
            ),
        )
        return
    home = Path.home()
    base = home / (
        "visior-v145-sam-20261124/.venv/bin/python"
        if name in ("modern", "zero")
        else "sistemas-inteligentes-hibridos/.venv-control/bin/python"
    )
    sitebase = cmd(base, "-c", "import sysconfig;print(sysconfig.get_path('purelib'))", capture=True)
    versions = cmd(
        base,
        "-c",
        "import importlib.metadata as m;print(m.version('torch'),m.version('torchvision'))",
        capture=True,
    ).split()
    pins = PINS[name]
    signature = hashlib.sha256(json.dumps([str(base), sitebase, versions, pins]).encode()).hexdigest()[:12]
    target = root / "envs" / "build" / f"{name}-{signature}"
    envlink = root / "envs" / name
    if envlink.is_symlink() and envlink.resolve() == target and (target / "ready.json").is_file():
        print(f"{name}: verified installed overlay {target}", flush=True)
        return
    inspected = pinned_sources(root, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd(base, "-m", "venv", "--without-pip", target)
    python = target / "bin/python"
    overlay = Path(cmd(python, "-c", "import sysconfig;print(sysconfig.get_path('purelib'))", capture=True))
    (overlay / "v2-reused-base.pth").write_text(f"import site; site.addsitedir({sitebase!r})\n")
    if subprocess.run(
        [str(python), "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode:
        cmd(python, "-m", "ensurepip")
    constraints = target / "constraints.txt"
    constraints.write_text(f"torch=={versions[0]}\ntorchvision=={versions[1]}\n")
    os.environ.update(
        PIP_CACHE_DIR=str(root / ".v2-cache/pip"),
        PYTHONNOUSERSITE="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        HF_MODULES_CACHE=str(root / ".v2-cache/overlay-modules"),
    )
    # Install into this overlay only. A base package shadowed by a requested pin must never
    # be uninstalled or have files removed from the source environment.
    if name == "zero":
        os.environ["DS_BUILD_OPS"] = "0"
        cmd(
            python,
            "-m",
            "pip",
            "install",
            "--target",
            str(overlay),
            "--no-deps",
            "setuptools==80.9.0",
            "wheel==0.45.1",
        )
    build_args = ["--no-build-isolation"] if name == "zero" else []
    cmd(python, "-m", "pip", "install", "--target", str(overlay), "--no-deps", *build_args, *pins)
    # Resolve missing transitive requirements without allowing pip to uninstall base packages.
    cmd(python, "-m", "pip", "install", "--constraint", constraints, *pins)
    probe = [
        "import torch,torchvision,accelerate,transformers",
        "import importlib.metadata as m; from pathlib import Path",
        f"assert Path(torch.__file__).is_relative_to(Path({sitebase!r}))",
        f"assert torch.__version__.split('+')[0] == {versions[0].split('+')[0]!r}",
        "print('torch',torch.__version__,'transformers',transformers.__version__,'accelerate',accelerate.__version__)",
    ]
    if name in ("modern", "zero"):
        probe += [
            "from transformers import Qwen3_5MoeForConditionalGeneration",
            "from accelerate import infer_auto_device_map",
        ]
        if name == "zero":
            probe += [
                "from transformers.integrations.deepspeed import HfDeepSpeedConfig",
                "import deepspeed; print('deepspeed',deepspeed.__version__)",
            ]
    else:
        if name == "custom":
            probe.append("from qwen_vl_utils import process_vision_info")
        for _, path in inspected:
            config = json.loads((path / "config.json").read_text())
            reference = config["auto_map"]["AutoModelForCausalLM"]
            probe.extend(
                [
                    "from transformers.dynamic_module_utils import get_class_from_dynamic_module",
                    f"print(get_class_from_dynamic_module({reference!r}, {str(path)!r}, local_files_only=True).__name__)",
                ]
            )
    cmd(python, "-c", "\n".join(probe))
    freeze = cmd(python, "-m", "pip", "freeze", capture=True)
    (target / "freeze.txt").write_text(freeze + "\n")
    report = dict(
        name=name,
        python=str(envlink / "bin/python"),
        target=str(target),
        reused_base=str(base),
        base_torch_version=versions[0],
        pins=pins,
        imported_architectures=True,
        gpu_smoke_tested=False,
        job_id=os.environ["SLURM_JOB_ID"],
    )
    write_json(target / "ready.json", report)
    tmp = envlink.with_name(f".{name}-{os.getpid()}")
    tmp.symlink_to(os.path.relpath(target, tmp.parent), target_is_directory=True)
    os.replace(tmp, envlink)
    write_json(root / "profiles" / f"overlay-{name}.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[*PINS, "font", "legacy-import"])
    p.add_argument("--root", type=Path, default=Path.cwd())
    args = p.parse_args()
    prepare(args.root.resolve(), args.name)


if __name__ == "__main__":
    main()
