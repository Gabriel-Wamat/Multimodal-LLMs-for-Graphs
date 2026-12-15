"""Resolve the distributed vLLM runtime in Slurm CPU space before constructing an isolated environment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen
from urllib.parse import unquote, urlsplit

from .environments import guard_cpu, write_json

VERSION = "0.32.0"


def api(url):
    with urlopen(Request(url, headers={"User-Agent": "V2-Apuana-runtime-inventory"}), timeout=45) as resp:
        return json.load(resp)


def release_assets():
    pypi = api(f"https://pypi.org/pypi/vllm/{VERSION}/json")
    github = api(f"https://api.github.com/repos/vllm-project/vllm/releases/tags/v{VERSION}")
    return {
        "pypi_wheels": [
            {"file": f["filename"], "bytes": f["size"], "sha256": f["digests"]["sha256"], "url": f["url"]}
            for f in pypi["urls"]
            if "manylinux" in f["filename"] and "x86_64" in f["filename"]
        ],
        "python": pypi["info"]["requires_python"],
        "requires_dist": pypi["info"]["requires_dist"],
        "release_wheels": [
            {"file": f["name"], "bytes": f["size"], "url": f["browser_download_url"], "digest": f.get("digest")}
            for f in github["assets"]
            if "manylinux" in f["name"] and "x86_64" in f["name"] and f["name"].endswith(".whl")
        ],
    }


def resolve(root):
    guard_cpu()
    target = root / "profiles/vllm-pip"
    target.mkdir(parents=True, exist_ok=True)
    version = metadata.version("torch")
    report = dict(
        job=os.environ["SLURM_JOB_ID"],
        python=sys.version,
        reused_torch=version,
        free_volume_bytes=shutil.disk_usage(root).free,
        quota_bytes=None,
        driver_for_target_nodes="requires an actual allocation on nodes 7 and 9",
        executables={k: shutil.which(k) for k in ("apptainer", "singularity", "docker", "vllm", "ray", "nvcc")},
    )
    pip_env = dict(
        os.environ,
        PIP_CACHE_DIR=str(root / ".v2-cache/vllm-pip"),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
        PYTHONNOUSERSITE="1",
    )
    try:
        report.update(release_assets())
    except Exception as e:
        report["asset_error"] = f"{type(e).__name__}: {e}"
    try:
        argv = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--only-binary=:all:",
            "--report",
            str(target / "reuse.json"),
            f"vllm=={VERSION}",
            f"torch=={version.split('+')[0]}",
        ]
        with (target / "reuse.log").open("w") as stream:
            rc = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, env=pip_env, timeout=480).returncode
        report["reuse_resolution"] = {"code": rc, "log": "profiles/vllm-pip/reuse.log"}
    finally:
        write_json(target / "release.json", report)
    return 0


def wheel_size(row):
    url = row["download_info"]["url"]
    with urlopen(Request(url, method="HEAD"), timeout=30) as r:
        n = int(r.headers.get("Content-Length", "0"))
    if n <= 0:
        raise ValueError(f"Missing compressed wheel size for {url}")
    return n


def locked_requirements(rows):
    requirements = []
    for row in rows:
        artifact = row["download_info"]
        digest = artifact["archive_info"]["hashes"].get("sha256", "")
        if not artifact["url"].endswith(".whl") or len(digest) != 64:
            raise ValueError("Every artifact must be a SHA256-pinned wheel")
        requirements.append(f"{row['metadata']['name']} @ {artifact['url']} --hash=sha256:{digest}\n")
    return "".join(requirements)


def cached_install_lock(folder, cache, rows):
    """Map the byte-pinned pip HTTP cache to real wheel filenames without copying multi-GB payloads."""
    wheelhouse = folder / "wheels"
    candidates = []
    for row in rows:
        artifact = row["download_info"]
        url = artifact["url"]
        key = hashlib.sha224(url.encode()).hexdigest()
        blob = cache.joinpath("http-v2", *key[:5], key + ".body")
        if not blob.is_file():
            return None
        name = Path(unquote(urlsplit(url).path)).name
        if not name.endswith(".whl"):
            raise ValueError("Non-wheel artifact in the original resolution")
        candidates.append((wheelhouse / name, blob.resolve(), row))
    wheelhouse.mkdir(exist_ok=True)
    lines = []
    for target, blob, row in candidates:
        if target.is_symlink():
            if target.resolve() != blob:
                raise ValueError("Cached wheel link targets a different artifact")
        else:
            target.symlink_to(blob)
        sha = row["download_info"]["archive_info"]["hashes"]["sha256"]
        lines.append(f"{row['metadata']['name']} @ {target.absolute().as_uri()} --hash=sha256:{sha}\n")
    lock = folder / "dedicated-cached-requirements.txt"
    lock.write_text("".join(lines))
    return lock


def pending_wheels(target, rows):
    # pip writes INSTALLER and direct_url.json only after extracting package files.
    # Preserve valid installed wheels and overwrite incomplete extractions on resume.
    site = target / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if not site.is_dir():
        raise RuntimeError("The standalone target does not match the resolver ABI")
    sites = [site]
    normalize = lambda n: n.casefold().replace("_", "-").replace(".", "-")
    dists = {
        normalize(d.metadata["Name"]): d for d in metadata.distributions(path=sites) if d.metadata.get("Name")
    }
    remaining = []
    for row in rows:
        name = normalize(row["metadata"]["name"])
        d = dists.get(name)
        if (
            d is not None
            and d.version == row["metadata"]["version"]
            and d.read_text("RECORD")
            and (d.read_text("INSTALLER") or "").strip() == "pip"
        ):
            try:
                provenance = json.loads(d.read_text("direct_url.json") or "{}")
            except ValueError:
                provenance = {}
            if (
                provenance.get("archive_info", {}).get("hashes", {}).get("sha256")
                == (row["download_info"]["archive_info"]["hashes"]["sha256"])
            ):
                continue
        remaining.append(row)
    return remaining


def dedicated(root):
    guard_cpu()
    folder = root / "profiles/vllm-pip"
    info = json.loads((folder / "release.json").read_text())
    if info["reuse_resolution"]["code"] == 0:
        raise RuntimeError("Reuse the compatible existing Torch profile")
    target = root / "envs/build" / f"vllm-{VERSION}-cu130"
    public = root / "envs/vllm"
    if (target / "ready.json").is_file() and public.is_symlink() and public.resolve() == target:
        return 0
    tmp = root / ".v2-cache/vllm-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        TMPDIR=str(tmp),
        PIP_CACHE_DIR=str(root / ".v2-cache/vllm-pip"),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    original_report = folder / "dedicated-resolve.json"
    if original_report.is_file():
        resolved = json.loads(original_report.read_text())
        abi = resolved["environment"]["python_version"]
        if (
            platform.python_version() != resolved["environment"]["python_full_version"]
            or metadata.version("pip") != resolved["pip_version"]
        ):
            raise RuntimeError("Resume with envs/modern/bin/python matching the original Python and pip versions")
        if abi != f"{sys.version_info.major}.{sys.version_info.minor}":
            raise RuntimeError(f"Use the original resolver Python {abi} to resume this wheel set")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(target)], check=True, env=env)
    active_abi = subprocess.check_output(
        [
            str(target / "bin/python"),
            "-c",
            "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')",
        ],
        text=True,
        env=env,
    ).strip()
    if active_abi != f"{sys.version_info.major}.{sys.version_info.minor}":
        raise RuntimeError("Target virtual environment interpreter ABI differs from the resolver")
    python = str(target / "bin/python")
    pip = [sys.executable, "-m", "pip", "--python", python, "install", "--only-binary=:all:"]
    report = folder / "dedicated-resolve.json"
    lock = folder / "dedicated-requirements.txt"
    status = folder / "dedicated-status.json"
    if lock.exists() and report.exists() and status.exists():
        receipt = json.loads(status.read_text())
        rows = json.loads(report.read_text())["install"]
        if (
            receipt.get("wheels") != len(rows)
            or lock.read_text() != locked_requirements(rows)
            or receipt.get("status") not in {"resolved", "installing", "import_failed", "import_verified"}
        ):
            raise ValueError("Existing install artifacts do not match the full original resolution")
        receipt["resume_cpu_job"] = os.environ["SLURM_JOB_ID"]
    else:
        # Resolve into an empty standalone interpreter to avoid misleading transitive dependency reuse.
        with (folder / "dedicated-resolve.log").open("w") as out:
            rc = subprocess.run(
                [
                    *pip,
                    "--dry-run",
                    "--ignore-installed",
                    "--report",
                    str(report),
                    f"vllm=={VERSION}",
                    "transformers==5.18.0",
                ],
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=820,
            ).returncode
        if rc:
            write_json(
                folder / "dedicated-status.json",
                dict(status="resolution_failed", code=rc, cpu_job=os.environ["SLURM_JOB_ID"]),
            )
            return rc
        rows = json.loads(report.read_text())["install"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            sizes = list(pool.map(wheel_size, rows))
        minimum = sum(sizes) * 4 + 4 * 1024**3
        available = shutil.disk_usage(root).free
        receipt = dict(
            status="resolved",
            cpu_job=os.environ["SLURM_JOB_ID"],
            wheels=len(rows),
            compressed_bytes=sum(sizes),
            estimated_peak_budget=minimum,
            free_volume_bytes=available,
            quota_bytes=None,
            driver_minimum_major=580,
            allocation_verification="required on nodes 7 and 9",
            wheels_by_size=sorted(
                ((r["metadata"]["name"], r["metadata"]["version"], n) for r, n in zip(rows, sizes)),
                key=lambda x: -x[2],
            ),
        )
        write_json(folder / "dedicated-status.json", receipt)
        if available < minimum:
            raise RuntimeError("Insufficient free space for the dedicated wheel installation")
        lock.write_text(locked_requirements(rows))
    receipt["status"] = "installing"
    write_json(status, receipt)
    pending = pending_wheels(target, rows)
    receipt["previously_installed_verified_wheels"] = len(rows) - len(pending)
    if pending:
        cached = cached_install_lock(folder, root / ".v2-cache/vllm-pip", pending)
        source = cached or (folder / "dedicated-pending-requirements.txt")
        if not cached:
            source.write_text(locked_requirements(pending))
        offline_flags = ["--no-index"] if cached else []
        receipt["install_source"] = "experiment_pip_cache" if cached else "original_sha256_urls"
        with (folder / "dedicated-install.log").open("a") as out:
            subprocess.run(
                [
                    *pip,
                    *offline_flags,
                    "--no-deps",
                    "--ignore-installed",
                    "--no-compile",
                    "--require-hashes",
                    "-r",
                    str(source),
                ],
                check=True,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
    missing = pending_wheels(target, rows)
    if missing:
        raise RuntimeError(
            "Unverified installed wheel provenance: " + ", ".join(r["metadata"]["name"] for r in missing)
        )
    # No weights, pipeline or engine is constructed by this CPU compatibility test.
    code = "import vllm,torch,torchvision,transformers;import vllm._C_stable_libtorch,vllm._moe_C_stable_libtorch;from vllm import LLM,SamplingParams;from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration;print(vllm.__version__,torch.__version__,torch.version.cuda,transformers.__version__)"
    try:
        imported = subprocess.check_output([python, "-c", code], text=True, env=env, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        receipt.update(status="import_failed", import_diagnostic=e.output[-6000:])
        write_json(status, receipt)
        raise
    size = subprocess.check_output(["du", "--summarize", "--bytes", str(target)], text=True)
    receipt["installed_bytes_apparent"] = int(size.split()[0])
    receipt.update(
        status="import_verified",
        import_output=imported.strip(),
        native_extensions=["vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch"],
        installer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=str(public / "bin/python"),
        requirements_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
        gpu_smoke=False,
    )
    write_json(target / "ready.json", receipt)
    link = public.parent / f".vllm-{os.getpid()}"
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    os.replace(link, public)
    write_json(folder / "dedicated-status.json", receipt)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dedicated", action="store_true")
    args = parser.parse_args()
    raise SystemExit((dedicated if args.dedicated else resolve)(args.root.resolve()))
