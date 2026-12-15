"""Atomic receipts for individual timed passes of the distributed vLLM benchmark."""

from math import isfinite
import re
from types import SimpleNamespace
from typing import NamedTuple

from .models import atomic_json, lock, read
from .worker import digest


class PassResult(NamedTuple):
    outputs: list
    clocks: list
    elapsed_s: float
    peaks_by_rank: list
    signatures_by_rank: list


def output_signature(outputs):
    return digest(
        [(list(o.prompt_token_ids), list(o.outputs[0].token_ids), o.outputs[0].text) for o in outputs]
    )


def _path(bench, repeat, width):
    if repeat not in (0, 1, 2) or width not in (1, 2):
        raise ValueError("Unexpected benchmark pass")
    return bench / ".benchmark-passes" / f"repeat-{repeat}-batch-{width}.json"


def _key(identity, repeat, width, rows):
    if not isinstance(identity, dict) or not identity:
        raise ValueError("A stable calibration identity is required")
    ids = [r["id"] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique benchmark questions")
    return dict(
        schema=1,
        phase="benchmark",
        repeat=repeat,
        width=width,
        identity_sha256=digest(identity),
        rows_sha256=digest(rows),
    )


def _unpack(body, key, rows):
    if body["key"] != key:
        raise ValueError("Benchmark pass belongs to a different calibration, dataset or window")
    records = body["records"]
    if [r["id"] for r in records] != [r["id"] for r in rows]:
        raise ValueError("Benchmark pass changed the question order or coverage")
    outputs = []
    clocks = []
    for index, record in enumerate(records):
        clock = record["clock"]
        width = key["width"]
        batch_start = index - index % width
        if (
            clock["batch_size"] != min(width, len(rows) - batch_start)
            or not 0 <= clock["admitted_s"] <= clock["completed_s"] <= body["elapsed_s"]
            or not isfinite(clock["latency_s"])
            or clock["latency_s"] < 0
        ):
            raise ValueError("Invalid benchmark question timing or batch size")
        seq = SimpleNamespace(**record["sequence"])
        outputs.append(SimpleNamespace(prompt_token_ids=record["prompt_token_ids"], outputs=[seq]))
        clocks.append(clock)
    peaks = body["peaks_by_rank"]
    signatures = body["signatures_by_rank"]
    if (
        not isfinite(body["elapsed_s"])
        or body["elapsed_s"] <= 0
        or len(peaks) != 4
        or any(len(p) != 2 or not 0 <= p[0] <= p[1] for p in peaks)
        or len(signatures) != 4
        or any(not re.fullmatch("[0-9a-f]{64}", s) for s in signatures)
        or signatures[0] != output_signature(outputs)
    ):
        raise ValueError("Invalid benchmark duration, rank peaks or rank signatures")
    return PassResult(outputs, clocks, body["elapsed_s"], peaks, signatures)


def load_pass(bench, identity, repeat, width, rows, *, phase):
    """Read the rank-zero outputs and the original evidence from all four ranks."""
    if phase != "benchmark":
        return None
    path = _path(bench, repeat, width)
    try:
        receipt = read(path)
    except FileNotFoundError:
        return None
    if digest(receipt["body"]) != receipt["sha256"]:
        raise ValueError("Modified benchmark pass receipt")
    return _unpack(receipt["body"], _key(identity, repeat, width, rows), rows)


def save_pass(
    bench,
    identity,
    repeat,
    width,
    rows,
    outputs,
    clocks,
    elapsed_s,
    peaks_by_rank,
    signatures_by_rank,
    *,
    phase,
):
    """Commit one completed window on rank zero. Interrupted writes never publish a receipt."""
    if phase != "benchmark":
        raise ValueError("Only a benchmark may publish a timed pass")
    path = _path(bench, repeat, width)
    key = _key(identity, repeat, width, rows)
    records = []
    for row, output, clock in zip(rows, outputs, clocks, strict=True):
        if len(output.outputs) != 1:
            raise ValueError("Expected one sampled sequence per question")
        seq = output.outputs[0]
        records.append(
            dict(
                id=row["id"],
                clock=clock,
                prompt_token_ids=list(output.prompt_token_ids),
                sequence=dict(
                    token_ids=list(seq.token_ids),
                    text=seq.text,
                    finish_reason=seq.finish_reason,
                    stop_reason=seq.stop_reason,
                ),
            )
        )
    body = dict(
        key=key,
        records=records,
        elapsed_s=elapsed_s,
        peaks_by_rank=[list(p) for p in peaks_by_rank],
        signatures_by_rank=list(signatures_by_rank),
    )
    result = _unpack(body, key, rows)
    with lock(path.with_suffix(".lock")):
        previous = load_pass(bench, identity, repeat, width, rows, phase=phase)
        if previous is not None:
            if previous.signatures_by_rank != result.signatures_by_rank:
                raise ValueError("A committed benchmark pass has different generated outputs")
            return previous
        atomic_json(path, {"body": body, "sha256": digest(body)})
    return result
