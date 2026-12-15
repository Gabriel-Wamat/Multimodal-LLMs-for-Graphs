"""vLLM engine for the Gráficos V2 campaign.

Each question is one fresh single-turn conversation with one chart image. Prompts are rendered
by the checkpoint's own Hugging Face processor (the same Transformers 5.18 used by the
reference worker) and tokenized with the same special-token rule as
``ProcessorMixin.apply_chat_template``. vLLM expands the image placeholders, reuses the KV of
the shared image prefix across the questions of a chart, and runs with batch-invariant
kernels, so an answer is a function of its own prompt and image only.

Outputs are normalized exactly like ``v2/frozen/adapters.py``: generated tokens up to and
including the first end-of-sequence token of the checkpoint's generation config, decoded by
the official processor.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

ENGINE = "vllm-offline-v21.1"

# Generation-config fields whose non-default value would make greedy HF decoding differ from
# the plain argmax that vLLM computes here. repetition_penalty and min_new_tokens are mapped.
_UNSUPPORTED = {
    "no_repeat_ngram_size": (None, 0),
    "encoder_no_repeat_ngram_size": (None, 0),
    "encoder_repetition_penalty": (None, 1.0),
    "bad_words_ids": (None,),
    "force_words_ids": (None,),
    "forced_bos_token_id": (None,),
    "forced_eos_token_id": (None,),
    "suppress_tokens": (None,),
    "begin_suppress_tokens": (None,),
    "sequence_bias": (None,),
    "exponential_decay_length_penalty": (None,),
    "guidance_scale": (None, 1.0),
    "watermarking_config": (None,),
    "constraints": (None,),
}


def digest(value):
    """Same digest as the reference worker (``v2/frozen/worker.py``)."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     default=str).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def configure_environment(batch_invariant=True, multiprocessing=False):
    """Process-wide switches that vLLM reads at import time."""
    if "vllm" in sys.modules:
        raise RuntimeError("Configure the vLLM environment before importing vllm")
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
    # In-process engine core: deterministic scheduling for a given request list.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if multiprocessing else "0"
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


@lru_cache(maxsize=64)
def rgb_image(path):
    """Identical to the reference adapter: PIL decode and RGB conversion."""
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


def image_path(row, images):
    path = Path(row.get("image", ""))
    if not path.is_file():
        path = Path(images) / (row["grafico"] + ".png")
    return str(path.resolve(strict=True))


def chart_order(rows, group):
    """Leaders (first question of each chart) of a block of charts, then their followers.

    Any order gives the same answers under batch invariance; this one lets the followers
    find the image prefix already cached.
    """
    charts = OrderedDict()
    for row in rows:
        charts.setdefault(row["grafico"], []).append(row)
    names = list(charts)
    blocks = []
    for start in range(0, len(names), max(1, group)):
        block = names[start:start + max(1, group)]
        blocks.append([charts[c][0] for c in block] + [r for c in block for r in charts[c][1:]])
    return blocks


class VLLMEngine:
    def __init__(self, snapshot, model_id, prompt, *, max_new_tokens=48, dtype="auto",
                 tensor_parallel_size=1, pipeline_parallel_size=1, prefix_caching=True,
                 batch_invariant=True, max_num_seqs=256, max_num_batched_tokens=8192,
                 gpu_memory_utilization=0.90, max_model_len=None, enforce_eager=False,
                 cpu_offload_gb=0.0, trust_remote_code=False, seed=42, attention_backend=None,
                 logprobs=2, multiprocessing=False, extra_engine_args=None, stop_at_tokenizer_eos=True):
        configure_environment(batch_invariant, multiprocessing)
        import transformers as hf
        import vllm
        from vllm import LLM, SamplingParams

        self.hf = hf
        self.vllm_version = vllm.__version__
        self.snapshot = Path(snapshot).resolve(strict=True)
        self.model_id = model_id
        self.prompt = prompt
        self.max_new_tokens = int(max_new_tokens)
        self.batch_invariant = bool(batch_invariant)
        self.prefix_caching = bool(prefix_caching)
        opts = dict(local_files_only=True, trust_remote_code=trust_remote_code)
        config = json.loads((self.snapshot / "config.json").read_text())
        self.processor = hf.AutoProcessor.from_pretrained(str(self.snapshot), **opts)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.template = getattr(self.processor, "chat_template", None) or self.tokenizer.chat_template
        if not self.template:
            raise RuntimeError("No official chat template found in this pinned snapshot")
        self.generation = self._generation_config(hf, opts)
        eos = self.generation.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if not eos or any(e is None for e in eos):
            raise RuntimeError("The checkpoint's generation config declares no end-of-sequence token")
        self.eos = {int(e) for e in eos}
        # V2.0 (Transformers generate) stops only at the generation-config EOS ids. Some
        # checkpoints (e.g. Qwen3.5) list there only <|endoftext|> and keep writing after the
        # end of the assistant turn. V2.1 also stops at the tokenizer's end-of-turn EOS.
        self.generation_eos = sorted(self.eos)
        self.tokenizer_eos = self.tokenizer.eos_token_id
        if stop_at_tokenizer_eos and self.tokenizer_eos is not None:
            self.eos.add(int(self.tokenizer_eos))
        self.stop_at_tokenizer_eos = bool(stop_at_tokenizer_eos)
        sampling = dict(temperature=0.0, max_tokens=self.max_new_tokens, n=1,
                        stop_token_ids=sorted(self.eos), ignore_eos=True,
                        skip_special_tokens=True, detokenize=False)
        penalty = getattr(self.generation, "repetition_penalty", None)
        if penalty not in (None, 1, 1.0):
            sampling["repetition_penalty"] = float(penalty)
        if getattr(self.generation, "min_new_tokens", None):
            sampling["min_tokens"] = int(self.generation.min_new_tokens)
        if getattr(self.generation, "min_length", 0) not in (None, 0):
            raise RuntimeError("min_length counts prompt tokens in Transformers; not reproduced here")
        # Transformers' SuppressTokensLogitsProcessor sets these logits to -inf at every step;
        # an additive -inf bias is the same operation, so greedy answers are unchanged.
        suppress = getattr(self.generation, "suppress_tokens", None)
        if suppress:
            sampling["logit_bias"] = {int(t): float("-inf") for t in suppress}
        for field, defaults in _UNSUPPORTED.items():
            if field == "suppress_tokens":
                continue
            value = getattr(self.generation, field, None)
            if value not in defaults:
                raise RuntimeError(f"Generation config sets {field}={value!r}; not reproducible in vLLM")
        if logprobs:
            sampling["logprobs"] = int(logprobs)
        self.sampling_kwargs = sampling
        self.sampling = SamplingParams(**sampling)

        # Memory another process already holds on an allocated GPU must not abort the start;
        # under batch invariance the memory budget changes speed only, never the answers.
        import torch
        self.gpu_memory = []
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            self.gpu_memory.append({"index": index, "free_gib": free / 2**30, "total_gib": total / 2**30})
        if self.gpu_memory:
            cap = min(m["free_gib"] / m["total_gib"] for m in self.gpu_memory) - 0.03
            if gpu_memory_utilization > cap:
                if cap < 0.5:
                    raise RuntimeError(f"Allocated GPU is mostly occupied by another process: {self.gpu_memory}")
                gpu_memory_utilization = round(cap, 3)
        engine_args = dict(model=str(self.snapshot), tokenizer=str(self.snapshot), dtype=dtype, seed=seed,
                           trust_remote_code=trust_remote_code, tensor_parallel_size=tensor_parallel_size,
                           pipeline_parallel_size=pipeline_parallel_size,
                           enable_prefix_caching=self.prefix_caching, max_num_seqs=max_num_seqs,
                           max_num_batched_tokens=max_num_batched_tokens,
                           gpu_memory_utilization=gpu_memory_utilization, enforce_eager=enforce_eager,
                           generation_config="vllm", disable_log_stats=True,
                           limit_mm_per_prompt={"image": 1})
        if logprobs:
            engine_args["logprobs_mode"] = "processed_logprobs"
        if max_model_len:
            engine_args["max_model_len"] = int(max_model_len)
        if cpu_offload_gb:
            engine_args["cpu_offload_gb"] = float(cpu_offload_gb)
        if attention_backend:
            engine_args["attention_config"] = {"backend": attention_backend}
        engine_args.update(extra_engine_args or {})
        self.engine_args = engine_args
        self.llm = LLM(**engine_args)
        self.model_config = config

    def _generation_config(self, hf, opts):
        try:
            return hf.GenerationConfig.from_pretrained(str(self.snapshot), **opts)
        except OSError:
            # Transformers builds the same default from the model config when the file is absent.
            return hf.GenerationConfig.from_model_config(hf.AutoConfig.from_pretrained(str(self.snapshot), **opts))

    # Prompt rendering ---------------------------------------------------------------------
    def render(self, row, image):
        text = self.prompt(row)
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        bos = self.tokenizer.bos_token
        # Same rule as ProcessorMixin.apply_chat_template(tokenize=True) in Transformers 5.18.
        add_special = not (bos is not None and prompt.startswith(bos))
        return prompt, add_special

    def reference_inputs(self, row, image):
        """Token IDs that the Transformers reference worker would feed the model (CPU only)."""
        text = self.prompt(row)
        messages = [[{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": text}]}]]
        values = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    enable_thinking=False, padding=True,
                                                    return_tensors="pt", return_dict=True)
        mask = values["attention_mask"][0].bool()
        return values["input_ids"][0][mask].tolist()

    # Generation ---------------------------------------------------------------------------
    def generate(self, rows, images):
        """Answer rows (any order, any count); returns normalized results in input order."""
        prompts = []
        specials = set()
        for row in rows:
            image = rgb_image(image_path(row, images))
            prompt, add_special = self.render(row, image)
            specials.add(add_special)
            prompts.append({"prompt": prompt, "multi_modal_data": {"image": image}})
        if len(specials) > 1:
            raise RuntimeError("Inconsistent special-token rule across prompts of one checkpoint")
        if not prompts:
            return []
        outputs = self.llm.generate(prompts, self.sampling, use_tqdm=False,
                                    tokenization_kwargs={"add_special_tokens": specials.pop()})
        if len(outputs) != len(rows):
            raise RuntimeError("vLLM returned a different number of outputs")
        return [self.normalize(out) for out in outputs]

    def normalize(self, out):
        completion = out.outputs[0]
        ids = [int(t) for t in completion.token_ids]
        if (completion.finish_reason == "stop" and isinstance(completion.stop_reason, int)
                and (not ids or ids[-1] != completion.stop_reason)):
            ids.append(int(completion.stop_reason))
        end = next((i + 1 for i, token in enumerate(ids) if token in self.eos), len(ids))
        tokens = ids[:end]
        text = self.processor.batch_decode([tokens], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
        raw = self.processor.batch_decode([tokens], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)[0]
        prompt_ids = [int(t) for t in out.prompt_token_ids]
        margin, position = None, None
        if completion.logprobs:
            for pos, entry in enumerate(completion.logprobs[:len(tokens)]):
                values = sorted((lp.logprob for lp in entry.values()), reverse=True)
                if len(values) >= 2:
                    gap = float(values[0] - values[1])
                    if margin is None or gap < margin:
                        margin, position = gap, pos
        return {"response": text, "response_with_special_tokens": raw, "output_token_ids": tokens,
                "output_tokens": len(tokens),
                "stop_reason": "eos" if tokens and tokens[-1] in self.eos else "length_or_custom_stop",
                "input_tokens": len(prompt_ids), "input_ids_hash": digest(prompt_ids),
                "engine_finish_reason": completion.finish_reason,
                "min_logprob_margin": margin, "min_margin_position": position}

    def reset_caches(self):
        self.llm.reset_prefix_cache()
        if hasattr(self.llm, "reset_mm_cache"):
            self.llm.reset_mm_cache()

    def kv_capacity_tokens(self):
        try:
            cache = self.llm.llm_engine.vllm_config.cache_config
            return int(cache.num_gpu_blocks) * int(cache.block_size)
        except (AttributeError, TypeError):
            return None

    def provenance(self):
        import torch
        template_hash = hashlib.sha256(json.dumps(self.template, ensure_ascii=False,
                                                  sort_keys=True).encode()).hexdigest()
        vllm_config = self.llm.llm_engine.vllm_config
        attention = None
        try:
            attention = str(vllm_config.attention_config.backend)
        except AttributeError:
            pass
        return {"engine": ENGINE, "vllm": self.vllm_version, "torch": torch.__version__,
                "transformers": self.hf.__version__, "processor_class": type(self.processor).__name__,
                "template_sha256": template_hash, "eos_token_ids": sorted(self.eos),
                "generation_config_eos": self.generation_eos, "tokenizer_eos": self.tokenizer_eos,
                "stop_at_tokenizer_eos": self.stop_at_tokenizer_eos,
                "sampling": {k: v for k, v in self.sampling_kwargs.items()},
                "generation_config": self.generation.to_dict(),
                "engine_args": {k: v for k, v in self.engine_args.items() if k not in ("model", "tokenizer")},
                "batch_invariant": self.batch_invariant, "prefix_caching": self.prefix_caching,
                "attention_backend": attention, "kv_capacity_tokens": self.kv_capacity_tokens(),
                "gpu_memory_at_start": self.gpu_memory,
                "model_dtype": str(vllm_config.model_config.dtype)}
