"""Offline generation with the checkpoint's official multimodal processor."""
import hashlib
import json
import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

PROMPT = "{question}\nResponda diretamente em português. Formato da resposta: {fmt}."


@lru_cache(maxsize=12)
def rgb_image(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


class HFAdapter:
    def __init__(self, args):
        import torch
        import transformers as hf

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for this inference profile")
        snapshot = args.snapshot.resolve(strict=True)
        self.torch = torch
        self.images = args.images
        self.max_new_tokens = args.max_new_tokens
        options = dict(local_files_only=True, trust_remote_code=args.trust_remote_code)
        self.ov15 = args.model_id.lower().startswith("lmms-lab/llava-onevision-1.5-")
        if self.ov15 and not args.trust_remote_code:
            raise ValueError("LLaVA-OneVision-1.5 requires the official pinned custom model and processor")
        config = json.loads((snapshot / "config.json").read_text())
        self.processor = hf.AutoProcessor.from_pretrained(str(snapshot), **options)
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        dtype = "auto" if args.dtype == "auto" else getattr(torch, args.dtype)
        kwargs = dict(options, device_map={"": 0} if args.device_map == "single" else "balanced")
        kwargs["dtype" if int(hf.__version__.split(".")[0]) >= 5 else "torch_dtype"] = dtype
        if args.cpu_offload_gib:
            if int(os.environ.get("SLURM_NNODES", "1")) != 1:
                raise ValueError("HF device_map CPU offload is single-node only")
            allocated_mib = int(os.environ.get("SLURM_MEM_PER_NODE", "0"))
            if allocated_mib and args.cpu_offload_gib * 1024 >= allocated_mib:
                raise ValueError("CPU weight budget must leave RAM for the loader and runtime")
            budget = {i: f"{args.gpu_weight_gib}GiB" for i in range(torch.cuda.device_count())}
            budget["cpu"] = f"{args.cpu_offload_gib}GiB"
            kwargs.update(device_map="balanced", max_memory=budget, offload_state_dict=False)
        elif args.device_map == "balanced":
            # Prevent accelerate from silently spilling a too-large GPU-only profile to CPU.
            kwargs["max_memory"] = {i: torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())}
            kwargs["max_memory"]["cpu"] = 0
        if args.attention:
            kwargs["attn_implementation"] = args.attention
        # A pinned official class handles both native image-text models and recent MoEs.
        cls = getattr(hf, "AutoModelForImageTextToText", None)
        if cls is None:
            cls = getattr(hf, "AutoModelForMultimodalLM", None)
        for name in config.get("architectures", []):
            if name.endswith("ForConditionalGeneration") and hasattr(hf, name):
                cls = getattr(hf, name)
                break
        if args.trust_remote_code and "AutoModel" in config.get("auto_map", {}):
            cls = hf.AutoModel
        if cls is None:
            raise RuntimeError("No image-text generation class available in this environment")
        direct_cuda = find_spec("accelerate") is None
        if direct_cuda:
            if args.device_map != "single" or args.cpu_offload_gib or config.get("quantization_config"):
                raise RuntimeError("Sharded, CPU-offload and quantized profiles require accelerate")
            kwargs.pop("device_map")
        self.model = cls.from_pretrained(str(snapshot), **kwargs).eval()
        if direct_cuda:
            self.model.to(torch.device("cuda", 0))
        self.device_map = getattr(self.model, "hf_device_map", {"": 0})
        placements = set(str(value) for value in self.device_map.values())
        if "disk" in placements or ("cpu" in placements and not args.cpu_offload_gib):
            raise RuntimeError("Checkpoint cannot run within this explicitly requested placement")
        gpu_ranks = [int(value) for value in placements if value.isdigit()]
        if args.cpu_offload_gib and not gpu_ranks:
            raise RuntimeError("Offload profile needs at least one accelerator with resident layers")
        self.device = torch.device("cuda", min(gpu_ranks)) if args.cpu_offload_gib else self.model.device
        # Legacy LLaVA model cards explicitly cast floating inputs to the model dtype.
        # Recent Qwen and Gemma processors leave casting to the model's visual pathway.
        self.image_dtype = self.model.dtype if config.get("model_type", "").startswith("llava") else None
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.pad_id = self.processor.tokenizer.pad_token_id
        self.template = getattr(self.processor, "chat_template", None) or self.processor.tokenizer.chat_template
        if not self.template:
            raise RuntimeError("No official chat template found in this pinned snapshot")

    def prepare(self, rows):
        messages = []
        for row in rows:
            path = Path(row.get("image", ""))
            if not path.is_file():
                path = self.images / (row["grafico"] + ".png")
            content = [{"type": "image", "image": rgb_image(str(path))},
                       {"type": "text", "text": PROMPT.format(question=row["pergunta"], fmt=row["formato"])}]
            messages.append([{"role": "user", "content": content}])
        if self.ov15:
            # The model card uses the Qwen utility's resizing policy before its custom processor.
            from qwen_vl_utils import process_vision_info
            prompts = [self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                       for chat in messages]
            images, videos = process_vision_info(messages)
            return self.processor(text=prompts, images=images, videos=videos, padding=True, return_tensors="pt")
        values = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            padding=True, return_tensors="pt", return_dict=True,
        )
        if not any("pixel" in key or "image_embeds" in key for key in values):
            raise ValueError("Official processor returned no visual inputs")
        return values

    def generate(self, prepared):
        torch = self.torch
        options = {"do_sample": False, "num_beams": 1, "max_new_tokens": self.max_new_tokens,
                   "pad_token_id": self.pad_id, "return_dict_in_generate": False}
        # Only floating-point image tensors are cast by BatchFeature.to().
        with torch.inference_mode():
            cast = {"dtype": self.image_dtype} if self.image_dtype else {}
            inputs = prepared.to(self.device, non_blocking=True, **cast)
            generated = self.model.generate(**inputs, **options)
            ids = generated[:, inputs["input_ids"].shape[1]:].cpu().tolist()
        tokens = []
        for row in ids:
            end = next((i + 1 for i, token in enumerate(row) if token in self.eos), len(row))
            tokens.append(row[:end])
        texts = self.processor.batch_decode(tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)
        raw_text = self.processor.batch_decode(tokens, skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False)
        return [{"response": text, "response_with_special_tokens": raw,
                 "output_token_ids": seq, "output_tokens": len(seq),
                 "stop_reason": "eos" if seq and seq[-1] in self.eos else "length_or_custom_stop"}
                for text, raw, seq in zip(texts, raw_text, tokens)]

    def provenance(self):
        template_hash = hashlib.sha256(json.dumps(self.template, ensure_ascii=False,
                                                    sort_keys=True).encode()).hexdigest()
        return {"model_class": type(self.model).__name__, "processor_class": type(self.processor).__name__,
                "model_dtype": str(self.model.dtype), "device_map": self.device_map,
                "generation_config": self.model.generation_config.to_dict(),
                "template_sha256": template_hash}


class LegacyQwenVL:
    """Use the pinned Qwen-VL-Chat implementation of ChatML and its visual path tokens."""

    def __init__(self, args):
        from importlib import import_module
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not args.trust_remote_code:
            raise ValueError("Qwen-VL-Chat requires --trust-remote-code for its pinned official code")
        if args.batch_size != 1 or args.attention is not None or args.device_map != "single" or args.cpu_offload_gib:
            raise ValueError("The official legacy Qwen profile supports batch size 1 on one GPU")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for this inference profile")
        opts = {"trust_remote_code": True, "local_files_only": True}
        snapshot = str(args.snapshot.resolve(strict=True))
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, **opts)
        dtype_opts = {"bfloat16": {"bf16": True}, "float16": {"fp16": True}, "auto": {}}[args.dtype]
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, device_map={"": 0}, **opts, **dtype_opts).eval()
        self.helpers = import_module(type(self.model).__module__)
        self.max_new_tokens = args.max_new_tokens
        self.images = args.images
        self.torch = torch
        self.config = self.model.generation_config
        if self.config.chat_format != "chatml":
            raise ValueError("Unexpected Qwen-VL generation template")

    def prepare(self, rows):
        if len(rows) != 1:
            raise ValueError("Qwen-VL-Chat requires one question per batch")
        row = rows[0]
        path = Path(row.get("image", ""))
        if not path.is_file():
            path = self.images / (row["grafico"] + ".png")
        query = self.tokenizer.from_list_format([
            {"image": str(path.resolve(strict=True))},
            {"text": PROMPT.format(question=row["pergunta"], fmt=row["formato"])}])
        text, ids = self.helpers.make_context(
            self.tokenizer, query, history=[], system="You are a helpful assistant.",
            max_window_size=self.config.max_window_size, chat_format=self.config.chat_format)
        tensor = self.torch.tensor([ids])
        return {"input_ids": tensor, "attention_mask": self.torch.ones_like(tensor),
                "raw_text_len": len(text)}

    def generate(self, prepared):
        with self.torch.inference_mode():
            output = self.model.generate(
                prepared["input_ids"].to(self.model.device),
                stop_words_ids=self.helpers.get_stop_words_ids(self.config.chat_format, self.tokenizer),
                generation_config=self.config, do_sample=False, num_beams=1,
                return_dict_in_generate=False, max_new_tokens=self.max_new_tokens)
        length = prepared["input_ids"].shape[1]
        text = self.helpers.decode_tokens(
            output[0], self.tokenizer, raw_text_len=prepared["raw_text_len"],
            context_length=length, chat_format=self.config.chat_format, verbose=False, errors="replace")
        ids = output[0, length:].tolist()
        return [{"response": text, "output_token_ids": ids, "output_tokens": len(ids),
                 "stop_reason": "eos" if ids and ids[-1] == self.config.eos_token_id else "length_or_custom_stop"}]

    def provenance(self):
        return {"model_class": type(self.model).__name__, "processor_class": type(self.tokenizer).__name__,
                "model_dtype": str(self.model.dtype), "device_map": {"": 0}, "template": "official_make_context_chatml",
                "generation_config": self.model.generation_config.to_dict()}


def load_adapter(args):
    if args.model_id.lower() == "qwen/qwen-vl-chat":
        return LegacyQwenVL(args)
    return HFAdapter(args)
