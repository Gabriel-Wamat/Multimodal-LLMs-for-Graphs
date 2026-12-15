from base64 import b64decode
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from v2 import visual_cache_probe as probe
from v2.data import XLS_HASH, ZIP_HASH
from v2.visual_cache_probe import CacheSlot, compare_rows, schedule, verify_sample


def prediction(qid):
    return {
        "id": qid,
        "input_ids_hash": "input-" + qid,
        "position_ids_hash": "position-" + qid,
        "visual_input_sha256": "image-" + qid,
        "response": "dez",
        "response_with_special_tokens": "dez<eos>",
        "output_token_ids": [10, 19],
    }


class VisualCacheProbeTests(unittest.TestCase):
    def test_passing_smoke_cannot_cross_models_revisions_or_profile_identities(self):
        with TemporaryDirectory() as name:
            for slug, spec in probe.PROFILES.items():
                folder = Path(name)/slug
                folder.mkdir()
                identity = dict(slug=slug, campaign=spec['campaign'], model=spec['repo_id'], revision=spec['revision'],
                                probe_sha256=probe.file_sha(Path(probe.__file__)), profile_sha256='profile',
                                benchmark_items_sha256='sealed-846')
                def save(signature):
                    probe.atomic_json(folder/'run.json',dict(identity=signature,sample='smoke',n=24))
                    probe.atomic_json(folder/'metrics.json',dict(passed=True,mismatching_ids=[],historical_mismatching_ids=[]))
                    for variant in ('native','cached'):
                        (folder/(variant+'.jsonl')).write_text('{}\n')
                    files={f:probe.file_sha(folder/f) for f in ('run.json','metrics.json','native.jsonl','cached.jsonl')}
                    probe.atomic_json(folder/'complete.json',dict(identity=probe.digest(signature),sample='smoke',n=24,passed=True,files=files))
                save(identity)
                self.assertEqual(probe.previous_smoke(folder,identity,slug=slug),probe.digest(identity))
                other = next(s for s in probe.PROFILES if s != slug)
                with self.assertRaises(ValueError):
                    probe.previous_smoke(folder,slug=other)
                for key in ('profile_sha256','benchmark_items_sha256'):
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        probe.previous_smoke(folder,dict(identity, **{key:'different'}),slug=slug)
                for key in ('model','revision','campaign','probe_sha256'):
                    save(dict(identity, **{key:'different'}))
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        probe.previous_smoke(folder,slug=slug)

    def test_pass_order_is_counterbalanced(self):
        self.assertEqual(
            schedule(2),
            [(0, "native"), (0, "cached"), (1, "cached"), (1, "native")],
        )

    def test_parity_checks_each_observable_independently(self):
        oracle = [prediction("a"), prediction("b")]
        self.assertEqual(compare_rows(oracle, [dict(r) for r in oracle]), [])
        for key, value in [
            ("input_ids_hash", "alterado"),
            ("position_ids_hash", "alterado"),
            ("visual_input_sha256", "alterado"),
            ("response", "onze"),
            ("response_with_special_tokens", "dez"),
            ("output_token_ids", [10]),
        ]:
            with self.subTest(key=key):
                candidate = [dict(oracle[0]), {**oracle[1], key: value}]
                self.assertEqual(compare_rows(oracle, candidate), ["b"])

    def test_comparison_refuses_missing_extra_and_duplicate_questions(self):
        a, b = prediction("a"), prediction("b")
        for reference, candidate in [
            ([a, b], [a]),
            ([a], [a, b]),
            ([a, b], [a, a]),
            ([a, a], [a, b]),
            ([a, a], [a, a]),
        ]:
            with self.subTest(reference=reference, candidate=candidate), self.assertRaises(ValueError):
                compare_rows(reference, candidate)

    def test_same_visual_key_reuses_encoding_and_a_new_key_reencodes(self):
        slot = CacheSlot()
        first, second = object(), object()
        encode = Mock(side_effect=[first, second])
        self.assertIs(slot.get("graph-a", encode), first)
        self.assertIs(slot.get("graph-a", encode), first)
        self.assertIs(slot.get("graph-b", encode), second)
        self.assertIs(slot.get("graph-b", encode), second)
        self.assertEqual(encode.call_count, 2)

    def test_two_questions_use_one_cached_vision_call_and_keep_distinct_answers(self):
        class Vector(tuple):
            def __getitem__(self, index):
                if isinstance(index, Vector):
                    return Vector(v for v, keep in zip(self, index) if keep)
                return super().__getitem__(index)

            def bool(self):
                return self

            def tolist(self):
                return list(self)

            def to(self, *args, **kwargs):
                return self

            def detach(self):
                return self

        model = Mock()
        model.config = SimpleNamespace(model_type='qwen3_vl',vision_config=SimpleNamespace(deepstack_visual_indexes=[1,2,3]))
        deepstack = [(object(),) for _ in range(3)]
        observation = probe.Observer(model)
        self.addCleanup(observation.close)
        observe_forward = model.register_forward_pre_hook.call_args.args[0]
        observe_vision = model.model.visual.register_forward_hook.call_args.args[0]

        def prepare(rows):
            token = int(rows[0]["id"])
            return {
                "input_ids": [Vector((11, token))],
                "attention_mask": [Vector((1, 1))],
                "mm_token_type_ids": Vector((1, 0)),
                "pixel_values": Vector((31,)),
                "image_grid_thw": Vector((1, 1, 1)),
            }

        def encode(pixel_values, image_grid_thw, *, return_dict):
            self.assertTrue(return_dict)
            features = SimpleNamespace(pooler_output=(pixel_values, image_grid_thw), deepstack_features=deepstack)
            observe_vision(model.model.visual, (pixel_values,), features)
            return features

        def generate(inputs):
            if "pixel_values" in inputs:
                self.assertNotIn("mm_encoder_outputs", inputs)
                features = encode(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
            else:
                features = inputs["mm_encoder_outputs"]["image"]
            self.assertEqual(features.pooler_output, ((31,), (1, 1, 1)))
            self.assertIs(features.deepstack_features, deepstack)
            token = inputs["input_ids"][0][1]
            observe_forward(model, (), {"position_ids": Vector((0, token))})
            observe_forward(model, (), {"position_ids": Vector((token + 1,))})
            return [
                dict(
                    response=str(token),
                    response_with_special_tokens=f"{token}<eos>",
                    output_token_ids=[token, 19],
                )
            ]

        model.base_model.get_image_features = encode
        adapter = SimpleNamespace(model=model, device="dummy", prepare=prepare, generate=generate)
        runtime = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(synchronize=lambda: None))
        rows = [dict(id=str(token), image_sha256="same-graph") for token in (7, 8)]
        results = {}
        with patch.object(
            probe, "tensor_stamp", side_effect=lambda value, _: {"sha256": probe.digest(value)}
        ):
            for variant in ("native", "cached"):
                slot = CacheSlot()
                results[variant] = [
                    probe.question(row, variant, slot, adapter, observation, "same-scope", runtime)
                    for row in rows
                ]
            model.config.vision_config.deepstack_visual_indexes = [1,2,3,4]
            with self.assertRaisesRegex(ValueError,'DeepStack levels'):
                probe.question(rows[0],'cached',CacheSlot(),adapter,observation,'same-scope',runtime)
        native, cached = results["native"], results["cached"]
        self.assertEqual([r["encoder_calls"] for r in native], [1, 1])
        self.assertEqual([r["encoder_calls"] for r in cached], [1, 0])
        self.assertEqual([r["response"] for r in cached], ["7", "8"])
        self.assertEqual(
            [r["position_ids_hash"] for r in cached],
            [probe.digest({"sha256": probe.digest((0, token))}) for token in (7, 8)],
        )
        self.assertEqual(compare_rows(native, cached), [])

    def test_frozen_sample_verifies_the_exact_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            images = data / "images"
            images.mkdir(parents=True)
            image_info = {}
            rows = []
            png = b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
            )
            for side in ("A", "B"):
                graph = "BAR-00001-" + side
                image = images / (graph + ".png")
                image.write_bytes(png)
                image_sha = hashlib.sha256(image.read_bytes()).hexdigest()
                image_info[graph] = {"sha256": image_sha, "width": 1, "height": 1}
                for index in range(12):
                    rows.append(
                        {
                            "id": graph + "-Q" + str(index),
                            "grafico": graph,
                            "pergunta": "Qual é o valor?",
                            "formato": "número",
                            "par": 1,
                            "lado": side,
                            "faixa": "fácil",
                            "tipo": "Barras",
                            "image": image.relative_to(root).as_posix(),
                            "image_sha256": image_sha,
                        }
                    )
            sample = data / "smoke.jsonl"
            sample.write_text("".join(json.dumps(row) + "\n" for row in rows))
            index_path = data / "images.json"
            index_path.write_text(json.dumps(image_info))
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (sample, index_path)}
            (data / "manifest.json").write_text(
                json.dumps(
                    {
                        "dataset_sha256": ZIP_HASH,
                        "workbook_sha256": XLS_HASH,
                        "smoke_questions": len(rows),
                        "files": hashes,
                    }
                )
            )
            actual, path = verify_sample(root, "smoke")
            self.assertEqual(actual, rows)
            self.assertEqual(path, sample)
            image.write_bytes(png + b"modified")
            with self.assertRaises(ValueError):
                verify_sample(root, "smoke")
            image.write_bytes(png)
            sample.write_text(sample.read_text().replace("Qual", "qual", 1))
            with self.assertRaises(ValueError):
                verify_sample(root, "smoke")


if __name__ == "__main__":
    unittest.main()
