"""Unit tests for the Bonus Task D.2 schedules, adapters, and model wiring."""

import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from tests.report_tables import BONUS_TASK, load_task_module
from bert import BertModel
from config import BertConfig
from evaluation import _task_enabled
from moe import PostEncoderRouter, iter_moe_blocks
from multitask_classifier import MultitaskBERT
from multitask_training import build_epoch_schedule, train_multitask_v2

source_paths = load_task_module(
    BONUS_TASK, "multitask_final_inference"
).source_paths


class _Dataset:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class _Loader:
    def __init__(self, rows, batches):
        self.dataset = _Dataset(rows)
        self.batches = batches

    def __len__(self):
        return self.batches


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.loaders = {
            "qqp": _Loader(rows=135134, batches=4223),
            "sst": _Loader(rows=7898, batches=247),
            "sts": _Loader(rows=5719, batches=179),
        }
        self.base = dict(mt_updates_per_epoch=0, mt_sampling_alpha=0.5, seed=11711)

    def _args(self, schedule):
        return SimpleNamespace(mt_schedule=schedule, **self.base)

    def test_all_samplers_use_the_same_natural_update_budget(self):
        expected = sum(len(loader) for loader in self.loaders.values())
        for schedule in ("proportional", "sqrt", "uniform", "roundrobin"):
            tasks = build_epoch_schedule(
                ("sst", "qqp", "sts"), self.loaders, self._args(schedule), epoch=0
            )
            self.assertEqual(len(tasks), expected)

    def test_proportional_schedule_uses_each_natural_batch_once(self):
        tasks = build_epoch_schedule(
            ("sst", "qqp", "sts"), self.loaders, self._args("proportional"), epoch=0
        )
        for task, loader in self.loaders.items():
            self.assertEqual(tasks.count(task), len(loader))

    def test_sqrt_sampler_increases_small_task_share(self):
        tasks = build_epoch_schedule(
            ("sst", "qqp", "sts"), self.loaders, self._args("sqrt"), epoch=0
        )
        qqp_share = tasks.count("qqp") / len(tasks)
        self.assertGreater(qqp_share, 0.60)
        self.assertLess(qqp_share, 0.75)


class PooledAdapterTests(unittest.TestCase):
    """The dense example-level Mixture-of-Experts controls (Ma et al., 2018)."""

    def test_all_router_controls_preserve_shape(self):
        hidden = torch.randn(3, 768)
        for architecture in ("expert1", "dense", "omoe", "mmoe"):
            router = PostEncoderRouter(
                architecture=architecture,
                hidden_size=768,
                expert_hidden=192,
                num_experts=4,
                dense_hidden=768,
                dropout_prob=0.0,
            )
            self.assertEqual(router(hidden, "qqp").shape, hidden.shape)

    def test_mmoe_has_normalized_task_specific_gates(self):
        router = PostEncoderRouter(
            architecture="mmoe",
            hidden_size=768,
            expert_hidden=192,
            num_experts=4,
            dense_hidden=768,
            dropout_prob=0.0,
        )
        hidden = torch.randn(5, 768)
        weights = router.gate_weights(hidden, "sts")
        self.assertEqual(weights.shape, (5, 4))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(5), atol=1e-6))
        self.assertIsNot(router.task_gates["qqp"], router.task_gates["sts"])

        router.disabled_expert = 2
        masked = router.gate_weights(hidden, "sts")
        self.assertTrue(torch.allclose(masked[:, 2], torch.zeros(5), atol=1e-7))
        self.assertTrue(torch.allclose(masked.sum(dim=-1), torch.ones(5), atol=1e-6))


class _FakeBert(torch.nn.Module):
    """Stands in for the pretrained encoder in the head-shape tests."""

    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(1, 768)

    def forward(self, input_ids, attention_mask, token_type_ids=None,
                output_hidden_states=False):
        # The cosine STS head mean-pools last_hidden_state instead of reading
        # pooler_output, so the stub has to carry both.
        pooled = self.projection(input_ids[:, :1].float())
        hidden = self.projection(input_ids[..., None].float())
        output = {"pooler_output": pooled, "last_hidden_state": hidden}
        if output_hidden_states:
            output["hidden_states"] = [hidden] * 12
        return output


def _small_bert():
    """A real but tiny minBERT with BERT-base width, so the heads still fit."""
    torch.manual_seed(11711)
    config = BertConfig(
        vocab_size=64,
        hidden_size=768,
        num_hidden_layers=2,
        num_attention_heads=12,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    config.name_or_path = "tiny-bert"
    return BertModel(config)


class MultitaskModelTests(unittest.TestCase):
    def _config(self, architecture="mmoe", **overrides):
        config = SimpleNamespace(
            local_files_only=True,
            option="finetune",
            hidden_dropout_prob=0.0,
            task="multitask",
            para_mode="cross",
            sts_mode="cross",
            sts_mean=2.5,
            sts_std=1.25,
            mt_arch=architecture,
            mt_num_experts=4,
            mt_expert_hidden=192,
            mt_dense_hidden=768,
            # SST/QQP/STS models carry no ETPC heads.
            build_etpc_heads=False,
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    @mock.patch(
        "multitask_classifier.BertModel.from_pretrained",
        side_effect=lambda *args, **kwargs: _FakeBert(),
    )
    def test_three_heads_and_mmoe_preserve_expected_shapes(self, _):
        model = MultitaskBERT(self._config())
        ids = torch.ones(2, 5, dtype=torch.long)
        mask = torch.ones_like(ids)
        token_types = torch.zeros_like(ids)
        self.assertEqual(model.predict_sentiment(ids, mask).shape, (2, 5))
        self.assertEqual(
            model.predict_paraphrase(ids, mask, ids, mask, token_types).shape, (2, 1)
        )
        self.assertEqual(
            model.predict_similarity(ids, mask, ids, mask, token_types).shape, (2, 1)
        )

    @mock.patch(
        "multitask_classifier.BertModel.from_pretrained",
        side_effect=lambda *args, **kwargs: _FakeBert(),
    )
    def test_cosine_sts_head_is_parameter_free_and_in_range(self, _):
        """The single-task STS head must stay on the [0, 5] label scale."""
        config = self._config(architecture="shared", task="sts", sts_mode="cosine")
        model = MultitaskBERT(config)
        self.assertIsNone(
            model.similarity_classifier,
            "the cosine head must not allocate a learned projection",
        )
        ids_a = torch.ones(3, 5, dtype=torch.long)
        ids_b = torch.full((3, 5), 2, dtype=torch.long)
        mask = torch.ones_like(ids_a)
        scores = model.predict_similarity(ids_a, mask, ids_b, mask)
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(torch.all(scores >= 0.0) and torch.all(scores <= 5.0))
        # Cosine similarity is symmetric, so the head cannot depend on order.
        flipped = model.predict_similarity(ids_b, mask, ids_a, mask)
        self.assertTrue(torch.allclose(scores, flipped, atol=1e-6))
        # An identical pair must sit at the top of the scale.
        same = model.predict_similarity(ids_a, mask, ids_a, mask)
        self.assertTrue(torch.allclose(same, torch.full((3,), 5.0), atol=1e-4))

    @mock.patch(
        "multitask_classifier.BertModel.from_pretrained",
        side_effect=lambda *args, **kwargs: _small_bert(),
    )
    def test_sparse_moe_model_routes_and_reloads_strictly(self, _):
        config = self._config(
            architecture="smoe",
            moe_layers="top1",
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate=None,
            moe_expert_act="gelu",
            moe_init="upcycle",
            moe_jitter=0.0,
        )
        model = MultitaskBERT(config)
        self.assertEqual(model.moe_layers, (1,))
        self.assertEqual(len(list(iter_moe_blocks(model))), 1)

        ids = torch.randint(1, 64, (2, 6))
        mask = torch.ones_like(ids)
        mask[1, 4:] = 0
        token_types = torch.zeros_like(ids)
        self.assertEqual(model.predict_sentiment(ids, mask).shape, (2, 5))
        self.assertEqual(
            model.predict_paraphrase(ids, mask, ids, mask, token_types).shape, (2, 1)
        )

        # A checkpoint of a converted model must reload without surprises.
        clone = MultitaskBERT(config)
        clone.load_state_dict(model.state_dict(), strict=True)

    @mock.patch(
        "multitask_classifier.BertModel.from_pretrained",
        side_effect=lambda *args, **kwargs: _FakeBert(),
    )
    def test_legacy_qqp_configuration_adds_no_new_checkpoint_parameters(self, _):
        # A config with no `task` now means the original multitask model, which
        # had a sentiment head. A Part 1 QQP checkpoint is reached by naming the
        # task explicitly, which infer_checkpoint_config does from the stored
        # parameters. See tests/test_shared_code_compatibility.py.
        config = SimpleNamespace(
            local_files_only=True,
            option="finetune",
            hidden_dropout_prob=0.1,
            para_mode="cross",
            task="qqp",
            # A Part 1 QQP checkpoint holds no ETPC heads.
            build_etpc_heads=False,
        )
        first = MultitaskBERT(config)
        second = MultitaskBERT(config)
        second.load_state_dict(first.state_dict(), strict=True)
        keys = set(first.state_dict())
        self.assertFalse(any(key.startswith("sentiment_classifier") for key in keys))
        self.assertFalse(any(key.startswith("similarity_classifier") for key in keys))
        self.assertFalse(any(key.startswith("router") for key in keys))
        self.assertFalse(any(".moe." in key for key in keys))
        self.assertFalse(
            any(key.startswith("paraphrase_type_classifier") for key in keys)
        )


class BonusEngineConfigTest(unittest.TestCase):
    def test_the_engine_does_not_build_the_etpc_heads(self):
        """This engine trains SST/QQP/STS, so its checkpoints must not carry
        the ETPC heads: they would be saved at their initial values."""
        source = inspect.getsource(train_multitask_v2)
        self.assertIn("build_etpc_heads=False", source)

    def test_a_config_without_the_flag_would_carry_them(self):
        """Why the line above is needed: the heads are opt-out, not opt-in."""
        config = self._bonus_config()
        del config.build_etpc_heads
        with mock.patch(
            "multitask_classifier.BertModel.from_pretrained",
            side_effect=lambda *args, **kwargs: _FakeBert(),
        ):
            model = MultitaskBERT(config)
        self.assertTrue(
            any(k.startswith("paraphrase_type") for k in model.state_dict())
        )

    def _bonus_config(self):
        return SimpleNamespace(
            local_files_only=True,
            option="finetune",
            hidden_dropout_prob=0.0,
            hidden_size=768,
            task="multitask",
            para_mode="cross",
            sts_mode="cross",
            sts_mean=2.5,
            sts_std=1.25,
            mt_arch="shared",
            build_etpc_heads=False,
        )


class EvaluationSafetyTests(unittest.TestCase):
    def test_multitask_never_enables_etpc(self):
        active = ("sst", "qqp", "sts")
        self.assertTrue(_task_enabled("multitask", "qqp", active))
        self.assertFalse(_task_enabled("multitask", "etpc", active))
        self.assertFalse(_task_enabled("multitask", "sts", ("sst", "qqp")))

    def test_bonus_inference_falls_back_when_saved_path_is_none(self):
        paths = source_paths(SimpleNamespace(sst_test=None), "test")
        self.assertEqual(paths["sst"], "data/sst-sentiment-test-student.csv")
        self.assertEqual(paths["qqp"], "data/quora-paraphrase-test-student.csv")


if __name__ == "__main__":
    unittest.main()
