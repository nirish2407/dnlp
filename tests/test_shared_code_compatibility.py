"""Guard the code shared with the other task owners.

`multitask_classifier.py`, `bert.py`, `datasets.py` and `evaluation.py` are used
by every BERT task in this repository, not only by QQP and the multitask bonus.
The Part 2 work added a second training engine and made the model's heads
task-conditional; both changes can silently break the SST, STS and ETPC owners.
These tests pin the compatibility guarantees:

* the original training loop is still present and still the default,
* a checkpoint written before the heads became task-conditional still loads,
* the Part 2 engine is still reachable behind ``--engine v2``.
"""

import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import multitask_classifier as mc
from multitask_classifier import MultitaskBERT


def legacy_config(**overrides):
    """The five-key config the original training loop wrote into checkpoints."""
    config = dict(
        hidden_dropout_prob=0.1,
        hidden_size=768,
        data_dir=".",
        option="finetune",
        local_files_only=True,
        # The original loop predates the ETPC heads, so its checkpoints hold
        # none. infer_checkpoint_config sets this the same way in production.
        build_etpc_heads=False,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


class _TinyBert(torch.nn.Module):
    """Stand-in for the pretrained encoder, so no weights are downloaded."""

    def __init__(self, hidden=768):
        super().__init__()
        self.hidden = hidden
        self.bert_layers = torch.nn.ModuleList()

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        pooled = torch.ones(input_ids.size(0), self.hidden)
        return {"pooler_output": pooled,
                "last_hidden_state": pooled.unsqueeze(1).expand(-1, input_ids.size(1), -1)}


def build(config):
    with mock.patch("multitask_classifier.BertModel.from_pretrained",
                    side_effect=lambda *a, **k: _TinyBert()):
        return MultitaskBERT(config)


class EngineSelectionTest(unittest.TestCase):
    def test_legacy_is_the_default_engine(self):
        source = inspect.getsource(mc.get_args)
        self.assertIn('"--engine"', source)
        self.assertIn('default="legacy"', source)

    def test_both_engines_exist_and_are_distinct(self):
        self.assertTrue(callable(mc.train_multitask))
        self.assertTrue(callable(mc.train_multitask_v2_entry))
        self.assertTrue(callable(mc.run_training))
        legacy_src = inspect.getsource(mc.train_multitask)
        # The original loop builds its own dataloaders and optimiser inline.
        self.assertIn("DataLoader(", legacy_src)
        self.assertIn("AdamW(model.parameters(), lr=lr)", legacy_src)
        # It must not have been quietly replaced by a delegation.
        self.assertNotIn("train_multitask_v2", legacy_src)

    def test_legacy_loop_ignores_the_part2_training_knobs(self):
        """Their reported numbers depend on plain AdamW with no scheduler."""
        legacy_src = inspect.getsource(mc.train_multitask)
        for knob in ("weight_decay", "warmup_ratio", "early_stop_patience",
                     "rdrop_alpha", "paws_ratio", "mt_schedule"):
            with self.subTest(knob=knob):
                self.assertNotIn(knob, legacy_src)

    def test_multitask_requires_the_v2_engine(self):
        args = SimpleNamespace(engine="legacy", task="multitask")
        with self.assertRaises(SystemExit):
            mc.run_training(args)


class LegacyCheckpointTest(unittest.TestCase):
    """A config with no `task` key predates the task-conditional heads."""

    def test_legacy_config_rebuilds_the_original_head_set(self):
        model = build(legacy_config())
        self.assertTrue(model.legacy)
        self.assertEqual(model.para_mode, "bi")
        self.assertEqual(model.sts_mode, "cosine")
        self.assertIsNotNone(model.sentiment_classifier)
        self.assertIsNone(model.similarity_classifier)
        self.assertEqual(model.paraphrase_classifier.in_features, 768 * 2)

    def test_state_dict_matches_the_original_model_exactly(self):
        keys = {k for k in build(legacy_config()).state_dict() if "classifier" in k}
        self.assertEqual(
            keys,
            {"paraphrase_classifier.weight", "paraphrase_classifier.bias",
             "sentiment_classifier.weight", "sentiment_classifier.bias"},
        )

    def test_a_legacy_checkpoint_loads_strictly(self):
        source = build(legacy_config())
        target = build(legacy_config())
        target.load_state_dict(source.state_dict())  # strict=True by default

    def test_all_three_legacy_heads_run(self):
        model = build(legacy_config())
        ids = torch.ones(2, 6, dtype=torch.long)
        mask = torch.ones_like(ids)
        self.assertEqual(model.predict_sentiment(ids, mask).shape, (2, 5))
        self.assertEqual(model.predict_paraphrase(ids, mask, ids, mask).shape, (2, 1))
        similarity = model.predict_similarity(ids, mask, ids, mask)
        self.assertEqual(similarity.shape, (2,))
        self.assertTrue(bool((similarity >= 0).all() and (similarity <= 5).all()))

    def test_part2_configs_are_unaffected(self):
        model = build(legacy_config(task="multitask", para_mode="cross",
                                    sts_mode="cross", sts_mean=2.5, sts_std=1.25))
        self.assertFalse(model.legacy)
        self.assertIsNotNone(model.sentiment_classifier)
        self.assertIsNotNone(model.similarity_classifier)
        self.assertEqual(model.paraphrase_classifier.in_features, 768)


class CheckpointConfigInferenceTest(unittest.TestCase):
    """Two different models share the same five-key config.

    The Part 1 QQP model had only a paraphrase head; the original multitask
    model also had a sentiment head. `infer_checkpoint_config` tells them apart
    by reading the stored parameters instead of the config.
    """

    @staticmethod
    def saved(head_keys, **config_fields):
        shapes = {
            "paraphrase_classifier.weight": (1, 1536),
            "paraphrase_classifier.bias": (1,),
            "sentiment_classifier.weight": (5, 768),
            "sentiment_classifier.bias": (5,),
            "similarity_classifier.weight": (1, 768),
            "similarity_classifier.bias": (1,),
        }
        return {
            "model_config": legacy_config(**config_fields),
            "model": {k: torch.zeros(shapes[k]) for k in head_keys},
        }

    def test_part1_qqp_checkpoint_is_recognised(self):
        config = mc.infer_checkpoint_config(self.saved(
            ["paraphrase_classifier.weight", "paraphrase_classifier.bias"]))
        self.assertEqual(config.task, "qqp")
        self.assertEqual(config.para_mode, "bi")

    def test_original_multitask_checkpoint_keeps_its_sentiment_head(self):
        config = mc.infer_checkpoint_config(self.saved(
            ["paraphrase_classifier.weight", "paraphrase_classifier.bias",
             "sentiment_classifier.weight", "sentiment_classifier.bias"]))
        self.assertEqual(config.task, "sst")
        self.assertEqual(config.sts_mode, "cosine")

    def test_a_config_that_already_names_its_task_is_untouched(self):
        saved = self.saved(["paraphrase_classifier.weight"], task="multitask",
                           para_mode="cross", sts_mode="cross")
        config = mc.infer_checkpoint_config(saved)
        self.assertEqual(config.task, "multitask")
        self.assertEqual(config.para_mode, "cross")

    def test_inferred_configs_rebuild_a_loadable_model(self):
        for name, keys in [
            ("part 1 qqp", ["paraphrase_classifier.weight", "paraphrase_classifier.bias"]),
            ("original multitask", ["paraphrase_classifier.weight", "paraphrase_classifier.bias",
                                    "sentiment_classifier.weight", "sentiment_classifier.bias"]),
        ]:
            with self.subTest(checkpoint=name):
                saved = self.saved(keys)
                model = build(mc.infer_checkpoint_config(saved))
                stored = {k for k in model.state_dict() if "classifier" in k}
                self.assertEqual(stored, set(keys))


if __name__ == "__main__":
    unittest.main()
