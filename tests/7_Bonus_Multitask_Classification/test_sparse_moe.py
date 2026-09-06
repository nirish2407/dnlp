"""Unit tests for the Mixtral-style sparse Mixture-of-Experts encoder."""

import unittest

import torch

from bert import BertModel
from config import BertConfig
from moe import (
    SparseMoEBlock,
    collect_router_loss,
    convert_bert_to_moe,
    iter_moe_blocks,
    parse_layer_spec,
    reset_router_statistics,
    routing_report,
    set_masked_expert,
)


def tiny_bert(num_layers=4):
    """A small randomly initialised minBERT, enough to exercise the plumbing."""
    torch.manual_seed(11711)
    config = BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    # base_bert reads the plain attribute, which only from_pretrained sets.
    config.name_or_path = "tiny-bert"
    return BertModel(config)


def padded_batch(batch_size=3, seq_length=8, vocab_size=64):
    ids = torch.randint(1, vocab_size, (batch_size, seq_length))
    mask = torch.ones_like(ids)
    mask[0, seq_length // 2 :] = 0
    return ids, mask


class LayerSpecTests(unittest.TestCase):
    def test_supported_spellings(self):
        self.assertEqual(parse_layer_spec("all", 4), [0, 1, 2, 3])
        self.assertEqual(parse_layer_spec("top2", 12), [10, 11])
        self.assertEqual(parse_layer_spec("every3", 12), [2, 5, 8, 11])
        self.assertEqual(parse_layer_spec("0, 5,11", 12), [0, 5, 11])

    def test_out_of_range_specs_are_rejected(self):
        for spec in ("top13", "12", "-1", ""):
            with self.assertRaises(ValueError):
                parse_layer_spec(spec, 12)


class SparseRoutingTests(unittest.TestCase):
    def test_router_activates_exactly_top_k_experts_per_token(self):
        torch.manual_seed(0)
        block = SparseMoEBlock(
            hidden_size=32, intermediate_size=16, num_experts=6, top_k=2
        )
        hidden = torch.randn(2, 5, 32)
        output = block(hidden)
        self.assertEqual(output.shape, hidden.shape)

        summary = block.routing_summary()
        self.assertEqual(summary["routed_tokens"], 10)
        self.assertAlmostEqual(sum(summary["load_fraction"]), 1.0, places=5)
        self.assertAlmostEqual(sum(summary["mean_router_probability"]), 1.0, places=5)

    def test_padded_positions_are_never_routed(self):
        torch.manual_seed(0)
        block = SparseMoEBlock(
            hidden_size=32, intermediate_size=16, num_experts=4, top_k=2
        )
        hidden = torch.randn(2, 6, 32)
        mask = torch.ones(2, 6, dtype=torch.long)
        mask[1, 3:] = 0
        output = block(hidden, mask)

        self.assertEqual(block.routing_summary()["routed_tokens"], 9)
        self.assertTrue(torch.all(output[1, 3:] == 0))
        self.assertTrue(torch.any(output[1, :3] != 0))

    def test_single_expert_routing_reduces_to_that_expert(self):
        torch.manual_seed(0)
        block = SparseMoEBlock(
            hidden_size=32, intermediate_size=16, num_experts=3, top_k=1
        )
        block.expert_mask_bias[0] = float("-inf")
        block.expert_mask_bias[2] = float("-inf")
        hidden = torch.randn(2, 4, 32)
        expected = block.experts[1](hidden.reshape(-1, 32)).reshape(2, 4, 32)
        self.assertTrue(torch.allclose(block(hidden), expected, atol=1e-6))

    def test_load_balancing_loss_is_minimal_for_uniform_routing(self):
        block = SparseMoEBlock(
            hidden_size=8, intermediate_size=8, num_experts=4, top_k=1
        )
        block.train()
        balanced = torch.eye(4, 8).repeat(2, 1).unsqueeze(0)
        with torch.no_grad():
            block.router.weight.zero_()
            block.router.weight[:, :4] = torch.eye(4) * 20.0
        block(balanced)
        uniform_loss = float(block.pop_router_loss(1.0, 0.0))

        collapsed = torch.zeros(1, 8, 8)
        collapsed[:, :, 0] = 1.0
        block(collapsed)
        collapsed_loss = float(block.pop_router_loss(1.0, 0.0))

        self.assertAlmostEqual(uniform_loss, 1.0, places=4)
        self.assertGreater(collapsed_loss, uniform_loss)

    def test_router_state_is_averaged_over_forward_passes_and_reset(self):
        block = SparseMoEBlock(
            hidden_size=8, intermediate_size=8, num_experts=4, top_k=2
        )
        block.train()
        hidden = torch.randn(1, 4, 8)
        block(hidden)
        single = float(block.pop_router_loss(1.0, 0.0))
        self.assertIsNone(block.pop_router_loss(1.0, 0.0))

        block(hidden)
        block(hidden)
        self.assertAlmostEqual(float(block.pop_router_loss(1.0, 0.0)), single, places=5)

    def test_disabled_weights_return_no_router_loss(self):
        block = SparseMoEBlock(
            hidden_size=8, intermediate_size=8, num_experts=4, top_k=2
        )
        block.train()
        block(torch.randn(1, 4, 8))
        self.assertIsNone(block.pop_router_loss(0.0, 0.0))


class UpcyclingTests(unittest.TestCase):
    def test_upcycled_moe_reproduces_the_dense_model_exactly(self):
        bert = tiny_bert()
        bert.eval()
        ids, mask = padded_batch()
        with torch.no_grad():
            dense = bert(ids, mask)["pooler_output"]

        convert_bert_to_moe(bert, [2, 3], num_experts=4, top_k=2)
        bert.eval()
        with torch.no_grad():
            upcycled = bert(ids, mask)["pooler_output"]

        # Every expert is a copy of the pretrained feed-forward and the gates
        # sum to one, so the conversion is function preserving at step zero.
        self.assertTrue(torch.allclose(dense, upcycled, atol=1e-5))

    def test_conversion_removes_the_dense_feed_forward(self):
        bert = tiny_bert()
        convert_bert_to_moe(bert, [3], num_experts=4, top_k=2)
        self.assertIsNone(bert.bert_layers[3].interm_dense)
        self.assertIsNone(bert.bert_layers[3].out_dense)
        self.assertIsNotNone(bert.bert_layers[2].interm_dense)
        self.assertFalse(
            any("bert_layers.3.out_dense" in key for key in bert.state_dict())
        )

    def test_split_initialisation_keeps_the_dense_parameter_budget(self):
        bert = tiny_bert()
        before = sum(parameter.numel() for parameter in bert.parameters())
        convert_bert_to_moe(bert, [2, 3], num_experts=4, top_k=2, init="split")
        after = sum(parameter.numel() for parameter in bert.parameters())
        block = bert.bert_layers[3].moe
        self.assertEqual(block.intermediate_size, 64 // 4)
        # Only the routers and the replicated output biases are new.
        self.assertLess((after - before) / before, 0.01)

    def test_replicated_experts_multiply_the_parameter_count(self):
        bert = tiny_bert()
        before = sum(parameter.numel() for parameter in bert.parameters())
        convert_bert_to_moe(bert, [3], num_experts=4, top_k=2)
        after = sum(parameter.numel() for parameter in bert.parameters())
        feed_forward = 2 * 32 * 64 + 64 + 32
        self.assertAlmostEqual(after - before, 3 * feed_forward + 32 * 4, delta=8)

    def test_incompatible_initialisation_options_are_rejected(self):
        with self.assertRaises(ValueError):
            convert_bert_to_moe(
                tiny_bert(), [3], num_experts=4, activation="swiglu", init="upcycle"
            )
        with self.assertRaises(ValueError):
            convert_bert_to_moe(tiny_bert(), [3], num_experts=5, init="split")
        with self.assertRaises(ValueError):
            convert_bert_to_moe(
                tiny_bert(), [3], num_experts=4, expert_intermediate=17
            )


class EncoderIntegrationTests(unittest.TestCase):
    def test_router_losses_reach_every_router_parameter(self):
        bert = tiny_bert()
        convert_bert_to_moe(bert, [2, 3], num_experts=4, top_k=2)
        bert.train()
        ids, mask = padded_batch()
        pooled = bert(ids, mask)["pooler_output"]
        router_loss = collect_router_loss(bert, aux_weight=0.01, z_weight=0.001)
        self.assertIsNotNone(router_loss)
        (pooled.sum() + router_loss).backward()
        for _, block in iter_moe_blocks(bert):
            self.assertIsNotNone(block.router.weight.grad)
            self.assertGreater(float(block.router.weight.grad.abs().sum()), 0.0)
        self.assertIsNone(collect_router_loss(bert, 0.01, 0.001))

    def test_masked_expert_receives_no_tokens_and_is_restored(self):
        bert = tiny_bert()
        convert_bert_to_moe(bert, [2, 3], num_experts=4, top_k=2)
        bert.eval()
        ids, mask = padded_batch()

        set_masked_expert(bert, 1)
        reset_router_statistics(bert)
        with torch.no_grad():
            bert(ids, mask)
        for summary in routing_report(bert).values():
            self.assertEqual(summary["load_fraction"][1], 0.0)
            self.assertAlmostEqual(sum(summary["load_fraction"]), 1.0, places=5)

        set_masked_expert(bert, None)
        reset_router_statistics(bert)
        with torch.no_grad():
            bert(ids, mask)
        self.assertGreater(
            max(
                summary["load_fraction"][1]
                for summary in routing_report(bert).values()
            ),
            0.0,
        )

    def test_routing_report_covers_every_converted_layer(self):
        bert = tiny_bert()
        convert_bert_to_moe(bert, [1, 3], num_experts=4, top_k=2)
        bert.eval()
        ids, mask = padded_batch()
        with torch.no_grad():
            bert(ids, mask)
        report = routing_report(bert)
        self.assertEqual(
            sorted(report), ["bert_layers.1.moe", "bert_layers.3.moe"]
        )
        for summary in report.values():
            self.assertIn("cls_load_fraction", summary)
            self.assertEqual(summary["routed_tokens"], int(mask.sum()))


if __name__ == "__main__":
    unittest.main()
