"""Small CPU checks for the actual training objective. No pretrained model is needed."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from trainer.objective import conditional_kl, fuse_teacher


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class ObjectiveTests(unittest.TestCase):
    def test_fusion_and_ablations(self):
        base = torch.tensor([0.2, 0.3, 0.5])
        rec = torch.tensor([0.1, 0.6, 0.3])
        res = torch.tensor([0.4, 0.4, 0.2])
        inputs = base.log(), rec.log(), res.log()
        a, b = 0.5 * rec + 0.5 * base, 0.7 * res + 0.3 * base
        torch.testing.assert_close(fuse_teacher(*inputs).exp(), a * b / base)
        torch.testing.assert_close(fuse_teacher(*inputs, lambda_res=0).exp(), a)
        torch.testing.assert_close(fuse_teacher(*inputs, lambda_rec=0).exp(), b)
        torch.testing.assert_close(fuse_teacher(*inputs, mode="poe_no_base").exp(), a * b)
        self.assertTrue(fuse_teacher(torch.full_like(base, -1000), *inputs[1:]).isfinite().all())

    def test_top_k_kl_and_mask(self):
        scores = torch.tensor([[[0.6, 0.3, 0.1]] * 3]).log()
        student = torch.tensor([[[0., 0., 8.], [-30., 30., 0.], [2., 4., 3.]]], requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        loss = conditional_kl(student, scores, valid, top_k=2, temperature=1)
        p = torch.tensor([2 / 3, 1 / 3])
        expected = ((p * (p / 0.5).log()).sum() + 1) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertLess(student.grad[0, 0, 0], 0)
        self.assertEqual(student.grad[0, 0, 2], 0)
        self.assertEqual(student.grad[0, 1:].abs().sum(), 0)
        with self.assertRaises(ValueError):
            conditional_kl(student, scores, ~torch.ones_like(valid), top_k=2)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_padding_and_completion_alignment(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from trainer.iasd_trainer import continuation_logits, rollout_inputs

        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, head_dim=8,
            num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1,
        )).eval()
        ids = torch.tensor([[0, 0, 7], [8, 9, 10]])
        contexts = (ids, ids.ne(0))
        prompts, limits = rollout_inputs({"base": contexts}, max_length=5, max_completion=3)
        self.assertEqual(prompts[0]["prompt_token_ids"], [7])
        self.assertEqual(limits, [3, 2])
        tokens = torch.tensor([[11, 12, 0], [13, 14, 0]])
        valid = torch.tensor([[True, True, True], [True, True, False]])
        with torch.no_grad():
            logits = continuation_logits(model, contexts, tokens, valid)
            for i in range(2):
                prefix = ids[i, ids[i].ne(0)]
                seq = torch.cat([prefix, tokens[i, valid[i]]])
                single = model(seq[None, :]).logits[0, len(prefix) - 1:-1]
                torch.testing.assert_close(logits[i, valid[i]], single, atol=1e-6, rtol=1e-5)
