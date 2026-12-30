"""Behavioral checks for the controlled language-model experiment."""

import importlib
from pathlib import Path
import sys
import tempfile
import unittest

import torch


CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
torch.set_num_threads(2)


class LanguageModelChecks(unittest.TestCase):
    def module(self):
        self.assertTrue((CODE / "lm_experiment.py").is_file(), "LM experiment is not implemented")
        return importlib.import_module("lm_experiment")

    def tiny_model(self, lm):
        return lm.create_model(
            vocab_size=17,
            seed=11,
            device="cpu",
            n_layer=1,
            n_head=2,
            n_embd=32,
            context=8,
        )

    def test_future_tokens_do_not_change_past_predictions(self):
        """Removing the causal mask would change the prefix logits."""
        lm = self.module()
        model = self.tiny_model(lm).eval()
        original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        changed = original.clone()
        changed[:, 4:] = torch.tensor([[12, 13, 14, 15]])
        with torch.no_grad():
            a, _ = model(original, original)
            b, _ = model(changed, changed)
        torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-6, rtol=0)
        self.assertGreater(float((a[:, 4:] - b[:, 4:]).abs().max()), 1e-5)

    def test_batches_and_targets_stay_inside_each_split(self):
        """Sampling globally then splitting would leak boundary targets."""
        lm = self.module()
        splits = lm.split_tokens(torch.arange(1000))
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 900, "val": 50, "test": 50})
        expected = {"train": (0, 899), "val": (900, 949), "test": (950, 999)}
        for name, tokens in splits.items():
            rng = torch.Generator().manual_seed(123)
            x, y = lm.sample_batch(tokens, rng, batch_size=128, context=8, device="cpu")
            lo, hi = expected[name]
            self.assertGreaterEqual(int(x.min()), lo)
            self.assertLessEqual(int(y.max()), hi)
            torch.testing.assert_close(y, x + 1)
            torch.testing.assert_close(x[:, 1:], x[:, :-1] + 1)

    def test_evaluation_does_not_change_paired_training_batches(self):
        """Using the training generator during evaluation would break pairing."""
        lm = self.module()
        tokens = torch.arange(1024) % 17
        left = torch.Generator().manual_seed(23)
        right = torch.Generator().manual_seed(23)
        a, _ = lm.sample_batch(tokens, left, 4, 8, "cpu")
        b, _ = lm.sample_batch(tokens, right, 4, 8, "cpu")
        torch.testing.assert_close(a, b)
        state = left.get_state().clone()
        batches = lm.make_eval_batches(tokens, context=8, batch_size=4, batches=3, seed=71)
        metrics = lm.evaluate(self.tiny_model(lm), batches, "cpu")
        self.assertTrue(torch.isfinite(torch.tensor(metrics["ce"])))
        self.assertTrue(torch.equal(state, left.get_state()))
        a, _ = lm.sample_batch(tokens, left, 4, 8, "cpu")
        b, _ = lm.sample_batch(tokens, right, 4, 8, "cpu")
        torch.testing.assert_close(a, b)

    def test_only_matrix_parameters_receive_weight_decay(self):
        """Including LayerNorm weights in decay would violate the experiment."""
        lm = self.module()
        model = self.tiny_model(lm)
        optimizer, names = lm.make_optimizer(model, "adamw", lr=0.001, decay=0.1)
        by_name = dict(model.named_parameters())
        self.assertIn("transformer.wte.weight", names["decay"])
        self.assertIn("transformer.wpe.weight", names["decay"])
        self.assertTrue(all(by_name[n].ndim >= 2 for n in names["decay"]))
        self.assertTrue(all(by_name[n].ndim < 2 for n in names["no_decay"]))
        grouped = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len({id(p) for p in grouped}), len(grouped))
        self.assertEqual({id(p) for p in model.parameters()}, {id(p) for p in grouped})

    def test_resuming_preserves_the_original_training_environment(self):
        """A new machine summarizing old runs must not relabel their hardware."""
        lm = self.module()
        record = getattr(lm, "record_environment", None)
        self.assertTrue(callable(record), "The original environment must be preserved on resume")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "environment.json"
            record(path, {"device": "original_gpu", "torch": "2.3.0"})
            original_bytes = path.read_bytes()
            record(path, {"device": "different_cpu", "torch": "another_build"})
            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(lm.read_json(path)["device"], "original_gpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
