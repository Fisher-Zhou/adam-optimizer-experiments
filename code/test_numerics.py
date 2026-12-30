"""Checks that could invalidate the scientific conclusions if they failed."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

MODULE = Path(__file__).with_name("toy_experiments.py")
spec = importlib.util.spec_from_file_location("toy_experiments", MODULE) if MODULE.exists() else None
toy = importlib.util.module_from_spec(spec) if spec else None
if spec:
    spec.loader.exec_module(toy)


class NumericalChecks(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(toy, "The experiment implementation is not present yet")

    def test_adam_updates_match_pytorch_including_amsgrad(self):
        rng = np.random.default_rng(52)
        grads = rng.normal(size=(31, 3)) * np.array([0.1, 1.0, 10.0])
        for amsgrad in (False, True):
            initial = np.array([0.2, -0.7, 1.1])
            parameter = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([parameter], lr=0.013, betas=(0.8, 0.91), eps=1e-7, amsgrad=amsgrad)
            reference = initial.copy()
            state = toy.AdamState(3, beta1=0.8, beta2=0.91, eps=1e-7, amsgrad=amsgrad)
            for grad in grads:
                parameter.grad = torch.tensor(grad, dtype=torch.float64)
                opt.step()
                reference, _ = state.step(reference, grad, 0.013)
                np.testing.assert_allclose(reference, parameter.detach().numpy(), rtol=2e-13, atol=2e-13)

    def test_analytic_memory_reversal_and_actual_projected_paths(self):
        v, direction = toy.periodic_moments(0.1)
        np.testing.assert_allclose(v, [8.207207207207208, 1.7207207207207207, 1.072072072072072], rtol=1e-13)
        self.assertLess(float(direction.sum()), -0.68)
        adam = toy.counterexample_run(steps=30000, beta2=0.1, amsgrad=False)
        ams = toy.counterexample_run(steps=30000, beta2=0.1, amsgrad=True)
        self.assertGreater(float(adam["x"][-1]), 0.995)
        self.assertLess(float(ams["x"][-1]), -0.995)
        self.assertGreater(float(adam["regret_mean"][-1]), 0.6)
        self.assertLess(float(ams["regret_mean"][-1]), 0.1)

    def test_sgd_is_rotation_equivariant_but_adam_is_not(self):
        angle = np.pi / 5
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        hessian = np.diag([1.0, 100.0])
        initial = np.array([1.7, 2.1])
        for method in ("sgdm", "adam"):
            a = toy.quadratic_run(hessian, initial, method, 0.002 if method == "sgdm" else 0.03, steps=150)
            b = toy.quadratic_run(rotation @ hessian @ rotation.T, rotation @ initial, method, 0.002 if method == "sgdm" else 0.03, steps=150)
            error = np.max(np.abs(a["x"] - b["x"] @ rotation))
            if method == "sgdm":
                self.assertLess(error, 1e-10)
            else:
                self.assertGreater(error, 1e-3)

    def test_fixed_gradient_rescaling_invariance_with_zero_epsilon(self):
        rng = np.random.default_rng(9)
        a = toy.AdamState(2, eps=0.0)
        b = toy.AdamState(2, eps=0.0)
        x = np.zeros(2)
        y = np.zeros(2)
        for gradient in rng.normal(size=(40, 2)):
            x, _ = a.step(x, gradient, 0.1)
            y, _ = b.step(y, gradient * [0.02, 500.0], 0.1)
            np.testing.assert_allclose(x, y, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
