"""Mechanism experiments; NumPy updates are verified against torch.optim.Adam.

Run: python code/toy_experiments.py --out results_reproduction/toy
All learning-rate selection precedes evaluation on the five held-out starts.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class AdamState:
    def __init__(self, dimension, beta1=0.9, beta2=0.999, eps=1e-8, amsgrad=False):
        self.beta1, self.beta2, self.eps, self.amsgrad = beta1, beta2, eps, amsgrad
        self.m = np.zeros(dimension, dtype=np.float64)
        self.v = np.zeros(dimension, dtype=np.float64)
        self.vmax = np.zeros(dimension, dtype=np.float64)
        self.t = 0

    def step(self, x, gradient, lr):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
        self.vmax = np.maximum(self.vmax, self.v)
        second = self.vmax if self.amsgrad else self.v
        mhat = self.m / (1 - self.beta1**self.t)
        denominator = np.sqrt(second / (1 - self.beta2**self.t)) + self.eps
        direction = np.divide(mhat, denominator, out=np.zeros_like(mhat), where=denominator != 0)
        return x - lr * direction, {"direction": direction.copy(), "v": self.v.copy(), "denominator": denominator}


def periodic_moments(beta2):
    b = beta2
    first = (1 - b) * (9 + b * b + b) / (1 - b**3)
    values = np.array([first, b * first + (1 - b), b * (b * first + 1 - b) + 1 - b])
    return values, np.array([3.0, -1.0, -1.0]) / np.sqrt(values)


def counterexample_run(steps=30000, beta2=0.1, amsgrad=False):
    optimizer = AdamState(1, beta1=0.0, beta2=beta2, eps=1e-8, amsgrad=amsgrad)
    x = np.zeros(1)
    gradients = np.resize(np.array([3.0, -1.0, -1.0]), steps)
    record = {name: np.zeros(steps) for name in ("x", "v", "direction", "loss", "regret_mean")}
    cumulative_loss = 0.0
    cumulative_gradient = 0.0
    for i, g in enumerate(gradients):
        loss = g * x[0]
        cumulative_loss += loss
        cumulative_gradient += g
        record["loss"][i] = loss
        # min_{x in [-1,1]} sum_s g_s*x = -abs(sum_s g_s).
        record["regret_mean"][i] = (cumulative_loss + abs(cumulative_gradient)) / (i + 1)
        x, diagnostic = optimizer.step(x, np.array([g]), 0.1 / np.sqrt(i + 1))
        x = np.clip(x, -1.0, 1.0)
        record["x"][i] = x[0]
        record["v"][i] = diagnostic["v"][0]
        record["direction"][i] = diagnostic["direction"][0]
    return record


def quadratic_run(hessian, initial, method, lr, steps=1500):
    x = np.asarray(initial, dtype=np.float64).copy()
    optimizer = AdamState(len(x))
    momentum = np.zeros_like(x)
    positions = np.zeros((steps + 1, len(x)))
    positions[0] = x
    losses = np.zeros(steps + 1)
    losses[0] = 0.5 * x @ hessian @ x
    for i in range(steps):
        gradient = hessian @ x
        if method == "adam":
            x, _ = optimizer.step(x, gradient, lr)
        else:
            momentum = 0.9 * momentum + gradient
            x = x - lr * momentum
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > 1e40:
            positions[i + 1:] = np.inf
            losses[i + 1:] = np.inf
            break
        positions[i + 1] = x
        losses[i + 1] = 0.5 * x @ hessian @ x
    return {"x": positions, "loss": losses, "relative_loss": losses / losses[0]}


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    counter_rows, counter_data = [], {}
    for beta2 in (0.0, 0.1, 0.5, 0.9, 0.99, 0.999):
        for amsgrad in (False, True):
            record = counterexample_run(beta2=beta2, amsgrad=amsgrad)
            key = f"{'amsgrad' if amsgrad else 'adam'}_b2_{beta2}"
            for name, values in record.items():
                counter_data[key + "_" + name] = values
            _, direction = periodic_moments(beta2)
            counter_rows.append({"method": "AMSGrad" if amsgrad else "Adam", "beta2": beta2,
                                 "steps": len(record["x"]), "last_x": float(record["x"][-1]),
                                 "mean_regret": float(record["regret_mean"][-1]),
                                 "steady_period_direction_sum_adam": float(direction.sum())})
    save_csv(output / "counterexample_summary.csv", counter_rows)
    np.savez_compressed(output / "counterexample_traces.npz", **counter_data)
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.45), constrained_layout=True)
    for key, label, color in [("adam_b2_0.1", "Adam, beta2=0.1", "#3264a8"),
                               ("amsgrad_b2_0.1", "AMSGrad, beta2=0.1", "#bd6938"),
                               ("adam_b2_0.999", "Adam, beta2=0.999", "#4b8873")]:
        times = np.arange(3, 30001, 3)
        axes[0].plot(times, counter_data[key + "_x"][times - 1], label=label, color=color, lw=1.4)
        axes[1].plot(times, counter_data[key + "_regret_mean"][times - 1], color=color, lw=1.4)
    axes[0].axhline(-1, color="#777777", lw=0.7, ls="--")
    axes[0].set(xlabel="Online steps", ylabel="Parameter x (end of period)", ylim=(-1.08, 1.08))
    axes[1].set(xlabel="Online steps", ylabel="Cumulative regret / T")
    for axis in axes:
        axis.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
    axes[0].legend(fontsize=7, loc="center right", frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"memory_counterexample.{ext}", dpi=220)
    plt.close(fig)

    validation_starts = [np.random.default_rng(seed).uniform(1, 3, 2) for seed in (10, 11, 12)]
    evaluation_seeds = (201, 202, 203, 204, 205)
    test_starts = [np.random.default_rng(seed).uniform(1, 3, 2) for seed in evaluation_seeds]
    grids = {"adam": np.logspace(-3, 2, 11), "sgdm": np.logspace(-7, -2, 11)}
    quadratic_rows, selection_rows, trajectories = [], [], {}
    threshold = 1e-8
    for degrees in (0, 15, 30, 45, 60, 75, 90):
        angle = np.deg2rad(degrees)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        hessian = rotation @ np.diag([1.0, 10000.0]) @ rotation.T
        for method in ("adam", "sgdm"):
            scores = []
            for lr in grids[method]:
                trials = [quadratic_run(hessian, rotation @ start, method, float(lr)) for start in validation_starts]
                score = float(np.mean([np.log10(np.clip(trial["relative_loss"][-150:], 1e-30, 1e80)).mean() for trial in trials]))
                if not np.isfinite(score):
                    score = 80.0
                scores.append(score)
                selection_rows.append({"degrees": degrees, "method": method, "lr": float(lr), "selection_score": score})
            chosen = float(grids[method][int(np.argmin(scores))])
            for i, start in enumerate(test_starts):
                record = quadratic_run(hessian, rotation @ start, method, chosen)
                relative = record["relative_loss"]
                hits = np.flatnonzero(relative <= threshold)
                # Report the first attainment separately from the final iterate.
                first_hit = int(hits[0]) if len(hits) else 1501
                row = {"degrees": degrees, "method": method, "seed": evaluation_seeds[i], "selected_lr": chosen,
                       "final_relative_loss": float(relative[-1]), "first_hit_1e-8": first_hit,
                       "final_relative_distance_sq": float(np.sum(record["x"][-1]**2) / np.sum(start**2))}
                quadratic_rows.append(row)
                trajectories[f"{method}_angle_{degrees}_seed_{evaluation_seeds[i]}"] = relative
                print(json.dumps(row), flush=True)
    save_csv(output / "quadratic_summary.csv", quadratic_rows)
    save_csv(output / "quadratic_lr_selection.csv", selection_rows)
    np.savez_compressed(output / "quadratic_traces.npz", **trajectories)
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.5), constrained_layout=True)
    for method, color, label in [("adam", "#3264a8", "Adam"), ("sgdm", "#bd6938", "Momentum SGD")]:
        angles, medians, lower, upper = [], [], [], []
        for degrees in (0, 15, 30, 45, 60, 75, 90):
            values = [row["final_relative_distance_sq"] for row in quadratic_rows if row["method"] == method and row["degrees"] == degrees]
            angles.append(degrees)
            medians.append(max(float(np.median(values)), 1e-10))
            lower.append(max(float(np.min(values)), 1e-10))
            upper.append(max(float(np.max(values)), 1e-10))
        axes[0].plot(angles, medians, "o-", color=color, label=label, markersize=3)
        axes[0].fill_between(angles, lower, upper, color=color, alpha=0.12)
        for degrees, linestyle in ((0, "-"), (45, "--")):
            values = np.stack([trajectories[f"{method}_angle_{degrees}_seed_{seed}"] for seed in evaluation_seeds])
            median = np.median(values, axis=0)
            axes[1].plot(np.maximum(median, 1e-13), color=color, ls=linestyle, label=f"{label}, {degrees} deg")
    axes[0].set(xlabel="Rotation of identical Hessian eigenvectors (deg)", ylabel="Relative squared distance", yscale="log")
    axes[1].set(xlabel="Gradient steps", ylabel="Objective gap / initial", yscale="log", ylim=(1e-13, 1e2))
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].legend(frameon=False, fontsize=6.5)
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"rotation_geometry.{ext}", dpi=220)
    plt.close(fig)
    metadata = {"quadratic": {"eigenvalues": [1, 10000], "steps": 1500, "validation_seeds": [10, 11, 12],
                                "test_seeds": list(evaluation_seeds), "momentum": 0.9,
                                "lr_candidates": {k: list(map(float, v)) for k, v in grids.items()},
                                "range_expansion": "The initial Adam tuning grid ended at 1, selected at its upper bound. Expanded both methods to 11 rates, then evaluated on five fresh seeds 201-205.",
                                "criterion": "mean log10(relative objective) over last 150 steps, averaged over 3 tuning starts"},
                "counterexample": {"gradients": [3, -1, -1], "beta1": 0, "eps": 1e-8, "steps": 30000,
                                   "lr": "0.1/sqrt(t)", "projection": [-1, 1], "bias_correction": True}}
    (output / "toy_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Toy experiments and figures saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results_reproduction" / "toy"))
    main(parser.parse_args().out)
