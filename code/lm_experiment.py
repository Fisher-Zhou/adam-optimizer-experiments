"""Paired Adam/Adam+L2/AdamW experiments on a small causal language model.

The model is nanoGPT at the commit recorded in vendor/source.json (MIT).
Only validation CE selects hyperparameters; final test CE is evaluated after
selection is frozen. All compared runs share data batches within each seed.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from vendor.nanogpt_model import GPT, GPTConfig


ROOT = Path(__file__).resolve().parents[1]
MODEL_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
MODEL_SHA256 = "7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c"
METHODS = ("adam", "adam_l2", "adamw")
LABELS = {"adam": "Adam", "adam_l2": "Adam + L2", "adamw": "AdamW"}
COLORS = {"adam": "#37536d", "adam_l2": "#b56c42", "adamw": "#4b7b66"}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def record_environment(path, value):
    if not Path(path).is_file():
        write_json(path, value)


def split_tokens(tokens):
    n = len(tokens)
    a, b = int(n * 0.90), int(n * 0.95)
    return {"train": tokens[:a], "val": tokens[a:b], "test": tokens[b:]}


def sample_batch(tokens, generator, batch_size, context, device):
    starts = torch.randint(len(tokens) - context, (batch_size,), generator=generator)
    x = torch.stack([tokens[int(i):int(i) + context] for i in starts])
    y = torch.stack([tokens[int(i) + 1:int(i) + context + 1] for i in starts])
    return x.to(device), y.to(device)


def make_eval_batches(tokens, context, batch_size, batches, seed):
    generator = torch.Generator().manual_seed(seed)
    return [sample_batch(tokens, generator, batch_size, context, "cpu") for _ in range(batches)]


def create_model(vocab_size, seed, device, n_layer=2, n_head=4, n_embd=128, context=64):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return GPT(GPTConfig(
        vocab_size=vocab_size, block_size=context, n_layer=n_layer,
        n_head=n_head, n_embd=n_embd, dropout=0.0, bias=True,
    )).to(device)


def make_optimizer(model, method, lr, decay):
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    names = {
        "decay": [n for n, p in parameters.items() if p.ndim >= 2],
        "no_decay": [n for n, p in parameters.items() if p.ndim < 2],
    }
    groups = [
        {"params": [parameters[n] for n in names["decay"]], "weight_decay": 0.0 if method == "adam" else decay},
        {"params": [parameters[n] for n in names["no_decay"]], "weight_decay": 0.0},
    ]
    cls = torch.optim.AdamW if method == "adamw" else torch.optim.Adam
    optimizer = cls(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8, foreach=False)
    return optimizer, names


@torch.no_grad()
def evaluate(model, batches, device):
    was_training = model.training
    model.eval()
    losses = []
    for x, y in batches:
        _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss))
    model.train(was_training)
    ce = float(np.mean(losses))
    return {"ce": ce, "perplexity": math.exp(ce), "batch_ce_std": float(np.std(losses))}


def scheduled_lr(step, steps, peak, warmup=50):
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def environment(device):
    gpu = None
    if torch.cuda.is_available():
        gpu = {"name": torch.cuda.get_device_name(0), "total_bytes": torch.cuda.get_device_properties(0).total_memory}
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda, "device": device, "gpu": gpu, "driver": driver,
        "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": True,
        "precision": "FP32; TF32 disabled; math SDPA", "model_commit": MODEL_COMMIT,
        "model_sha256": MODEL_SHA256, "data_sha256": DATA_SHA256,
    }


def load_data():
    source = ROOT / "data" / "tinyshakespeare.txt"
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"Unexpected dataset SHA-256: {digest}")
    model_path = Path(__file__).parent / "vendor" / "nanogpt_model.py"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("The vendored model differs from the recorded source")
    text = raw.decode("utf-8")
    alphabet = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(alphabet)}
    tokens = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    splits = split_tokens(tokens)
    metadata = {
        "source": "https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt",
        "sha256": digest, "bytes": len(raw), "characters": len(text),
        "vocab_size": len(alphabet), "alphabet": alphabet,
        "split_lengths": {k: len(v) for k, v in splits.items()},
        "split_policy": "contiguous 90/5/5; both inputs and targets stay within each split",
    }
    write_json(ROOT / "data" / "metadata.json", metadata)
    return splits, metadata


def run_id(config):
    return f"{config['phase']}_{config['method']}_lr{config['lr']:g}_wd{config['decay']:g}_s{config['seed']}_n{config['steps']}"


def run_config(method, lr, decay, seed, phase, steps, args):
    return {
        "method": method, "lr": lr, "decay": decay, "seed": seed, "phase": phase, "steps": steps,
        "context": args.context, "batch_size": args.batch_size, "n_layer": 2, "n_head": 4, "n_embd": 128,
        "dropout": 0.0, "betas": [0.9, 0.999], "eps": 1e-8, "warmup_steps": 50,
        "min_lr_ratio": 0.1, "grad_clip": 1.0, "eval_batches": args.eval_batches,
        "eval_interval": 50 if phase != "final" else 100,
        "data_sha256": DATA_SHA256, "model_sha256": MODEL_SHA256, "implementation_version": 1,
    }


def run_one(config, splits, metadata, output, device, test_after_freeze=False):
    directory = output / "runs" / run_id(config)
    result_path = directory / "result.json"
    if result_path.is_file():
        existing = read_json(result_path)
        if existing["config"] != config:
            raise ValueError(f"Configuration mismatch for existing run: {directory}")
        print(f"SKIP {directory.name}", flush=True)
        return existing
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    model = create_model(metadata["vocab_size"], config["seed"], device, context=config["context"])
    optimizer, groups = make_optimizer(model, config["method"], config["lr"], config["decay"])
    initial_hash = state_hash(model)
    matrix_parameters = [p for p in model.parameters() if p.ndim >= 2]
    total_parameters = sum(p.numel() for p in model.parameters())
    train_rng = torch.Generator().manual_seed(config["seed"] + 10000)
    stream_hash = hashlib.sha256()
    eval_batches = {
        name: make_eval_batches(splits[name], config["context"], config["batch_size"], config["eval_batches"], seed)
        for name, seed in (("train", 8451), ("val", 8452))
    }
    started = time.perf_counter()
    eval_seconds = 0.0
    evaluations = []

    def record_evaluation(step):
        nonlocal eval_seconds
        evaluation_start = time.perf_counter()
        train = evaluate(model, eval_batches["train"], device)
        val = evaluate(model, eval_batches["val"], device)
        row = {"step": step, "train_ce": train["ce"], "val_ce": val["ce"],
               "train_perplexity": train["perplexity"], "val_perplexity": val["perplexity"]}
        evaluations.append(row)
        eval_seconds += time.perf_counter() - evaluation_start
        print(f"{directory.name} step={step} train={row['train_ce']:.5f} val={row['val_ce']:.5f}", flush=True)
        return row

    record_evaluation(0)
    trace_columns = ["step", "batch_ce", "lr", "gradient_norm_before_clip", "matrix_parameter_norm", "matrix_update_norm", "update_parameter_ratio", "elapsed_seconds"]
    last = None
    with (directory / "trace.csv").open("w", newline="", encoding="utf-8") as trace_file:
        writer = csv.DictWriter(trace_file, fieldnames=trace_columns)
        writer.writeheader()
        for step in range(1, config["steps"] + 1):
            x, y = sample_batch(splits["train"], train_rng, config["batch_size"], config["context"], "cpu")
            stream_hash.update(x.numpy().tobytes())
            stream_hash.update(y.numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x.to(device), y.to(device))
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            learning_rate = scheduled_lr(step, config["steps"], config["lr"], config["warmup_steps"])
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            before = torch.cat([p.detach().reshape(-1) for p in matrix_parameters])
            optimizer.step()
            after = torch.cat([p.detach().reshape(-1) for p in matrix_parameters])
            with torch.no_grad():
                update_norm = float(torch.linalg.vector_norm(after - before))
                parameter_norm = float(torch.linalg.vector_norm(after))
                previous_norm = float(torch.linalg.vector_norm(before))
            last = {
                "step": step, "batch_ce": float(loss), "lr": learning_rate,
                "gradient_norm_before_clip": float(grad_norm), "matrix_parameter_norm": parameter_norm,
                "matrix_update_norm": update_norm, "update_parameter_ratio": update_norm / previous_norm,
                "elapsed_seconds": time.perf_counter() - started,
            }
            writer.writerow(last)
            if step % 25 == 0:
                trace_file.flush()
            if step % config["eval_interval"] == 0 or step == config["steps"]:
                record_evaluation(step)
    test_metrics = None
    test_seconds = 0.0
    test_evaluated_unix = None
    if test_after_freeze:
        if not (output / "frozen_configs.json").is_file():
            raise RuntimeError("Test evaluation requires frozen hyperparameters")
        test_batches = make_eval_batches(splits["test"], config["context"], config["batch_size"], config["eval_batches"], 8453)
        test_started = time.perf_counter()
        test_metrics = evaluate(model, test_batches, device)
        test_seconds = time.perf_counter() - test_started
        test_evaluated_unix = time.time()
    elapsed = time.perf_counter() - started
    result = {
        "config": config, "run_id": directory.name, "status": "complete", "parameters": total_parameters,
        "parameter_groups": groups, "initial_state_sha256": initial_hash,
        "final_state_sha256": state_hash(model), "train_batch_stream_sha256": stream_hash.hexdigest(),
        "tokens_processed": config["steps"] * config["batch_size"] * config["context"],
        "final": {**evaluations[-1], **{k: last[k] for k in ("gradient_norm_before_clip", "matrix_parameter_norm", "matrix_update_norm", "update_parameter_ratio")}},
        "test": test_metrics, "walltime_seconds": elapsed, "evaluation_seconds_train_val": eval_seconds,
        "evaluation_seconds_test": test_seconds, "test_evaluated_unix": test_evaluated_unix,
        "mean_training_step_ms": (elapsed - eval_seconds - test_seconds) / config["steps"] * 1000,
        "test_evaluation_count": 1 if test_after_freeze else 0,
    }
    write_json(directory / "evaluations.json", evaluations)
    write_json(result_path, result)
    del optimizer, model
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def collect_results(output, phase, steps):
    results = [read_json(path) for path in (output / "runs").glob("*/result.json")]
    return [r for r in results if r["config"]["phase"] == phase and r["config"]["steps"] == steps]


def export_pilot(output, args):
    results = collect_results(output, "pilot", args.pilot_steps)
    selected = {}
    for method in METHODS:
        candidates = [r for r in results if r["config"]["method"] == method]
        if not candidates:
            continue
        best = min(candidates, key=lambda r: r["final"]["val_ce"])
        lrs = sorted(set(r["config"]["lr"] for r in candidates))
        decays = sorted(set(r["config"]["decay"] for r in candidates))
        selected[method] = {
            "config": best["config"], "run_id": best["run_id"], "val_ce": best["final"]["val_ce"],
            "boundary": {"lr": best["config"]["lr"] in (lrs[0], lrs[-1]),
                         "decay": len(decays) > 1 and best["config"]["decay"] in (decays[0], decays[-1])},
            "searched_lrs": lrs, "searched_decays": decays,
        }
    write_json(output / "pilot_selection.json", {
        "criterion": "minimum final-step validation CE at identical pilot budget; no test evaluations",
        "selected": selected, "trials": len(results), "results": results,
    })
    rows = [{"method": r["config"]["method"], "lr": r["config"]["lr"], "decay": r["config"]["decay"],
             "val_ce": r["final"]["val_ce"], "train_ce": r["final"]["train_ce"],
             "matrix_norm": r["final"]["matrix_parameter_norm"], "run_id": r["run_id"]} for r in results]
    with (output / "pilot_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return selected


def export_final(output, args):
    results = collect_results(output, "final", args.final_steps)
    if not results:
        return
    metrics = ("train_ce", "val_ce", "test_ce", "test_perplexity", "matrix_parameter_norm", "gradient_norm_before_clip", "update_parameter_ratio", "walltime_seconds")
    rows = []
    aggregates = []
    for r in results:
        rows.append({"method": r["config"]["method"], "seed": r["config"]["seed"], "lr": r["config"]["lr"],
                     "decay": r["config"]["decay"], "train_ce": r["final"]["train_ce"], "val_ce": r["final"]["val_ce"],
                     "test_ce": r["test"]["ce"], "test_perplexity": r["test"]["perplexity"],
                     **{k: r["final"][k] for k in ("matrix_parameter_norm", "gradient_norm_before_clip", "update_parameter_ratio")},
                     "walltime_seconds": r["walltime_seconds"], "run_id": r["run_id"]})
    for method in METHODS:
        part = [r for r in rows if r["method"] == method]
        if not part:
            continue
        aggregate = {"method": method, "n": len(part), "lr": part[0]["lr"], "decay": part[0]["decay"]}
        for key in metrics:
            values = [r[key] for r in part]
            aggregate[key + "_mean"] = float(np.mean(values))
            aggregate[key + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        aggregates.append(aggregate)
    for name, values in (("final_runs.csv", rows), ("final_summary.csv", aggregates)):
        with (output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write_json(output / "final_summary.json", {"aggregates": aggregates, "runs": results})
    paired = {}
    for seed in args.seeds:
        same_seed = [r for r in results if r["config"]["seed"] == seed]
        paired[str(seed)] = {
            "run_count": len(same_seed),
            "same_initialization": len(set(r["initial_state_sha256"] for r in same_seed)) == 1,
            "same_training_batches": len(set(r["train_batch_stream_sha256"] for r in same_seed)) == 1,
            "test_evaluation_counts": [r["test_evaluation_count"] for r in same_seed],
        }
    write_json(output / "pairing_audit.json", paired)


def plot_results(output, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    final = collect_results(output, "final", args.final_steps)
    if final:
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), constrained_layout=True)
        for method in METHODS:
            runs = [r for r in final if r["config"]["method"] == method]
            if not runs:
                continue
            curves = [read_json(output / "runs" / r["run_id"] / "evaluations.json") for r in runs]
            steps = [p["step"] for p in curves[0]]
            for ax, key, title in zip(axes, ("train_ce", "val_ce"), ("Training windows", "Validation windows")):
                values = np.array([[p[key] for p in curve] for curve in curves])
                mean, sd = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else np.zeros(len(steps))
                ax.plot(steps, mean, color=COLORS[method], label=LABELS[method], linewidth=1.8)
                ax.fill_between(steps, mean - sd, mean + sd, color=COLORS[method], alpha=0.14)
                ax.set(xlabel="Training step", ylabel="Cross-entropy (nats / character)", title=title)
        axes[1].legend(frameon=False)
        fig.savefig(output / "lm_learning_curves.png", dpi=240)
        plt.close(fig)
    pilot = collect_results(output, "pilot", args.pilot_steps)
    if pilot:
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), constrained_layout=True)
        fig.suptitle(f"Peak learning rate 0.001; {args.pilot_steps} training steps", fontsize=10.5)
        for method in ("adam_l2", "adamw"):
            runs = [r for r in pilot if r["config"]["method"] == method and r["config"]["lr"] == 0.001]
            runs.sort(key=lambda r: r["config"]["decay"])
            x = [r["config"]["decay"] for r in runs]
            for ax, key in zip(axes, ("val_ce", "matrix_parameter_norm")):
                ax.plot(x, [r["final"][key] for r in runs], marker="o", color=COLORS[method], label=LABELS[method], linewidth=1.8)
                ax.set_xscale("log")
                ax.set_xlabel(r"Decay coefficient $\lambda$")
        axes[0].set_ylabel("Validation cross-entropy (nats / character)")
        axes[1].set_ylabel("Matrix parameter norm")
        axes[1].legend(frameon=False)
        fig.savefig(output / "lm_decay_mechanism.png", dpi=240)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "pilot", "final", "all"), default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "results_reproduction" / "lm")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--pilot-steps", type=int, default=400)
    parser.add_argument("--final-steps", type=int, default=1200)
    parser.add_argument("--lr-grid", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    parser.add_argument("--l2-grid", type=float, nargs="+", default=[1e-5, 1e-3, 0.1])
    parser.add_argument("--wd-grid", type=float, nargs="+", default=[1e-3, 0.1, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    args.out.mkdir(parents=True, exist_ok=True)
    record_environment(args.out / "environment.json", environment(args.device))
    splits, metadata = load_data()
    if args.stage == "smoke":
        cfg = run_config("adam", 0.001, 0.0, 17, "smoke", 50, args)
        result = run_one(cfg, splits, metadata, args.out, args.device)
        write_json(args.out / "smoke.json", result)
        print(json.dumps({"mean_training_step_ms": result["mean_training_step_ms"], "walltime_seconds": result["walltime_seconds"]}), flush=True)
        return
    if args.stage == "pilot" and (args.out / "frozen_configs.json").is_file():
        raise RuntimeError("Hyperparameters have been frozen; pilot is closed")
    if args.stage in ("pilot", "all") and not (args.out / "frozen_configs.json").is_file():
        grid_path = args.out / "pilot_grid_history.json"
        history = read_json(grid_path) if grid_path.is_file() else []
        history.append({"lr": args.lr_grid, "l2": args.l2_grid, "wd": args.wd_grid,
                        "steps": args.pilot_steps, "seed": 17, "recorded_unix": time.time()})
        write_json(grid_path, history)
        for method in METHODS:
            decays = [0.0] if method == "adam" else args.l2_grid if method == "adam_l2" else args.wd_grid
            for lr in args.lr_grid:
                for decay in decays:
                    cfg = run_config(method, lr, decay, 17, "pilot", args.pilot_steps, args)
                    run_one(cfg, splits, metadata, args.out, args.device)
        export_pilot(args.out, args)
    if args.stage in ("final", "all"):
        freeze_path = args.out / "frozen_configs.json"
        if freeze_path.is_file():
            frozen = read_json(freeze_path)
        else:
            selection = read_json(args.out / "pilot_selection.json")
            if set(selection["selected"]) != set(METHODS):
                raise RuntimeError("Each method needs a selected pilot configuration")
            frozen = {"frozen_unix": time.time(), "selected": selection["selected"],
                      "criterion": selection["criterion"], "pilot_trials": selection["trials"],
                      "final_seeds": args.seeds, "final_steps": args.final_steps}
            write_json(freeze_path, frozen)
        if frozen["final_seeds"] != args.seeds or frozen["final_steps"] != args.final_steps:
            raise ValueError("Final seeds and budget differ from frozen settings")
        for method in METHODS:
            chosen = frozen["selected"][method]["config"]
            for seed in args.seeds:
                cfg = run_config(method, chosen["lr"], chosen["decay"], seed, "final", args.final_steps, args)
                run_one(cfg, splits, metadata, args.out, args.device, test_after_freeze=True)
        export_final(args.out, args)
    plot_results(args.out, args)


if __name__ == "__main__":
    main()
