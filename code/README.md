# 代码与数据说明

完整运行命令见[仓库首页](../README.md)。从仓库根目录执行命令，所有相对路径均以该目录为起点。

## 实验入口

| 文件 | 功能 |
|---|---|
| [toy_experiments.py](toy_experiments.py) | `AdamState.step` 计算 Adam 和 AMSGrad 更新，`quadratic_run` 计算旋转实验轨迹，`counterexample_run` 计算周期损失及平均遗憾。 |
| [lm_experiment.py](lm_experiment.py) | `make_optimizer` 划分参数组，`run_one` 训练和评估单个配置，`export_pilot` 选参，`export_final` 汇总正式训练结果。 |
| [test_numerics.py](test_numerics.py) | 用 PyTorch 的更新结果检查 NumPy 实现，验证周期反例、旋转和梯度缩放。 |
| [test_lm.py](test_lm.py) | 检查因果遮罩、采样边界、评估随机数、衰减参数组和训练环境记录。 |

## 两项补充计算

### SGDM 的学习率

保持 0° 时的二次函数和五个初始点不变，把学习率单独改为 0.00035，检验首达步数对学习率的敏感性。此项补算不参与表 3 的原始选参。下面的代码可以在仓库根目录用 Python 运行。

```python
import sys
import numpy as np
sys.path.insert(0, "code")
from toy_experiments import quadratic_run

steps = []
for seed in range(201, 206):
    x = np.random.default_rng(seed).uniform(1, 3, 2)
    run = quadratic_run(np.diag([1.0, 10000.0]), x, "sgdm", 0.00035)
    hits = np.flatnonzero(run["relative_loss"] <= 1e-8)
    steps.append(int(hits[0]) if hits.size else 1501)
print(steps, np.median(steps))
```

五个初始点的首达步数为 1381、1250、1395、1215、1462，中位数为 1381。

### AdamW 的累计衰减

只看衰减项，初始参数经过每一步后剩下的比例为各步 `1 - lr * decay` 的乘积。实际参数还包含梯度更新，不能把这个乘积当成训练前后的范数之比。

```python
import csv
import math
from pathlib import Path

def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

for run in rows("results/lm/adamw_decay_product.csv"):
    decay = float(run["lambda"])
    value = math.prod(1 - float(r["lr"]) * decay for r in rows(run["trace"]))
    print(run["trace"], value)
```

## 数据完整性

训练程序按 SHA-256 核对语料和模型文件。请保留仓库的换行格式。[训练记录](../results/lm/runs/)包含每步指标，不含模型权重。
