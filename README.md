# Adam 与 AdamW 的三组对照实验

本仓库提供报告第 4 章的实验代码、数据和运行记录。第 4.1、4.2 节共用一个脚本，第 4.3 节单独训练字符级 Transformer。下表可以直接定位图表背后的数据。

| 报告位置 | 实验与代码 | 结果 |
|---|---|---|
| §4.1 · 图 1、表 3 | [旋转二维二次函数，比较 Adam 和动量 SGD](code/toy_experiments.py) | [各初始点的结果](results/quadratic_summary.csv) · [学习率选择](results/quadratic_lr_selection.csv) · [图 1](results/figures/rotation_geometry.png) |
| §4.2 · 图 2 | [周期梯度下的 Adam 与 AMSGrad](code/toy_experiments.py) | [平均遗憾和周期末位置](results/counterexample_summary.csv) · [图 2](results/figures/memory_counterexample.png) |
| §4.3 · 图 3、表 4 | [固定峰值学习率，比较两种衰减方式](code/lm_experiment.py) | [45 组验证记录](results/lm/pilot_summary.csv) · [图 3](results/lm/lm_decay_mechanism.png) |
| §4.3 · 图 4、表 5 | [分别调参后比较 Adam、Adam+L2 和 AdamW](code/lm_experiment.py) | [9 次正式训练](results/lm/final_runs.csv) · [均值与标准差](results/lm/final_summary.csv) · [图 4](results/lm/lm_learning_curves.png) |

## 运行环境

下载并解压仓库，或用 Git 克隆。在仓库根目录打开终端，建议使用 Python 3.11 的独立环境。前两组实验只需 NumPy 和 Matplotlib。完整测试和语言模型实验还需要 PyTorch。

```bash
python -m pip install -r code/requirements.txt
python -m unittest discover -s code -p "test_*.py" -v
```

原始训练使用 Python 3.11.3、NumPy 1.26.4、Matplotlib 3.9.0 和 PyTorch 2.3.0+cu118。没有可用的 CUDA 设备时，脚本会使用 CPU。模型从随机参数开始训练，仓库中已附所需语料。硬件或 PyTorch 构建不同，末位数值可能有差异。

## 复现实验

### 1 和 2 · 坐标旋转与周期损失

```bash
python code/toy_experiments.py --out results_reproduction/toy
```

- **坐标旋转**。在 0° 到 90° 之间每隔 15° 取一个角度。用 3 个初始点选学习率，再用另外 5 个初始点评估。表 3 按角度、方法分组取中位数。首达步数字段中的 1501 表示在 1500 步内没有达到阈值。
- **周期损失**。按 3、−1、−1 的顺序重复输入梯度，运行 30000 步。图 2 展示 Adam 在 β₂ 为 0.1 和 0.999 时的结果，以及 AMSGrad 在 β₂ 为 0.1 时的结果。完整扫描包含 6 个 β₂ 取值。

### 3 · 小型语言模型

先用 50 步检查模型、数据和训练循环。

```bash
python code/lm_experiment.py --stage smoke --device cpu --out results_reproduction/smoke
```

下列命令覆盖报告最终采用的全部候选参数。脚本先在种子 17 上训练 45 组配置，各运行 400 步，按最后一步的验证交叉熵选参。固定配置后，用种子 101、202、303 分别训练 1200 步，每次训练结束时评估一次测试集。

```bash
python code/lm_experiment.py --stage all --out results_reproduction/lm --lr-grid 0.0003 0.001 0.003 0.01 0.03 --l2-grid 0.0000001 0.00001 0.001 0.1 --wd-grid 0.00001 0.001 0.1 1
```

表 4 取验证记录中峰值学习率为 0.001 的三行，无衰减 Adam 的系数为 0，其余两种方法的系数为 0.1。表 5 按方法汇总三个种子，报告测试交叉熵和困惑度的均值与样本标准差。每个种子的测试交叉熵差值见[配对结果](results/lm/paired_test_differences.csv)。

![相同峰值学习率下，衰减系数与验证交叉熵、参数范数的关系](results/lm/lm_decay_mechanism.png)

## 数据与复现说明

- [实验设置](results/lm/methods.md)记录了数据切分、梯度裁剪、权重衰减和评估方式。[调参记录](results/lm/pilot_grid_history.json)保留了网格从 21 组扩至 36 组、再扩至 45 组的过程。
- [原始记录](results/lm/runs/)按运行目录存放。每个目录有参数配置、逐步训练数据、各次评估和最终结果。运行命令把新结果写入 `results_reproduction/`，保留 `results/` 中的原始记录。再次使用同一个输出目录时，程序会跳过已完成的配置。
- 补充计算包括 [SGDM 学习率敏感性](results/sgdm_sensitivity.csv) 和 [AdamW 累计衰减系数](results/lm/adamw_decay_product.csv)，算法见[复算说明](code/README.md)。
- 模型定义来自 [nanoGPT](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)，保留了[原 MIT 许可证](code/vendor/LICENSE.nanoGPT)。Tiny Shakespeare 语料来自 [char-rnn](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)。[数据来源](data/source.json)和[模型来源](code/vendor/source.json)记录了对应版本。
