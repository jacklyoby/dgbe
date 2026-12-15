# DGBE-AD 实验

本目录集中整理 v0.16.2 论文实验和它依赖的历史代码。统一通过 `python run_experiment.py <实验>` 运行，新产物写入本目录的 `Result/`。`code/DGBE-AD experiment/` 放置实验脚本，`dgbe_ad/` 提供模型实现，`protocol/` 保存冻结协议，`baselines/` 提供 ADBench 数据处理和 11 个对比方法的运行依赖。

## 首次运行 DGBE-AD Full (A65)

以下步骤从 GitHub 下载代码开始，使用冻结的 ADBench 测试分数复现论文中的 A65 跑分。首次运行需要单独取得论文实验归档及其引用的原始文件。仅下载仓库和公开 ADBench 数据集，仍会缺少冻结分数和历史记录。

### 1. 打开仓库并准备 Python 环境

从 GitHub 下载 ZIP 并解压，或克隆仓库。在包含 `run.bat` 和 `run_experiment.py` 的目录打开终端，激活实验 Python 环境。在 Windows 上运行以下命令，确认依赖可以导入并查看支持的实验：

```powershell
python -c "import numpy, scipy, sklearn, torch"
.\run.bat --help
```

本项目通过跑分预检时使用 Python 3.14.7、NumPy 2.5.2、SciPy 1.18.1、scikit-learn 1.9.1 和 PyTorch 2.13.0+cu126。这些版本可用于比对环境。后续命令也可以直接使用 `python run_experiment.py` 调用。

### 2. 放置实验归档

将取得的历史归档放入仓库根目录的 `archives/`，按下文“环境与实验归档”的目录树保留各版本的相对位置。A65 跑分读取 v0.16 的历史记录和 v0.16.1 的 `Scoring57/` 冻结分数。归档已经放在其他位置时，请在当前 PowerShell 窗口设置归档根目录，例如：

```powershell
$env:DGBE_ARCHIVE_ROOT = 'E:\research\dgbe-archives'
```

请将示例路径替换为实际包含 `DGBE-ADv0.16/` 和 `DGBE-ADv0.16.1/` 的父目录。使用默认 `archives/` 时可跳过环境变量设置。换机器运行时，还需要确保冻结清单引用的数据和源码路径可访问，并与记录的文件指纹一致。

### 3. 检查输入并运行 A65 跑分

```powershell
.\run.bat score --check
```

预检覆盖 121 个子任务和 5 个随机种子，共 605 个组合。看到 `Saved score files and required checkpoint checksums passed.` 后，再运行：

```powershell
.\run.bat score
```

程序使用冻结分数计算 A65 的 AUROC 和 AUPRC。完成后，在 `Result/Scoring57_A65/a65/` 查看逐次跑分 `runs.csv` 和汇总报告 `comparison.json`。若预检提示 `Frozen benchmark manifest not found`，请对照错误中给出的完整路径检查第 2 步的目录层级。

### 4. 导出论文主表（可选）

```powershell
.\run.bat compare --check
.\run.bat compare
```

在 `Result/Comparison/paper20/` 查看 `auroc.csv` 和 `auprc.csv`。每张表包含论文的 20 个数据集、11 个基线和 Full (A65)。使用论文归档时，A65 列的宏平均 AUROC 和 AUPRC 分别应为 **0.894895** 和 **0.700177**。全部 57 个数据集家族的结果位于同级目录 `adbench57/`。

## 实验入口

激活实验 Python 环境后，在仓库根目录打开终端。Windows 用户可运行 `.\run.bat` 查看命令，或运行 `.\run.bat score --check` 检查 A65 跑分输入。表中所有命令均可将 `python run_experiment.py` 替换为 `.\run.bat`。下列检查会验证输入，不启动训练。

| 实验 | 检查 | 执行 | 输出目录 |
|---|---|---|---|
| Full (A65) 跑分 | `python run_experiment.py score --check` | `python run_experiment.py score` | `Result/Scoring57_A65/a65/` |
| B=30 消融 | `python run_experiment.py ablation --check` | `python run_experiment.py ablation` | `Result/ADBench57_A65_Ablation_B30/` |
| 融合系数 α 敏感性 | `python run_experiment.py sensitivity --check` | `python run_experiment.py sensitivity` | `Result/ADBench57_Full_A65_AlphaSensitivity/` |
| A65 与 11 个基线对比 | `python run_experiment.py compare --check` | `python run_experiment.py compare` | `Result/Comparison/paper20/` 和 `adbench57/` |
| 重跑基线与历史 Guarded Full | `python run_experiment.py baselines --check` | `python run_experiment.py baselines` | `Result/BaselineRuns/` |
| 补充的标签预算实验 | `python run_experiment.py budget --check` | `python run_experiment.py budget` | `Result/ADBench57_Full_A65_Budget/` |
| B=100 标签预算 | `python run_experiment.py budget100 --check` | 完成前四个预算后执行 `python run_experiment.py budget100` | `Result/ADBench57_Full_A65_Budget/B100/` |

- **跑分**读取冻结的测试分数，按 Full (A65) 的融合权重计算 AUROC 和 AUPRC。复用 57 个家族、121 个子任务、5 个种子（42–46）的已有划分，无需重训。
- **消融**包含 8 种配置。Full、Energy only 和 Neighbor only 复用检查点；其余 5 种配置各重新训练 540 次。
- **敏感性**在同一批冻结分数上测试 α=0.00–1.00，间隔 0.05，共 21 点，不重训。
- **对比**按子任务、随机种子和数据集家族汇总。若本目录已生成 A65 跑分，使用该结果；否则读取归档中的 A65 结果。基线取自论文所用的冻结对比记录，分别导出全 57 家族和 Table 1 的 20 家族。重新计算基线本身时用 `baselines`，默认复用已有 Image30 结果，可加 `--fresh` 全量重跑。这个基线训练入口的 Full 对照为历史 Guarded Full；论文 A65 对比表由 `compare` 导出。
- **预算**为附带的原版实验入口。低预算可产生达不到指定标注数的运行，正文预算图使用达到指定标签数的子集口径。

## 环境与实验归档

训练使用归档协议指定的 CUDA 设备。需要重跑基线时，将 [paper_runtime_paths.example.json](code/baselines/configs/paper_runtime_paths.example.json) 在同一目录复制为 `paper_runtime_paths.json`，并填写旧版 TensorFlow/Keras 环境的 Python 路径。现代基线默认使用启动实验入口的解释器，也可通过该 JSON 中的 `modern_python` 设置。基线上游来源见 `code/baselines/official/` 下各 `provenance.json`。

仓库默认从 `archives/` 读取历史实验。若该目录尚未配置，脚本也能识别父目录中保留的原版本布局。可以用环境变量指定其他位置，相对值始终以仓库根目录为准：

```cmd
set "DGBE_ARCHIVE_ROOT=archives"
python run_experiment.py score --check
python run_experiment.py sensitivity --check
python run_experiment.py compare --check
```

归档目录应保留原版本的相对结构：

```text
archives/
  DGBE-ADv0.16/Result/ADBench57_FullGuarded_12methods_B30_S5_cap50000/
  DGBE-ADv0.16.1/Result/Scoring57/
  DGBE-ADv0.16.1/Result/Scoring57_A65/
```

基线重跑还需要历史 Image30 归档，`budget100 --check` 可使用 v0.16.2 的原预算归档。重新发现 ADBench 数据集时，可把数据放在 `data/adbench/`，或用 `DGBE_ADBENCH_ROOT`、`python run_experiment.py baselines --adbench-root <路径>` 指定。

公开仓库包含实验代码。历史归档、数据和检查点需要另行取得。冻结清单使用原始数据路径、时间戳和哈希做复现校验，跨机器复现还需要迁移这些引用并通过 `--check`。本机配置、数据、历史归档及运行输出由 [.gitignore](.gitignore) 排除。

[source_manifest.csv](source_manifest.csv) 使用仓库内的相对路径和来源版本标识。它同时记录打包文件和历史源码的 SHA-256，以便核对已调整的本机路径默认值。

## 整理时的验证

跑分、消融、参数敏感性、对比、基线、标签预算和 B=100 均已通过只读检查。对比表已实际导出。论文 20 家族重新汇总的 Full (A65) 宏平均 AUROC 为 0.894895，AUPRC 为 0.700177。未重跑完整训练。
