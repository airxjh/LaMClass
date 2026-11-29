# LaMClass Examples

<a id="english"></a>

## English

[English](#english) | [简体中文](#chinese)

This GitHub edition contains the software, common visualization presets, token-preparation scripts and the Random-Forest example code. Paper model weights, processed data, evaluation records and Movies are distributed in the Zenodo record [10.5281/zenodo.24589193](https://doi.org/10.5281/zenodo.24589193), as the asset ZIPs below. Download the needed ZIPs and extract them into the same parent directory, then enter the resulting `LaMClass/` directory. If you already have a `LaMClass/` checkout, extract the assets into its parent so the archive's top-level `LaMClass/` overlays that checkout; do not create `LaMClass/LaMClass/`. The complete bilingual experiment guide is the `example/README.md` in the Zenodo package.

The dataset-specific `prepare.py` programs and the processed split files are supplied in the Zenodo `*_Data.zip` assets; they are not part of this GitHub software ZIP.

| Asset ZIP | Contents |
| --- | --- |
| `GSE211146_Models.zip` | GSE receptor-status, Leave-One-Tumor-Out and visualization model weights, parameters and evaluation exports |
| `GSE211146_RF_Models.zip` | Twelve Random-Forest fold models |
| `GSE211146_Data.zip` | GSE receptor, 12 fold and visualization splits, plus the GSE preparation program |
| `GSE211146_RF_Data.zip` | Random-Forest fold splits and preparation program |
| `GSE211146_Visualization.zip` | GSE-083 process checkpoints, frames and complete 76-state Movie |
| `PTB-XL_Models.zip` | PTB CNN, final Attention and comparison model weights |
| `PTB-XL_100Hz_Data.zip` | 100 Hz processed ECG, 40/80/80-40 ms token sets and preparation program |
| `PTB-XL_500Hz_Data.zip` | 500 Hz processed ECG, 40/80/80-40 ms token sets and preparation program |
| `PTB-XL_Visualization.zip` | P100-055 process checkpoints, frames and token–landmark Movie |
| `MedMNIST_Models.zip` | MedMNIST CNN, final Attention and comparison model weights |
| `MedMNIST_Data.zip` | BreastMNIST, RetinaMNIST, DermaMNIST and OrganSMNIST splits, plus their preparation programs |
| `MedMNIST_Visualization.zip` | BR-128 process checkpoints, frames and token–landmark Movie |

For the Zenodo edition, add `LaMClass.zip` once; a GitHub checkout already supplies the software. The Visualization ZIP is only needed when replaying the corresponding supplied process Movie.

| Research case | Required model and data ZIPs | Add for the supplied Movie |
| --- | --- | --- |
| GSE211146 Landmark | `GSE211146_Models.zip` + `GSE211146_Data.zip` | `GSE211146_Visualization.zip` for GSE-083 |
| GSE211146 Random Forest | `GSE211146_RF_Models.zip` + `GSE211146_RF_Data.zip` | none |
| MedMNIST CNN/Attention | `MedMNIST_Models.zip` + `MedMNIST_Data.zip` | `MedMNIST_Visualization.zip` for BR-128 |
| PTB-XL 100 Hz CNN/Attention | `PTB-XL_Models.zip` + `PTB-XL_100Hz_Data.zip` | `PTB-XL_Visualization.zip` for P100-055 |
| PTB-XL 500 Hz CNN/Attention | `PTB-XL_Models.zip` + `PTB-XL_500Hz_Data.zip` | none; P500-012 and PTB-A500 supply no process Movie |

The six final Attention–Landmark models and their commands are integrated into the corresponding dataset sections of the Zenodo experiment guide: BreastMNIST, RetinaMNIST, DermaMNIST, OrganSMNIST, PTB-XL 100 Hz and PTB-XL 500 Hz. A minimal evaluation using PTB-A100 requires `PTB-XL_Models.zip` and `PTB-XL_100Hz_Data.zip`; the model's registered data path uses the supplied 80/40 ms token split.

```sh
python src/predict.py --lang en --split validation \
  --task-dir experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model \
  --evaluation-output runs/final_attention/PTB-A100/evaluation_export \
  --set runtime.device=auto --yes &&
python src/predict.py --lang en --split test \
  --task-dir experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model \
  --evaluation-output runs/final_attention/PTB-A100/evaluation_export \
  --set runtime.device=auto --yes
```

The evaluation root holds `validation_metrics.json` and `test_metrics.json`. Rerunning a split into an existing metrics file triggers a prompt; use a new root for a fresh rerun. If GPU memory is insufficient, lower the inference batch size through a separate prediction JSON, for example `{"training": {"evaluation_batch_size": 1}}`, and pass it with `--config`. This changes inference settings only; the supplied model remains unchanged. See the Zenodo guide for the full command, asset dependencies and data-source/licence notes.

[Back to top](#english) | [简体中文](#chinese)

---

<a id="chinese"></a>

## 简体中文

[English](#english) | [简体中文](#chinese)

本 GitHub 版本包含软件、通用可视化配置、token 准备脚本和随机森林示例代码。论文模型权重、处理后数据、评估记录及 Movies 由 Zenodo 记录 [10.5281/zenodo.24589193](https://doi.org/10.5281/zenodo.24589193) 中的资产 ZIP 提供。下载所需 ZIP，解压到同一父目录，然后进入生成的 `LaMClass/` 目录。若已有名为 `LaMClass/` 的源码目录，应将资产 ZIP 解压到其父目录，使压缩包顶层 `LaMClass/` 与该目录合并；不要产生 `LaMClass/LaMClass/`。完整的双语实验指南请参考 Zenodo 发布包中的 `example/README.md`。

各数据集专用的 `prepare.py` 程序和处理后的数据划分位于 Zenodo `*_Data.zip` 资产中，不在本 GitHub 软件包内。

| 资产 ZIP | 内容 |
| --- | --- |
| `GSE211146_Models.zip` | GSE 受体状态、Leave-One-Tumor-Out 及可视化模型权重、参数和评估导出 |
| `GSE211146_RF_Models.zip` | 12 个随机森林折模型 |
| `GSE211146_Data.zip` | GSE 受体、12 折及可视化数据划分，以及 GSE 数据准备程序 |
| `GSE211146_RF_Data.zip` | 随机森林折数据划分及准备程序 |
| `GSE211146_Visualization.zip` | GSE-083 过程 checkpoints、帧及完整 76 状态 Movie |
| `PTB-XL_Models.zip` | PTB CNN、最终 Attention 及比较模型权重 |
| `PTB-XL_100Hz_Data.zip` | 100 Hz 处理后心电、40/80/80/40 ms token 集及准备程序 |
| `PTB-XL_500Hz_Data.zip` | 500 Hz 处理后心电、40/80/80/40 ms token 集及准备程序 |
| `PTB-XL_Visualization.zip` | P100-055 过程 checkpoints、帧及 token–landmark Movie |
| `MedMNIST_Models.zip` | MedMNIST CNN、最终 Attention 及比较模型权重 |
| `MedMNIST_Data.zip` | BreastMNIST、RetinaMNIST、DermaMNIST、OrganSMNIST 数据划分及各自准备程序 |
| `MedMNIST_Visualization.zip` | BR-128 过程 checkpoints、帧及 token–landmark Movie |

Zenodo 版本需先加入一次 `LaMClass.zip`；GitHub 源码目录已提供软件。仅当重放对应的随附过程 Movie 时，才需要相应 Visualization ZIP。

| 研究案例 | 所需模型与数据 ZIP | 随附 Movie 所需额外 ZIP |
| --- | --- | --- |
| GSE211146 Landmark | `GSE211146_Models.zip` + `GSE211146_Data.zip` | `GSE211146_Visualization.zip`（GSE-083） |
| GSE211146 随机森林 | `GSE211146_RF_Models.zip` + `GSE211146_RF_Data.zip` | 无 |
| MedMNIST CNN/Attention | `MedMNIST_Models.zip` + `MedMNIST_Data.zip` | `MedMNIST_Visualization.zip`（BR-128） |
| PTB-XL 100 Hz CNN/Attention | `PTB-XL_Models.zip` + `PTB-XL_100Hz_Data.zip` | `PTB-XL_Visualization.zip`（P100-055） |
| PTB-XL 500 Hz CNN/Attention | `PTB-XL_Models.zip` + `PTB-XL_500Hz_Data.zip` | 无；P500-012 与 PTB-A500 不提供过程 Movie |

六个最终 Attention–Landmark 模型及其命令已并入 Zenodo 实验指南对应的数据集章节：BreastMNIST、RetinaMNIST、DermaMNIST、OrganSMNIST、PTB-XL 100 Hz 与 PTB-XL 500 Hz。以 PTB-A100 为例的最小评估需要 `PTB-XL_Models.zip` 与 `PTB-XL_100Hz_Data.zip`；模型登记的数据路径使用随附的 80/40 ms token 划分。

```sh
python src/predict.py --lang cn --split validation \
  --task-dir experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model \
  --evaluation-output runs/final_attention/PTB-A100/evaluation_export \
  --set runtime.device=auto --yes &&
python src/predict.py --lang cn --split test \
  --task-dir experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model \
  --evaluation-output runs/final_attention/PTB-A100/evaluation_export \
  --set runtime.device=auto --yes
```

评估根目录保存 `validation_metrics.json` 与 `test_metrics.json`。若向已有指标文件重复运行同一划分，会触发覆盖提示；需要全新重跑时请使用新的根目录。若 GPU 显存不足，可通过独立的预测 JSON 降低推理 batch size，例如 `{"training": {"evaluation_batch_size": 1}}`，再用 `--config` 传入。该设置只影响推理，随附模型保持不变。完整命令、资产依赖及数据来源／许可说明见 Zenodo 实验指南。

[返回顶部](#chinese) | [English](#english)
