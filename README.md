# Landmark Classification and Interpretation Toolkit: User manual

<a id="english"></a>

## English

[English](#english) | [简体中文](#chinese)

**This README is the project user manual.** The GitHub `example/README.md` lists the Zenodo assets needed for the supplied experiments; the complete dataset-specific commands are in the Zenodo package's `example/README.md`. Run all commands from the project root.

The toolkit supports classification and interpretation of numeric matrices, sequences and images, from data preparation to training, evaluation and visualization. This manual explains how to use your own data through the command-line or guided interface, followed by three complete experimental examples.

> **GitHub edition.** This repository contains the software, common visualization presets and preparation scripts. Paper model weights, processed data, evaluation results and Movies are distributed in the Zenodo record [10.5281/zenodo.24589193](https://doi.org/10.5281/zenodo.24589193), as the asset ZIPs listed in `example/README.md`. Extract the needed Zenodo ZIPs beside this checkout, at the level of its parent directory, not inside it. Their top-level `LaMClass/` entries merge when your checkout is named `LaMClass/`; otherwise rename or place the checkout at `LaMClass/` before extracting. Do not create `LaMClass/LaMClass/`. Data sources and licences are documented in the Zenodo experiment guide.

- [1. Project and files](#user-en-overview)
- [2. Environment](#user-en-environment)
- [3. Find help](#user-en-help)
- [4. Use the workflows](#user-en-operations)
- [5. Complete examples](#user-en-examples)

<a id="user-en-overview"></a>

### 1. Project and files

Use the command line for direct execution, experiments and automation. Use the guided interface to set parameters step by step and read help at each prompt. Both interfaces run the same workflow functions.

| Location | Purpose |
| --- | --- |
| `src/data.py` | Convert, split and inspect matrices, sequences and images |
| `src/train.py` | Train the supplied Landmark implementations |
| `src/predict.py` | Predict and evaluate saved models |
| `src/visualize.py` | Render explanations, saved training states and videos |
| `src/common/` | Shared data, model, runtime, help and translation implementations |
| `src/common/resources/` | Shared configuration and visualization templates |
| `example/<dataset>/dataFiles/` | Dataset preparation programs and processed PT data supplied by the Zenodo `*_Data.zip` assets; not included in this GitHub software ZIP |
| `example/<dataset>/experiment/<ID>/` | CNN reference training JSON, model artifacts and Validation/Test metrics; supplied by the Zenodo model ZIPs |
| `experiments/<group>/<dataset>/<ID>/` | Final Attention training JSON and model artifacts; supplied by the Zenodo model ZIPs |
| `example/<dataset>/runs/` | Outputs from your own runs |
| `example/README.md` | Commands for the supplied experiments |
| `requirements.txt` | Project dependencies |

Each `example/<dataset>/dataFiles/prepare.py` acquires and prepares only its own dataset; shared local conversion and export remain in `src/`. Random Forest training and prediction are under `example/gse211146_random_forest/src/`.

`example/<dataset>/experiment/<ID>/training.json` contains each experiment's readable training settings. Selected visualization configurations are stored beside that JSON. Common templates remain under `src/common/resources/`.

<a id="user-en-environment"></a>

### 2. Environment

#### 2.1 Create and activate a virtual environment

Create an isolated Conda environment; install Miniconda (https://docs.conda.io/projects/miniconda/en/latest/) or Anaconda first if needed. Choose `ENV_NAME` and `PYTHON_VERSION` yourself. 

```sh
# Replace your_env_name with your chosen environment name.
# Linux
ENV_NAME=your_env_name  # Choose your environment name
PYTHON_VERSION=3.10  # Example; change to match your PyTorch build
conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip -y
conda activate "$ENV_NAME"
# macOS
# ENV_NAME=your_env_name
# PYTHON_VERSION=3.10
# conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip -y
# conda activate "$ENV_NAME"
# Windows (Anaconda Prompt)
# set ENV_NAME=your_env_name
# set PYTHON_VERSION=3.10
# conda create -n %ENV_NAME% python=%PYTHON_VERSION% pip -y
# conda activate %ENV_NAME%
# Windows (PowerShell, Conda initialized)
# $ENV_NAME = "your_env_name"
# $PYTHON_VERSION = "3.10"
# conda create -n $ENV_NAME "python=$PYTHON_VERSION" pip -y
# conda activate $ENV_NAME
```

#### 2.2 Install project dependencies

The toolkit has passed functional tests with PyTorch 2.7.1 and 2.8.0. In the activated environment, first install the CPU, CUDA or ROCm PyTorch build matching your operating system, hardware and drivers using the official instructions (https://pytorch.org/get-started/previous-versions/). Then install the remaining project dependencies from requirements.txt:

```sh
# Linux / macOS / Windows
python -m pip install -r requirements.txt
```

MP4 export also requires the FFmpeg (https://ffmpeg.org/download.html) executable on `PATH`. Choose the applicable installation method below, then use the final version check to verify that FFmpeg is available. GIF export uses Pillow and does not require FFmpeg.

```sh
# Linux (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install -y ffmpeg
# macOS (Homebrew)
# brew install ffmpeg
# Windows (active Conda environment)
# conda install -c conda-forge ffmpeg -y
# Linux/macOS without administrator access: use the Conda command above.
ffmpeg -version
```

The experiment blocks use Bash syntax: run them in Linux, macOS or WSL/Bash on Windows.

<a id="user-en-help"></a>

### 3. Find help

After installing the environment, use the help for the entry you want to run. Each entry lists its own commands and parameters. The interface defaults to English; add `--lang cn` for Chinese. Figure and video labels are in English.

| Workflow | Basic help | Operation commands | Guided entry |
| --- | --- | --- | --- |
| Data | `python src/data.py --lang en --help` | `python src/data.py --lang en --help-topic` | `python src/data.py --lang en` |
| Training | `python src/train.py --lang en --help` | `python src/train.py --lang en --help-topic` | `python src/train.py --lang en` |
| Prediction | `python src/predict.py --lang en --help` | `python src/predict.py --lang en --help-topic` | `python src/predict.py --lang en` |
| Visualization | `python src/visualize.py --lang en --help` | `python src/visualize.py --lang en --help-topic` | `python src/visualize.py --lang en` |

`--help` lists basic options and parameter categories. `--help-topic` lists available operations. `--help-params` displays all parameters with defaults and meanings; `--help-params CATEGORY` displays one category using the category key shown by `--help`.

```sh
python src/train.py --lang en --help-params
python src/train.py --lang en --help-params model
```

In guided mode, choose **Usage help** to browse functions, commands and parameter categories. At a parameter prompt, enter `?` for contextual help or `b` to go back. Command-line examples below use `--yes` to confirm execution after validation; omit it when you want an execution confirmation.

<a id="user-en-operations"></a>

### 4. Use the workflows

These four workflows support classification and interpretation with your own numeric matrices, sequences and images. Prepare your data, choose a model and train it; the saved model can then be evaluated or visualized through separate entries.

| Capability | What you provide | What the tool does |
| --- | --- | --- |
| Data processing | Numeric tables/arrays, labeled images or sequence files | Converts data to PT, creates splits and inspects features and labels |
| Training | Labeled training and validation data, model and training settings | Fits a classifier, selects the best model on validation data and saves weights |
| Prediction/evaluation | A trained task and a labeled test dataset | Runs the model and reports classification metrics |
| Visualization | A trained task, selected data and drawing settings | Produces projections or evidence figures; saved intermediate states also support process figures and videos |

The paths below are examples for your own files, including all `custom_*` paths. Replace them with the actual paths, relative to the project root. Pass parameters with `--set KEY=VALUE` or load settings with `--config`; when both are present, `--set` overrides the corresponding JSON values. Section 5 applies these operations to three supplied datasets.

The model commands below select the device automatically for each run: matrix models use `--set device=auto`; 3D/4D, CNN and Attention models use `--set runtime.device=auto`. These command-line overrides leave existing JSON settings and saved model parameter files unchanged.

#### 4.1 Prepare and inspect your data

This entry prepares local data for the Landmark models. Provide numeric tables/arrays, labeled images or sequence files; choose the target input format (`BF`, `BLD` or `BCHW`) and the output/split settings. The tool reads and validates the inputs, converts them to PT and optionally creates Train/Validation/Test splits. Already prepared data can be inspected or re-split. Source downloads and dataset-specific preparation are handled separately by each experiment program.

For a feature matrix, organize the CSV with one sample per row, feature columns and a label column. This command reads `input.csv`, uses `target` as the label column and creates `train.pt`, `val.pt` and `test.pt`:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
# Replace custom_matrix/input.csv, target and the output path with your own values.
python src/data.py --lang en --set \
  option=1 inputFile=dataFiles/custom_matrix/input.csv labelName=target \
  outputFileNum=3 valScale=0.15,0.15 outputFileName=train,val,test \
  outputDir=dataFiles/custom_matrix seed=42 inspectFeatures=false --yes
```

The converter retains feature names, sample identifiers and label mappings. To split an existing matrix PT created by this converter, use `option=2`:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
python src/data.py --lang en --set \
  option=2 inputFile=dataFiles/custom_matrix/input.pt \
  outputFileNum=3 valScale=0.15,0.15 outputFileName=train,val,test \
  outputDir=dataFiles/custom_matrix seed=42 inspectFeatures=false --yes
```

For numeric sequences and images, the same entry converts source data and creates training, validation and test PT files. Select `BLD` for sequences and `BCHW` for images. An NPZ or PT can contain `x` and `y`; NPY features use a separate label file. For an image directory, place each class in its own subdirectory, or supply a label table.

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
# Replace all custom_* paths with your own files or directories.
# Sequence features: [N, L, D]; labels: [N] or [N, K].
python src/data.py --lang en --input-format BLD \
  --inputFile dataFiles/custom_sequence/features.npy \
  --label-file dataFiles/custom_sequence/labels.npy \
  --outputFileNum 3 --outputFileName train,val,test --valScale 0.15,0.15 \
  --seed 42 --output-dir dataFiles/custom_sequence --device auto --yes

# Images: custom_image/source/<class_name>/<image_file>.
python src/data.py --lang en --input-format BCHW --source-type images \
  --inputFile dataFiles/custom_image/source --image-mode RGB --image-size 28 28 \
  --outputFileNum 3 --outputFileName train,val,test --valScale 0.15,0.15 \
  --seed 42 --output-dir dataFiles/custom_image --device auto --yes
```

For a label table, pass `--label-file labels.csv`: `file` contains relative source paths and `target` contains class labels. Use `--file-column` and `--labelName` for other column names. For multi-label tables, set `labelColumns` through JSON or `--set`; array labels use an `[N, K]` binary matrix. Use `--feature-field` and `--label-field` when array fields are not named `x` and `y`.

| Data | Feature shape for N samples | Label shape |
| --- | --- | --- |
| Feature vectors | `[N, F]` | `[N]` class indices, or `[N, K]` binary targets |
| Numeric sequences | `[N, L, D]` | `[N]` class indices, or `[N, K]` binary targets |
| Images/spatial features | `[N, C, H, W]` | `[N]` class indices, or `[N, K]` binary targets |

Supported numeric sources are CSV/TSV (including gzip), Parquet, NPY/NPZ, PT/PTH, JSON/JSONL, HDF5 and MAT (including MATLAB 7.3 numeric arrays). Local WFDB `.hea`/`.dat` records are supported for single-file, interleaved format-16 signals with header calibration. Use a sequence directory and a label table for multiple records. A numeric file inside a local ZIP can be selected with `--archive-member path/inside/archive.npz`; related WFDB header/data members must share the same relative directory. Directories can contain labeled images or sequences paired with a label table. Supported images are JPG/JPEG, PNG, BMP and single-frame TIFF. Raw text and five-dimensional volume data require a dedicated preparation program.

Use `--input-layout BDL`, `BHWC` or `BHW` if the source axes differ from the selected format. Variable-length sequences are padded and include a validity mask; feature dimensions must agree. Images must have the same dimensions, or use `--image-size HEIGHT WIDTH`. `--image-mode` selects `RGB`, `L` or `preserve`; `--image-scale unit` divides 8-bit pixel values by 255.

By default, the entry uses `outputFileNum=3`, `valScale=0.15,0.15` and `seed=42`, and writes `train.pt`, `val.pt` and `test.pt`. Set `outputFileName` to comma-separated names, such as `fit,validation,holdout` (the `.pt` extension is optional), using the same syntax for matrices, sequences and images. Set `outputFileNum=1` to convert without splitting. For three output files, `valScale=0.15,0.15` selects validation samples first, then test samples from the remaining data; the remainder forms training data. Each value applies to the current remainder. Use `seed` to repeat a random split or `shuffleIdx` to provide an explicit sample order. Keep feature order and label encoding consistent, and fit normalization on training data only. Dataset-specific official splits are handled by the preparation programs in Section 5. Generated PTs contain the corresponding data and sample metadata for training, prediction and visualization.

Inspect a prepared file to check its shape, labels and fields. Inspection also supports dictionary PTs:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
python src/data.py --lang en --inspect-data dataFiles/custom_matrix/train.pt --inspect-format auto
```

Custom preparation programs can reuse `common.datasets.dataset_process`: `read_source`/`read_table` read local files or in-memory tables, `prepare_arrays` converts arrays, `split_sample_indices` supplies the default split, and `validate_split_indices`/`subset_samples`/`save_dataset` export an externally defined split. Source acquisition, label interpretation and special split rules belong in the preparation program; `src/` contains no dataset downloads.

Data-processing settings can be saved in your own JSON and run with `--config`. For a guided operation, run `python src/data.py --lang en` and choose processing, inspection or JSON processing. The preparation programs for the experimental datasets are described in Section 5.

#### 4.2 Train on your own data

`--engine matrix` selects the matrix implementation; `modelMode` selects Dense or Sparse/Offload (Dense by default). CNN–Landmark and Attention–Landmark use their backbones for feature extraction and Landmark heads for classification; they are not plain CNN or Transformer classifiers.

Choose a model according to the structure of your features. Training fits the model on the training split and uses validation data to select the best state. Test evaluation and visualization can be performed after training through the entries in Sections 4.3 and 4.4.

| Model | Input to select | Example use |
| --- | --- | --- |
| Matrix Landmark (Dense) | `BF`; `modelMode=dense` | Numeric feature matrix; optional discrete features |
| Matrix Landmark (Sparse/Offload) | `BF`; `modelMode=sparse` | Sparse parameter updates and optional table offloading |
| Sequence Landmark (`landmark3d`) | `BLD` | Token or time-series features |
| Spatial Landmark (`landmark4d`) | `BCHW` | Spatial feature maps or images |
| Hierarchical CNN–Landmark (`cnn`) | `BF`, `BLD`, `BCHW` | Hierarchical sequence/image feature extraction |
| Hierarchical Attention–Landmark (`attention`) | `BF`, `BLD`, `BCHW` | Attention over numeric tokens or image patches |

`B` is batch size, `F` is feature count, `L` is sequence length, `D` is feature width, and `C/H/W` are channels/height/width. Single-label targets identify one class per sample; multi-label targets contain one binary value per label. Feature order and label encoding must be consistent across splits. These entries operate on numeric data; text tokenization and text encoders must be supplied as preprocessing or custom components.

For the matrix data prepared in Section 4.1, create a training task as follows:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
python src/train.py --lang en --engine matrix \
  --trainFile dataFiles/custom_matrix/train.pt --valFile dataFiles/custom_matrix/val.pt \
  --set device=auto outputDir=runs/my_matrix_task/model numLM=32 epoches=100 \
  enableVisualization=false saveNoVisCheckpoints=true checkpointInterval=10 --yes
```

For sequence/image models, `--new` creates a task from the parameters you supply. These examples train a multi-label sequence model and a single-label image model:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
# Multi-label classification of numeric sequences.
python src/train.py --lang en --new --set runtime.device=auto \
  task.type=multi_label model.type=landmark3d model.common.kernel=rbf \
  data.input_format=BLD \
  data.train_path=dataFiles/custom_sequence/train.pt \
  data.validation_path=dataFiles/custom_sequence/val.pt \
  paths.output_dir=runs/my_sequence_task/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes

# Single-label classification of images.
python src/train.py --lang en --new --set runtime.device=auto \
  task.type=single_label model.type=cnn model.common.kernel=rbf \
  data.input_format=BCHW \
  data.train_path=dataFiles/custom_image/train.pt \
  data.validation_path=dataFiles/custom_image/val.pt \
  paths.output_dir=runs/my_image_task/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes

# Multi-label numeric-sequence Attention–Landmark (BLD).
python src/train.py --lang en --new --set runtime.device=auto \
  task.type=multi_label model.type=attention model.common.kernel=cosine \
  model.common.lm_num=128 model.common.lm_dim=64 \
  model.attention.frontend=native model.attention.dim_model=64 \
  model.attention.num_layers=2 model.attention.num_heads=4 \
  model.attention.ff_dim=256 model.attention.readout=pool \
  model.attention.pos_max_len=512 \
  data.input_format=BLD \
  data.train_path=dataFiles/custom_sequence/train.pt \
  data.validation_path=dataFiles/custom_sequence/val.pt \
  paths.output_dir=runs/my_sequence_attention/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes

# Single-label image Attention–Landmark (BCHW); patch 4, stride 2, 28×28 images.
python src/train.py --lang en --new --set runtime.device=auto \
  task.type=single_label model.type=attention model.common.kernel=cosine \
  model.common.lm_num=128 model.common.lm_dim=64 \
  model.attention.frontend=native model.attention.dim_model=64 \
  model.attention.num_layers=2 model.attention.num_heads=4 \
  model.attention.ff_dim=256 model.attention.readout=reassign \
  model.attention.patch_size=4 model.attention.patch_stride=2 \
  model.attention.pos_max_len=169 \
  data.input_format=BCHW \
  data.train_path=dataFiles/custom_image/train.pt \
  data.validation_path=dataFiles/custom_image/val.pt \
  paths.output_dir=runs/my_image_attention/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes
```

Adjust model size, optimizer, batch size, precision, early stopping and saving settings to suit your task; the model and training categories in `--help-params` explain their defaults and meanings. Matrix fields use names such as `trainFile` and `numLM`; sequence/image fields use names such as `data.train_path` and `model.common.lm_num`. Both are supplied through `--set`. For Attention, `patch_size`/`patch_stride` apply to `BCHW` image input; `pos_max_len` must cover the number of tokens or patches.

Save the settings in a JSON file for later use. Create the parent directory first (`mkdir -p runs/my_matrix_task`). Replace the `custom_*` input paths and `my_*` output path with your own paths. For example, save the following matrix task as `runs/my_matrix_task/training.json`:

```json
{
  "trainFile": "dataFiles/custom_matrix/train.pt",
  "valFile": "dataFiles/custom_matrix/val.pt",
  "outputDir": "runs/my_matrix_from_json/model",
  "numLM": 32,
  "epoches": 100,
  "enableVisualization": false,
  "saveNoVisCheckpoints": true,
  "checkpointInterval": 10
}
```

Read the file and override the epoch setting for this run:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
python src/train.py --lang en --config runs/my_matrix_task/training.json --set device=auto epoches=200 --yes
```

Sequence/image JSONs use the corresponding nested fields; the entry identifies the implementation from the configuration. If starting from an experiment JSON, replace its data paths and check the model, label and preprocessing settings against your own task. The complete experimental commands are in Section 5.

For guided training, run `python src/train.py --lang en` and choose a new task or JSON training. Select the model and follow the parameter prompts. Training saves `paraDict.pt` and `bestStatDict.pt` in the task directory. The examples above also save intermediate states every 10 epochs for later process visualization. Disable process saving if only the best model is needed.

#### 4.3 Predict and evaluate a trained model

Use the task from your own training run and a labeled test file with the same feature layout and label encoding. The entry identifies the model from `paraDict.pt` and loads its best weights:

```sh
# Replace custom_* inputs with your own files; my_* task paths select your trained model or output directory.
python src/predict.py --lang en \
  --split validation --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export --set runtime.device=auto --yes &&
python src/predict.py --lang en \
  --split test --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export --set runtime.device=auto --yes
```

The same entry evaluates the supplied matrix and sequence/image Landmark implementations by selecting the trained model directory. For Validation, use `--split validation`; the saved Validation path is selected automatically. Use `--test-file` to select another input. Both splits can share the same evaluation root, which holds `validation_metrics.json` and `test_metrics.json`. Rerunning a split into an existing metrics file triggers the overwrite prompt; use a new root for a fresh rerun. For matrix tasks, replace `runtime.device=auto` with `device=auto`. Independent evaluation reads only the test data; the original training and validation files are not required. Multi-label decisions use the saved validation-calibrated threshold or the configured fixed threshold.

Matrix and sequence/image Landmark models use the same evaluation format: ACC, MCC, AUC, precision, recall, specificity, F1 and per-class confusion counts. The exported `zero_denominator_policy` records how undefined metrics are handled; retain null values rather than replacing them with zero. The evaluation root contains `validation_metrics.json` or `test_metrics.json`, selected by `--split validation` or `--split test` (default). `--evaluation-output` sets this root. By default, evaluation uses `evaluation_export/` beside `model/`. Use `--evaluation-output` to select another directory; the experiment commands explicitly select their `runs/` directories. Optional `visualization_export/` is a separate sibling directory.

Keep optional process PTs under `model/checkpoints/` within their experiment. Evaluation and visualization commands write new outputs to the selected run directory. These operation settings can also be supplied through `--set` or a prediction JSON with `--config`. For guided evaluation, run `python src/predict.py --lang en` and enter the trained task, test file and output directory.

If prediction runs out of GPU or CPU memory, lower only the inference batch size. This does not retrain the model or change its weights, structure, data split or decision threshold. For sequence/image models, save a separate JSON such as `{"training": {"evaluation_batch_size": 1}}` and pass it with `--config`; for matrix models use `{"batchSize": 1}`. If the model still cannot run on GPU, use CPU float32 by setting `CUDA_VISIBLE_DEVICES=-1` before the program invocation and passing `--device cpu`. Small numerical differences can arise from device and precision differences; compare the recorded reference metrics under the documented device/precision rather than altering the model or metric definitions.

```sh
# Example: inference for the custom sequence/image task above, with a separate batch-size JSON.
mkdir -p runs
cat > runs/predict_batch1.json <<'EOF'
{"training": {"evaluation_batch_size": 1}}
EOF
python src/predict.py --lang en --split test \
  --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export_batch1 \
  --config runs/predict_batch1.json --set runtime.device=auto --yes

# CPU fallback: the environment variable is set before the program invocation.
CUDA_VISIBLE_DEVICES=-1 python src/predict.py --lang en --split test \
  --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export_cpu \
  --config runs/predict_batch1.json --device cpu --yes
```

```text
<experiment>/
├── model/
│   └── checkpoints/
├── evaluation_export/
│   ├── validation_metrics.json
│   └── test_metrics.json
└── visualization_export/  # Optional figures and videos
```

#### 4.4 Visualize predictions and model evidence

Visualization reads the best weights, parameter PT and registered data paths without training. The default exports only a static primary figure for the best weights; supply data paths only when selecting different data.

For a matrix task, render one UMAP figure of training/validation samples and landmarks:

```sh
# Replace my_* with your task and output paths.
MATRIX_MODEL=runs/my_matrix_task/model
MATRIX_FIGURES=runs/my_matrix_task/visualization_export
python src/visualize.py --lang en --engine matrix \
  --task-dir "$MATRIX_MODEL" --best-only \
  --config src/common/resources/visualization/default.json \
  --output-dir "$MATRIX_FIGURES" --device auto \
  --set batchSize=1 make_video=false show_landmark_trajectory=false --yes
```

For a sequence/image task, explain Validation sample 0. `--best-only` skips all process states and `video_mode=none` disables video. Only the primary figure is enabled:

```sh
# Replace my_* with your task and output paths.
IMAGE_MODEL=runs/my_image_task/model
IMAGE_FIGURES=runs/my_image_task/visualization_export
python src/visualize.py --lang en \
  --task-dir "$IMAGE_MODEL" --best-only --split val \
  --config src/common/resources/visualization/sequence.json \
  --output-dir "$IMAGE_FIGURES" --device auto \
  --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
    video_mode=none save_best=true save_primary_figure=true \
    save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
    save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

Static figures are saved under `visualization_export/best/`. For multi-label interpretation, use `target_mode=selected target_classes='[0]'` for label 0, or `target_mode=all`; indices must follow the model's recorded label order.

Process video is optional. Supplied process checkpoints exist only for GSE-083, BR-128 and P100-055; Random Forest has no Landmark visualization. RetinaMNIST, DermaMNIST, OrganSMNIST, PTB-XL 500 Hz and the final Attention models supply best weights only. For other IDs, retrain and retain at least two process states: matrix training uses `saveNoVisCheckpoints=true checkpointInterval=10`, while sequence/image training uses `output.save_process_checkpoints=true output.checkpoint_interval=10`. Keep all states from the same training task.

| Experiment group | Supplied process checkpoints |
| --- | --- |
| GSE211146 | GSE-083, 76 states |
| BreastMNIST | BR-128, 193 states |
| PTB-XL 100 Hz | P100-055, 40 states |

Uncomment the appropriate commands below for replay. Matrix tasks render process frames and then assemble a video; sequence/image tasks combine these steps. Outputs go into a separate `process/` subdirectory, preserving the default static figure:

```sh
# python src/visualize.py --lang en --engine matrix \
#   --parameters "$MATRIX_MODEL/paraDict.pt" \
#   --config src/common/resources/visualization/default.json \
#   --output-dir "$MATRIX_FIGURES/process" --device auto \
#   recover-dir --modelDir "$MATRIX_MODEL/checkpoints" --visInterval 1 \
#   --set batchSize=1 show_landmark_trajectory=true --yes &&
# python src/visualize.py --lang en --engine matrix video \
#   --inputDir "$MATRIX_FIGURES/process" \
#   --output "$MATRIX_FIGURES/process/videos/umap_training.mp4" --fps 10 --yes

# python src/visualize.py --lang en \
#   --task-dir "$IMAGE_MODEL" --split val \
#   --config src/common/resources/visualization/sequence.json \
#   --output-dir "$IMAGE_FIGURES/process" --device auto \
#   --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
#     video_mode=mp4 video_include_best=false save_best=false save_primary_figure=true \
#     save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
#     save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

Replay uses saved states; unsaved epochs cannot be reconstructed. Sequence/image replay reads all numeric `epoch_*.pt` states, unaffected by `replay_interval`. GSE-083 supplies an actual initial state; BR-128 and P100-055 start from their earliest saved process state.

<a id="user-en-visual-controls"></a>

Landmark 3D exposes landmark responses at token/time positions; Landmark 4D provides spatial evidence. CNN and Attention models expose evidence at multiple scales or layers. For single-label tasks, the evidence used in the consensus figure is the target-class evidence minus that of the highest-logit alternative class for the current model state. For multi-label tasks, each sigmoid label is explained independently: positive evidence supports that label and negative evidence opposes it, without subtracting another label. Evaluation and multi-label visualization reuse the recorded validation-calibrated decision threshold when that threshold mode was used during training.

The supplied CNN configurations normalize each layer's evidence by its 95th-percentile absolute magnitude and clip the normalized values to [-1, 1]. Consensus direction is the mean signed evidence; strength combines a regularized geometric mean of magnitudes with a continuous agreement factor across layers. The primary figure shows this signed consensus strength. The optional sparse ROI retains strengths at or above the larger of 0.15 and their 80th percentile. These normalization, aggregation and threshold choices are part of the explanation method and are recorded in the supplied JSONs and export metadata.

The resulting maps visualize the model's class evidence in the input space. Evidence is interpolated to spatial or sequence coordinates for inspection, so alignment is approximate and should not be treated as exact pixel/time-point attribution. Interpret the maps as model evidence for the selected target, not as biological mechanism or clinical validation.

Use `--output-dir` to select the visualization root. For repeated exports, follow the confirmation to overwrite, change directory or cancel. Default static figures use `best/`; the optional commands above put process frames and videos below `process/`. Sequence/image exports also record `visualization_summary.json` and multi-label per-target `frame_metadata.json`. Only the primary figure is enabled. Training history requires saved process states. For guided execution, run `python src/visualize.py --lang en` and select the task, data, configuration and output directory.

#### 4.5 Result files

Each workflow writes to the output directory you select. Generic matrix conversion produces the requested dataset PTs; experimental preparation programs also save processing records. Training outputs stay in the task directory, while independent evaluation and drawing can use separate destinations.

| Output | Files and purpose |
| --- | --- |
| Experimental dataset preparation | `train.pt`, `val.pt`, `test.pt`; preparation records in `preprocessing.json`; GSE211146 writes `split.json` and `split_manifest.csv` in each split directory; PTB-XL also writes `index.csv` |
| Generic data conversion/splitting | Dataset PTs, such as `train.pt`, `val.pt` and `test.pt` |
| Training | `paraDict.pt` (model metadata and task settings), `bestStatDict.pt` (best weights), `logs/train.log` |
| CNN reference metrics | `evaluation_export/validation_metrics.json` and `evaluation_export/test_metrics.json` beside `model/` |
| Final Attention reference metrics | `evaluation_export/validation_metrics.json`; recorded Test export under `evaluation_export_test/test_metrics.json` |
| Optional process weights | `checkpoints/epoch_*.pt`; each contains a full model state for its saved epoch |
| Independent evaluation | `validation_metrics.json` or `test_metrics.json` under the specified evaluation root |
| Matrix UMAP | Static figure: `visualization_export/best/umap.png`; optional process frames and video under `visualization_export/process/` |
| Sequence/image interpretation | Static primary figure under `visualization_export/best/`; optional process frames and videos under `visualization_export/process/`; `visualization_summary.json` records selections and configuration |

`preprocessing.json` records processing rules within each image/ECG or receptor-status dataset directory; GSE211146 metastatic `split.json` records its processing rules, class order, split identity, source-row lists and sample counts, while `split_manifest.csv` records each cell's source row, Tumor_ID, metastatic-potential label and dataset split; PTB-XL `index.csv` maps records, patients, folds and labels. Dataset PTs are the inputs to training and evaluation. Keep normalization records when preparing new ECGs or recovering original-scale signals. Multi-label figures additionally retain per-target `frame_metadata.json` with the sample, labels, probabilities and threshold.

Keep `paraDict.pt` and `bestStatDict.pt` together for later prediction and visualization. Keep intermediate PTs when drawing the training process.


<a id="user-en-examples"></a>

### 5. Complete examples

CNN reference experiments have training JSONs under `example/<dataset>/experiment/<ID>/training.json`; final Attention models use `experiments/<group>/<dataset>/<ID>/training.json` (GSE Landmark and random-forest examples have separate directories). The selected JSON and model directory identify the configuration. These JSONs retain training settings, including precision and compilation. Retraining starts from scratch and may vary across hardware. Default evaluation and static figures read registered data paths from the selected parameter PT; optional training reads the selected JSON. If using newly prepared data, explicitly override its matching train/validation paths.

The following examples apply the workflows to a gene-expression matrix, single-label images and multi-label ECG sequences. Each shows data preparation, training, test evaluation and interpretation. You can use the supplied materials to skip individual steps, or run the full process. Commands are provided here; for guided operation, enter the corresponding workflow described in Section 4.

| Example | Input | Task and final output |
| --- | --- | --- |
| GSE211146 | `BF` gene-expression matrix | Three metastatic-potential classes, Test metrics and UMAP |
| BreastMNIST | `BCHW`, `1×28×28` | Two-class classification, metrics and image explanations |
| PTB-XL 100 Hz | `BLD`, `1000×12` | Five independent labels, metrics and sequence explanations |

<a id="user-en-gse211146"></a>

#### 5.1 GSE211146

This example uses `metastatic_potential_group` for three-class classification and UMAP visualization. It selects GSE-083, the separate three-tumor visualization experiment. The available models are:

| Model | Target / purpose | Experiment IDs |
| --- | --- | --- |
| Landmark | `receptor_status` | GSE-001–GSE-022 |
| Landmark | `metastatic_potential_group`; Leave-One-Tumor-Out cross-validation | GSE-027, GSE-032, GSE-037, GSE-042, GSE-047, GSE-052, GSE-057, GSE-062, GSE-067, GSE-072, GSE-077, GSE-082 |
| Landmark | `metastatic_potential_group`; visualization | GSE-083 |

Start with the paths below: the data and model variables point to the supplied materials, and the run variable selects where your new outputs go:

```sh
GSE_DATA=example/gse211146/dataFiles/visual
GSE_ID=GSE-083  # Supplied reference model; change the ID to inspect another experiment.
GSE_MODEL="example/gse211146/experiment/$GSE_ID/model"
GSE_RUN="example/gse211146/runs/$GSE_ID"
GSE_EVALUATION="$GSE_RUN/evaluation_export"
GSE_FIGURES="$GSE_RUN/visualization_export"
```

| Path variable | Supplied materials | After running that step yourself |
| --- | --- | --- |
| `GSE_DATA` | `example/gse211146/dataFiles/visual` | `example/gse211146/dataFiles/reproduced/visual` after preparation |
| `GSE_MODEL` | `example/gse211146/experiment/GSE-083/model` | `$GSE_RUN/model` after training |
| `GSE_RUN` | New outputs | `example/gse211146/runs/GSE-083` |

##### 5.1.1 Prepare the data

**If using the supplied `example/gse211146/dataFiles/visual/` data, skip this subsection and continue to training.** The directory contains `train.pt`, `val.pt` and `test.pt`.

Official sources: counts (https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211146/suppl/GSE211146_SS2_raw_counts.csv.gz) and metadata (https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211146/suppl/GSE211146_SS2_metadata.csv.gz). Place manually downloaded files in `example/gse211146/dataFiles/raw/`, or let the preparation program download missing sources.

This walkthrough uses `--gse-split visualization`: it holds out HCI005, H5471 and HCI010 for Test and splits the remaining cells by label at seed 42, producing Train/Validation/Test counts of 927/398/765. The program reuses existing sources and writes new processed PT datasets.

```sh
python example/gse211146/dataFiles/prepare.py --lang en --gse-split visualization --yes &&
GSE_DATA=example/gse211146/dataFiles/reproduced/visual
```

Other preparation choices are `training` for the 12 Leave-One-Tumor-Out folds, `receptor_status` for binary receptor labels, `both` for both metastatic-potential protocols and `all` for all three. Each training fold holds out one complete tumor for Test. Its remaining cells are shuffled and split 7:3 into Train/Validation using a fold-specific seed derived from the first four bytes of SHA256(`42:<held-out tumor ID>`), interpreted as a big-endian integer. In both metastatic-potential protocols, Test tumors are disjoint from Train/Validation, while Train and Validation may share tumor identities. Receptor status retains its fixed binary split.

##### 5.1.2 Train the model

**If using the supplied `example/gse211146/experiment/GSE-083/model/` model, skip this subsection and continue to prediction.** The two core model files are `paraDict.pt` and `bestStatDict.pt`.

This command reads model, optimization and data settings from the selected experiment JSON, changes the output path and selects the device automatically. To use newly prepared data, add `"trainFile=$GSE_DATA/train.pt" "valFile=$GSE_DATA/val.pt"` after `--set`, matching the selected experiment's protocol. Process saving follows the JSON; evaluation and visualization are separate steps:

```sh
python src/train.py --lang en --config "example/gse211146/experiment/$GSE_ID/training.json" --set device=auto "outputDir=$GSE_RUN/model" --yes &&
GSE_MODEL="$GSE_RUN/model"
```

##### 5.1.3 Predict and evaluate

**If using the supplied evaluation results, inspect Validation/Test metrics under `example/gse211146/experiment/GSE-083/evaluation_export/`, then skip this subsection and continue to visualization.**

Use the model selected by `GSE_MODEL`: it points to the supplied model if training was skipped, or your new model if training was run. Evaluate its best saved state on Validation and Test, using the matching paths recorded in its parameter PT:

```sh
python src/predict.py --lang en --split validation --task-dir "$GSE_MODEL" --evaluation-output "$GSE_EVALUATION" --set device=auto --yes &&
python src/predict.py --lang en --split test --task-dir "$GSE_MODEL" --evaluation-output "$GSE_EVALUATION" --set device=auto --yes
```

Read Validation metrics at `$GSE_EVALUATION/validation_metrics.json` and Test metrics at `$GSE_EVALUATION/test_metrics.json`.

A Leave-One-Tumor-Out Test fold contains a single true class. Under the implemented export policy, its aggregate MCC, AUC, precision, recall, specificity and F1 are null; ACC and per-class confusion counts remain available.

The separate random-forest example uses CPU. Select its numbered model with `python example/gse211146_random_forest/src/predict.py --task-dir example/gse211146_random_forest/experiment/<ID>/model --evaluation-output runs/my_rf_task/evaluation_export` and `--split validation` or `--split test`; omit `--test-file` to use its registered split.

##### 5.1.4 Visualize and inspect

By default, use the selected model's registered data and export a static primary figure for its best weights, without replaying process states. The matrix figure shows the matching training/validation samples and landmarks.

```sh
python src/visualize.py --lang en --engine matrix \
  --task-dir "$GSE_MODEL" --best-only \
  --config src/common/resources/visualization/default.json \
  --output-dir "$GSE_FIGURES" --device auto \
  --set batchSize=1 make_video=false show_landmark_trajectory=false --yes

# Optional process video: only GSE-083 supplies process PTs in this group.
# For another ID, retrain its JSON with process saving enabled and select the new model.
# Keep at least two process states; uncomment below to write under process/.
# python src/visualize.py --lang en --engine matrix \
#   --parameters "$GSE_MODEL/paraDict.pt" \
#   --config src/common/resources/visualization/default.json \
#   --output-dir "$GSE_FIGURES/process" --device auto \
#   recover-dir --modelDir "$GSE_MODEL/checkpoints" --visInterval 1 \
#   --set batchSize=1 show_landmark_trajectory=true --yes &&
# python src/visualize.py --lang en --engine matrix video \
#   --inputDir "$GSE_FIGURES/process" \
#   --output "$GSE_FIGURES/process/videos/umap_training.mp4" --fps 10 --yes
```

Static figures are under `$GSE_FIGURES/best/`; optional process frames and videos are under `$GSE_FIGURES/process/`. `GSE211146_Visualization.zip` supplies the GSE-083 Movie at `example/gse211146/experiment/GSE-083/visualization/matrix_GSE-083.mp4` (76 frames, including the initial state). Other IDs use their own registered data for evaluation and static figures. Override paths only when intentionally using newly prepared data.

<a id="user-en-breastmnist"></a>

#### 5.2 BreastMNIST

This example uses the same 1×28×28 breast ultrasound data for two supplied model choices: CNN–Landmark `BR-128` and Attention–Landmark `BR-A`. Both support Validation/Test evaluation and a best-weight static evidence figure.

| Choice | Paper ID | Experiment ID | Supplied model directory |
| --- | --- | --- | --- |
| CNN–Landmark | BR-128 | `BR-128` | `example/breastmnist/experiment/BR-128/model` |
| Attention–Landmark | BR-A | `g2_dn_breastmnist_l4_w128` | `experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/model` |

Start with the paths below: the CNN reference is the default, and the Attention alternative uses the same prepared data:

```sh
MED_DATA=example/breastmnist/dataFiles
# CNN reference (default)
MED_MODEL=example/breastmnist/experiment/BR-128/model
MED_TRAIN_JSON=example/breastmnist/experiment/BR-128/training.json
MED_RUN=example/breastmnist/runs/BR-128
# Attention alternative (same data):
# MED_MODEL=experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/model
# MED_TRAIN_JSON=experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/training.json
# MED_RUN=runs/BR-A
MED_EVALUATION="$MED_RUN/evaluation_export"
MED_FIGURES="$MED_RUN/visualization_export"
```

| Path variable | Supplied materials | After running that step yourself |
| --- | --- | --- |
| `MED_DATA` | `example/breastmnist/dataFiles` | `example/breastmnist/dataFiles/reproduced` after preparation |
| `MED_MODEL` | CNN: `example/breastmnist/experiment/BR-128/model`; Attention: `experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/model` | `$MED_RUN/model` after training |
| `MED_TRAIN_JSON` | CNN: `example/breastmnist/experiment/BR-128/training.json`; Attention: `experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/training.json` | Selected training JSON |
| `MED_RUN` | New outputs | CNN: `example/breastmnist/runs/BR-128`; Attention: `runs/BR-A` |

##### 5.2.1 Prepare the data

**If using the supplied `example/breastmnist/dataFiles/` data, skip this subsection and continue to training.** The directory contains `train.pt`, `val.pt` and `test.pt`.

Official dataset: <https://medmnist.com/>. Source files: <https://zenodo.org/records/10519652>.

BreastMNIST direct download: <https://zenodo.org/records/10519652/files/breastmnist.npz?download=1>.

Keep NPZ sources in `example/breastmnist/dataFiles/raw/`, without extraction. Use the preparation program in the selected example to download or reuse its source and preserve the official Train/Validation/Test splits. This walkthrough selects BreastMNIST. For another image dataset, use its preparation command below and its corresponding training JSON.

The program uses source files already present in the directory, downloads missing files and writes processed PT datasets. Automatic downloads of large files may be slow. You can download from the official links above, place the files in the stated directory and run the same preparation command.

```sh
python example/breastmnist/dataFiles/prepare.py --lang en --yes &&
MED_DATA=example/breastmnist/dataFiles/reproduced
```

| Dataset | Preparation command |
| --- | --- |
| BreastMNIST | `python example/breastmnist/dataFiles/prepare.py --lang en --yes` |
| RetinaMNIST | `python example/retinamnist/dataFiles/prepare.py --lang en --yes` |
| DermaMNIST | `python example/dermamnist/dataFiles/prepare.py --lang en --yes` |
| OrganSMNIST | `python example/organsmnist/dataFiles/prepare.py --lang en --yes` |

##### 5.2.2 Train the model

**If using either supplied model, skip this subsection and continue to prediction.** The two core model files are `paraDict.pt` and `bestStatDict.pt`.

This command reads model, optimization and data settings from the selected training JSON, changes the output path and selects the device automatically. To use newly prepared data, add all three matching paths after `--set`: `"data.train_path=$MED_DATA/train.pt" "data.validation_path=$MED_DATA/val.pt" "data.test_path=$MED_DATA/test.pt"`. Process saving follows the JSON; evaluation and visualization are separate steps:

```sh
python src/train.py --lang en --config "$MED_TRAIN_JSON" --set runtime.device=auto "paths.output_dir=$MED_RUN/model" --yes &&
MED_MODEL="$MED_RUN/model"
```

##### 5.2.3 Predict and evaluate

**If using supplied evaluation results, skip this subsection and continue to visualization.** CNN `BR-128` stores Validation and Test metrics under `example/breastmnist/experiment/BR-128/evaluation_export/`. Attention `BR-A` stores Validation under `experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/evaluation_export/` and Test under `evaluation_export_test/`.

Use the model selected by `MED_MODEL`: it points to the supplied model if training was skipped, or your new model if training was run. Evaluate its best saved state on Validation and Test using the data path registered in the model PT:

```sh
python src/predict.py --lang en --split validation --task-dir "$MED_MODEL" --evaluation-output "$MED_EVALUATION" --set runtime.device=auto --yes &&
python src/predict.py --lang en --split test --task-dir "$MED_MODEL" --evaluation-output "$MED_EVALUATION" --set runtime.device=auto --yes
```

Read Validation metrics at `$MED_EVALUATION/validation_metrics.json` and Test metrics at `$MED_EVALUATION/test_metrics.json`. Read the `averaging` field before comparing top-level F1. For `BR-A`, the historical training export uses `multiclass_macro`, while the public prediction export reports `binary_report_positive` (positive-class F1); compare ACC, AUC, MCC and per-class values directly.

##### 5.2.4 Visualize and inspect

By default, use the selected model's registered data and export a static primary figure for its best weights, without replaying process states. Validation sample 0 is selected.

```sh
python src/visualize.py --lang en \
  --task-dir "$MED_MODEL" --best-only --split val \
  --config src/common/resources/visualization/sequence.json \
  --output-dir "$MED_FIGURES" --device auto \
  --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
    video_mode=none save_best=true save_primary_figure=true \
    save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
    save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes

# Optional process video: only BR-128 supplies process PTs in this group.
# BR-A supplies best weights only. For a process video, retrain with process saving
# enabled and use the new model directory. Keep at least two process states.
# python src/visualize.py --lang en \
#   --task-dir "$MED_MODEL" --split val \
#   --config src/common/resources/visualization/sequence.json \
#   --output-dir "$MED_FIGURES/process" --device auto \
#   --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
#     video_mode=mp4 video_include_best=false save_best=false save_primary_figure=true \
#     save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
#     save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

Static figures are under `$MED_FIGURES/best/`; optional process frames and videos are under `$MED_FIGURES/process/`. CNN evidence is written under `stage3_cnn/`; Attention evidence is written under `stage4_attention/`. Override paths only when intentionally using newly prepared data.

The full Zenodo experiment guide covers RetinaMNIST, DermaMNIST and OrganSMNIST, including their Attention variants.

<a id="user-en-ptbXL100HZ"></a>

#### 5.3 PTB-XL 100 Hz

This example uses 1000×12 ECG sequences and two supplied model choices: CNN–Landmark `P100-055` and final Attention–Landmark `PTB-A100`. Both predict the five diagnostic labels; the Attention model uses 80/40 ms sliding-window tokens (`BLD`).

| Choice | Paper ID | Experiment ID | Supplied model directory |
| --- | --- | --- | --- |
| CNN–Landmark | P100-055 | `P100-055` | `example/ptbXL100HZ/experiment/P100-055/model` |
| Attention–Landmark | PTB-A100 | `g5_seed48_100_l8_w32` | `experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model` |

Start with the paths below: the CNN reference is the default, and the Attention alternative uses the supplied token splits:

```sh
PTB_CNN_DATA="example/ptbXL100HZ/dataFiles"
PTB_ATT_DATA="experiments/ptbxl_attention/data/100hz/tokens_80_40ms"
# CNN reference (default)
PTB_DATA="$PTB_CNN_DATA"
PTB_MODEL=example/ptbXL100HZ/experiment/P100-055/model
PTB_TRAIN_JSON=example/ptbXL100HZ/experiment/P100-055/training.json
PTB_RUN=example/ptbXL100HZ/runs/P100-055
# Attention alternative (uncomment the four assignments below):
# PTB_DATA="$PTB_ATT_DATA"
# PTB_MODEL=experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model
# PTB_TRAIN_JSON=experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/training.json
# PTB_RUN=runs/PTB-A100
PTB_EVALUATION="$PTB_RUN/evaluation_export"
PTB_FIGURES="$PTB_RUN/visualization_export"
```

| Path variable | Supplied materials | After running that step yourself |
| --- | --- | --- |
| `PTB_DATA` | CNN: `example/ptbXL100HZ/dataFiles`; Attention: `experiments/ptbxl_attention/data/100hz/tokens_80_40ms` | CNN: `example/ptbXL100HZ/dataFiles/reproduced` after CNN preparation; Attention: the supplied token path remains selected |
| `PTB_MODEL` | CNN: `example/ptbXL100HZ/experiment/P100-055/model`; Attention: `experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model` | `$PTB_RUN/model` after training |
| `PTB_TRAIN_JSON` | CNN: `example/ptbXL100HZ/experiment/P100-055/training.json`; Attention: `experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/training.json` | Selected training JSON |
| `PTB_RUN` | New outputs | CNN: `example/ptbXL100HZ/runs/P100-055`; Attention: `runs/PTB-A100` |

##### 5.3.1 Prepare the data

**If using the supplied `example/ptbXL100HZ/dataFiles/` data, skip this subsection and continue to training.** The directory contains `train.pt`, `val.pt` and `test.pt`.

Official PTB-XL 1.0.3: <https://physionet.org/content/ptb-xl/1.0.3/>.

Official ZIP: <https://physionet.org/content/ptb-xl/get-zip/1.0.3/>. Automatic acquisition uses the official public source `s3://physionet-open/ptb-xl/1.0.3/` through the installed `boto3` dependency.

For manual acquisition, place `ptb-xl-1.0.3.zip` or `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip` in `example/ptbXL100HZ/dataFiles/raw/`. The program reads the ZIP directly and saves processed datasets; extracted raw files are not written. It also reuses complete individual sources under `example/ptbXL100HZ/dataFiles/raw/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` (`ptbxl_database.csv`, `scp_statements.csv`, `records100/`, `records500/`).

PhysioNet describes its website's download bandwidth limits at <https://physionet.org/about/faqs/>.

This command prepares only 100 Hz raw ECG for the CNN path; it does not create or rewrite the Attention token split. The Attention path `PTB-A100` instead uses the supplied 80/40 ms token splits under `experiments/ptbxl_attention/data/100hz/tokens_80_40ms/`; these are included in `PTB-XL_100Hz_Data.zip` and are not produced by `prepare.py`. Raw processed ECG is `1000×12`; the final Attention token tensor is `249×96` (249 windows, each with 12 leads × 8 samples). Token regeneration is optional: `scripts/prepare_sliding_tokens.py` uses fixed inputs under `example/ptbXL100HZ/dataFiles/{train,val,test}.pt` and fixed outputs under `experiments/ptbxl_attention/data/100hz/tokens_80_40ms/`, has no `--input-dir` or `--output-dir` options, and overwrites those token files. Run it only in an independent working copy, not against the published assets or experiment tree. Use `example/ptbXL500HZ/dataFiles/prepare.py` to prepare 500 Hz independently. Folds 1–8, 9 and 10 define Train, Validation and Test; per-lead normalization is fitted on Train. The five labels are `NORM`, `MI`, `STTC`, `CD`, `HYP`.

The program uses source files already present in the directory, downloads missing files and writes processed PT datasets. Automatic downloads of large files may be slow. You can download from the official links above, place the files in the stated directory and run the same preparation command.

```sh
# CNN only: this writes raw-ECG splits to reproduced/.
# For the Attention path, keep PTB_DATA="$PTB_ATT_DATA" and do not run this block.
python example/ptbXL100HZ/dataFiles/prepare.py --lang en --yes &&
PTB_CNN_DATA="example/ptbXL100HZ/dataFiles/reproduced" &&
PTB_DATA="$PTB_CNN_DATA"
```

##### 5.3.2 Train the model

**If using either supplied model, skip this subsection and continue to prediction.** The two core model files are `paraDict.pt` and `bestStatDict.pt`.

This command reads model, optimization and data settings from the selected training JSON, changes the output path and selects the device automatically. To use newly prepared data, add all three matching paths after `--set`: `"data.train_path=$PTB_DATA/train.pt" "data.validation_path=$PTB_DATA/val.pt" "data.test_path=$PTB_DATA/test.pt"`; use the raw-ECG split for CNN or the token split for Attention. Process saving follows the JSON; evaluation and visualization are separate steps:

```sh
python src/train.py --lang en --config "$PTB_TRAIN_JSON" --set runtime.device=auto "paths.output_dir=$PTB_RUN/model" --yes &&
PTB_MODEL="$PTB_RUN/model"
```

##### 5.3.3 Predict and evaluate

**If using supplied evaluation results, skip this subsection and continue to visualization.** CNN `P100-055` stores Validation and Test metrics under `example/ptbXL100HZ/experiment/P100-055/evaluation_export/`. Attention `PTB-A100` stores Validation under `experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/evaluation_export/` and Test under `evaluation_export_test/`.

Use the model selected by `PTB_MODEL`: it points to the supplied model if training was skipped, or your new model if training was run. Evaluate its best saved state on Validation and Test using the data path registered in the model PT:

```sh
python src/predict.py --lang en --split validation --task-dir "$PTB_MODEL" --evaluation-output "$PTB_EVALUATION" --set runtime.device=auto --yes &&
python src/predict.py --lang en --split test --task-dir "$PTB_MODEL" --evaluation-output "$PTB_EVALUATION" --set runtime.device=auto --yes
```

Read Validation metrics at `$PTB_EVALUATION/validation_metrics.json` and Test metrics at `$PTB_EVALUATION/test_metrics.json`. The PTB models use one probability cutoff calibrated on Validation and apply it to all five diagnostic labels; it is not a per-label threshold.

##### 5.3.4 Visualize and inspect

By default, use the selected model's registered data and export a static primary figure for its best weights, without replaying process states. Validation sample 0 is selected. The ECG figure explains the independent NORM label (index 0) using the saved decision threshold.

```sh
python src/visualize.py --lang en \
  --task-dir "$PTB_MODEL" --best-only --split val \
  --config src/common/resources/visualization/sequence.json \
  --output-dir "$PTB_FIGURES" --device auto \
  --set sample_mode=indices sample_indices='[0]' target_mode=selected target_classes='[0]' \
    video_mode=none save_best=true save_primary_figure=true \
    save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
    save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes

# Optional process video: only P100-055 supplies process PTs in this group.
# PTB-A100 supplies best weights only. For a process video, retrain with process saving
# enabled and use the new model directory. Keep at least two process states.
# python src/visualize.py --lang en \
#   --task-dir "$PTB_MODEL" --split val \
#   --config src/common/resources/visualization/sequence.json \
#   --output-dir "$PTB_FIGURES/process" --device auto \
#   --set sample_mode=indices sample_indices='[0]' target_mode=selected target_classes='[0]' \
#     video_mode=mp4 video_include_best=false save_best=false save_primary_figure=true \
#     save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
#     save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

Static figures are under `$PTB_FIGURES/best/`; optional process frames and videos are under `$PTB_FIGURES/process/`. CNN evidence is written under `stage3_cnn/`; Attention evidence is written under `stage4_attention/`. Override paths only when intentionally using newly prepared data.

P100-055 also supplies 40 process checkpoints and a supplied Token–Landmark Movie in `PTB-XL_Visualization.zip`. PTB-A100 supplies best weights only and has no supplied process trajectory or Movie. A static Token–Landmark UMAP for PTB-A100 can be generated with:

```sh
python src/visualize.py --lang en \
  --task-dir experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model \
  --token-umap --split val --token-sample-count 3 \
  --config configs/visualization/token_umap_paper.json \
  --output-dir runs/PTB-A100-umap --set runtime.device=auto --yes
```

The full Zenodo experiment guide covers PTB-XL 500 Hz and the remaining Attention variants (PTB-A500, BR-A, RE-A, DE-A and OR-A). The GitHub `example/README.md` lists the asset ZIP dependencies.

[English](#english) | [简体中文](#chinese)

---

<a id="chinese"></a>

## 简体中文

[English](#english) | [简体中文](#chinese)

**本 README 是项目使用说明书。** GitHub 版 `example/README.md` 列出随附实验所需的 Zenodo 资产；完整的数据集命令见 Zenodo 包中的 `example/README.md`。所有命令均在项目根目录执行。

本工具用于数值矩阵、序列和图像的分类与可解释性分析，涵盖数据处理、训练、预测评估和可视化。本手册先介绍如何通过命令行或引导式操作使用自己的数据，再以三个实验展示完整流程。

> **GitHub 版本。** 本仓库只包含软件、通用可视化配置和数据准备脚本。论文模型权重、处理后数据、评估结果及 Movies 由 Zenodo 记录 [10.5281/zenodo.24589193](https://doi.org/10.5281/zenodo.24589193) 提供，资产 ZIP 清单见 `example/README.md`。将所需 Zenodo ZIP 解压到本仓库的父目录层级，不要解压到仓库内部。其顶层 `LaMClass/` 路径会与名为 `LaMClass/` 的仓库合并；若当前目录不是该名称，请先重命名或放置到 `LaMClass/`。不要产生 `LaMClass/LaMClass/`。数据来源及许可说明见 Zenodo 实验指南。

- [1. 项目与目录](#user-cn-overview)
- [2. 环境准备](#user-cn-environment)
- [3. 查看帮助](#user-cn-help)
- [4. 功能使用方法](#user-cn-operations)
- [5. 完整示例](#user-cn-examples)

<a id="user-cn-overview"></a>

### 1. 项目与目录

命令行适合直接运行、实验和自动化；需要逐步设置参数或查看当前输入的说明时，可使用引导式操作。两种方式使用相同的流程功能。

| 位置 | 用途 |
| --- | --- |
| `src/data.py` | 转换、划分和检查矩阵、序列及图像 |
| `src/train.py` | 训练项目提供的 Landmark 模型 |
| `src/predict.py` | 预测和评估已保存的模型 |
| `src/visualize.py` | 绘制解释图、已保存训练状态及视频 |
| `src/common/` | 通用数据、模型、运行、帮助及翻译实现 |
| `src/common/resources/` | 通用配置和绘图模板 |
| `example/<dataset>/dataFiles/` | 提供的 PT 数据集及专用准备程序 |
| `example/<dataset>/experiment/<ID>/` | CNN 参考实验的训练 JSON、模型文件及验证／测试指标 |
| `experiments/<组>/<数据集>/<ID>/` | 最终 Attention 的训练 JSON 及模型文件 |
| `example/<dataset>/runs/` | 自行运行的输出 |
| `example/README.md` | 提供的实验操作命令 |
| `requirements.txt` | 项目依赖 |

各 `example/<数据集>/dataFiles/prepare.py` 仅获取和处理自身数据，共用的本地转换与导出继续调用 `src/`。随机森林的训练和预测代码位于 `example/gse211146_random_forest/src/`。

CNN 参考实验的训练配置位于 `example/<dataset>/experiment/<ID>/training.json`；最终 Attention 模型位于 `experiments/<组>/<数据集>/<ID>/training.json`。选定实验的绘图配置与其放在一起；通用模板位于 `src/common/resources/`。

<a id="user-cn-environment"></a>

### 2. 环境准备

#### 2.1 创建并激活虚拟环境

先创建独立的 Conda 环境。若尚未安装 Conda，请先安装 Miniconda (https://docs.conda.io/projects/miniconda/en/latest/) 或 Anaconda。`ENV_NAME` 和 `PYTHON_VERSION` 由使用者自行设置。

```sh
# 将 your_env_name 替换为自己的环境名称。
# Linux
ENV_NAME=your_env_name  # 请自行设置环境名
PYTHON_VERSION=3.10  # 示例版本，可按 PyTorch 构建要求修改
conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip -y
conda activate "$ENV_NAME"
# macOS
# ENV_NAME=your_env_name
# PYTHON_VERSION=3.10
# conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip -y
# conda activate "$ENV_NAME"
# Windows (Anaconda Prompt)
# set ENV_NAME=your_env_name
# set PYTHON_VERSION=3.10
# conda create -n %ENV_NAME% python=%PYTHON_VERSION% pip -y
# conda activate %ENV_NAME%
# Windows (PowerShell, Conda initialized)
# $ENV_NAME = "your_env_name"
# $PYTHON_VERSION = "3.10"
# conda create -n $ENV_NAME "python=$PYTHON_VERSION" pip -y
# conda activate $ENV_NAME
```

#### 2.2 安装项目依赖

本工具已在 PyTorch 2.7.1 和 2.8.0 上通过功能测试。在已激活的环境中，先按官方说明 (https://pytorch.org/get-started/previous-versions/) 安装与系统、硬件及驱动匹配的 CPU、CUDA 或 ROCm 版 PyTorch，再通过 `requirements.txt` 安装其余项目依赖：

```sh
# Linux / macOS / Windows
python -m pip install -r requirements.txt
```

导出 MP4 还需要将 FFmpeg 可执行程序加入 `PATH`。从下方选择适用的安装方式，完成后运行 `ffmpeg -version` 检查安装；GIF 由 Pillow 生成，无需 FFmpeg。

```sh
# Linux（Ubuntu/Debian）
sudo apt-get update
sudo apt-get install -y ffmpeg
# macOS（Homebrew）
# brew install ffmpeg
# Windows（已激活的 Conda 环境）
# conda install -c conda-forge ffmpeg -y
# Linux/macOS 无管理员权限时，也可使用上面的 Conda 命令。
ffmpeg -version
```

实验命令采用 Bash 语法，可在 Linux、macOS 或 Windows 的 WSL/Bash 中执行。

<a id="user-cn-help"></a>

### 3. 查看帮助

环境安装完成后，可通过对应入口的帮助了解操作方法。四个入口分别列出各自的命令和参数。界面默认使用英文，加入 `--lang cn` 可切换为中文；图片和视频中的文字使用英文。

| 功能 | 基本帮助 | 操作命令 | 引导式入口 |
| --- | --- | --- | --- |
| 数据处理 | `python src/data.py --lang cn --help` | `python src/data.py --lang cn --help-topic` | `python src/data.py --lang cn` |
| 模型训练 | `python src/train.py --lang cn --help` | `python src/train.py --lang cn --help-topic` | `python src/train.py --lang cn` |
| 模型预测 | `python src/predict.py --lang cn --help` | `python src/predict.py --lang cn --help-topic` | `python src/predict.py --lang cn` |
| 模型可视化 | `python src/visualize.py --lang cn --help` | `python src/visualize.py --lang cn --help-topic` | `python src/visualize.py --lang cn` |

`--help` 显示基本选项和参数分类；`--help-topic` 列出可用操作；`--help-params` 展示全部参数的默认值和含义；`--help-params CATEGORY` 使用 `--help` 中的分类键查看对应分类。

```sh
python src/train.py --lang cn --help-params
python src/train.py --lang cn --help-params model
```

在引导模式中选择“使用帮助”，可浏览功能、命令及参数分类。填写参数时输入 `?` 查看对应说明，输入 `b` 返回。下方命令使用 `--yes` 在检查通过后确认执行；需要执行确认时可省略该选项。

<a id="user-cn-operations"></a>

### 4. 功能使用方法

这四项功能可用于用户自己的数值矩阵、序列和图像。准备好数据并选择模型后，即可训练分类器，再通过独立入口使用保存的模型进行评估或可解释性分析。

| 功能 | 需要提供 | 完成的操作 |
| --- | --- | --- |
| 数据处理 | 数值表格／数组、带标签的图片或序列文件 | 转换为 PT、划分数据并检查特征与标签 |
| 模型训练 | 带标签的训练集和验证集，以及模型与训练设置 | 训练分类器，通过验证集选择最佳模型并保存权重 |
| 预测与评估 | 已训练任务和带标签的测试集 | 使用模型进行预测，输出分类指标 |
| 可视化 | 已训练任务、待分析的数据和绘图设置 | 生成投影或证据图；保存的中间状态还可用于过程绘图和视频 |

以下命令以自有数据路径为例，运行前请替换为实际文件，路径均相对于项目根目录。可以通过 `--set KEY=VALUE` 设置参数，也可以通过 `--config` 读取 JSON；同时使用时，`--set` 覆盖 JSON 中的对应值。第 5 节再用三个具体数据集展示完整流程。

下列模型命令均为本次运行自动选择设备：矩阵模型使用 `--set device=auto`；3D／4D、CNN 和 Attention 模型使用 `--set runtime.device=auto`。这些命令行覆盖不会修改已有 JSON 配置或已保存的模型参数文件。

#### 4.1 准备与检查自己的数据

本入口将用户已有的本地数据整理为 Landmark 模型可用的 PT。提供数值表格／数组、带标签的图片或序列文件，选择目标输入格式（`BF`、`BLD` 或 `BCHW`），再设置输出位置与划分方式。程序完成读取与检查、格式转换，并按需生成训练／验证／测试集；已有 PT 也可检查或重新划分。源数据下载及数据集特有的准备过程由各实验程序单独处理。

对于特征矩阵，将 CSV 整理为每行一个样本，包含特征列和标签列。以下命令读取 `input.csv`，以 `target` 为标签列，转换并生成 `train.pt`、`val.pt` 和 `test.pt`：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
# 将 custom_matrix/input.csv、target 和输出路径替换为自己的文件、标签列名及目录。
python src/data.py --lang cn --set \
  option=1 inputFile=dataFiles/custom_matrix/input.csv labelName=target \
  outputFileNum=3 valScale=0.15,0.15 outputFileName=train,val,test \
  outputDir=dataFiles/custom_matrix seed=42 inspectFeatures=false --yes
```

转换过程保留特征名称、样本标识和标签映射。若已有由该程序生成的矩阵 PT，可通过 `option=2` 进行划分：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
python src/data.py --lang cn --set \
  option=2 inputFile=dataFiles/custom_matrix/input.pt \
  outputFileNum=3 valScale=0.15,0.15 outputFileName=train,val,test \
  outputDir=dataFiles/custom_matrix seed=42 inspectFeatures=false --yes
```

数值序列和图像也通过同一入口转换并划分为训练、验证和测试 PT。序列选择 `BLD`，图像选择 `BCHW`。NPZ 或 PT 可包含 `x`、`y`；NPY 特征使用独立标签文件。图片目录可以按类别建立子目录，也可以配合标签表使用。

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
# 将所有 custom_* 路径替换为自己的对应文件或目录。
# 序列特征：[N, L, D]；标签：[N] 或 [N, K]。
python src/data.py --lang cn --input-format BLD \
  --inputFile dataFiles/custom_sequence/features.npy \
  --label-file dataFiles/custom_sequence/labels.npy \
  --outputFileNum 3 --outputFileName train,val,test --valScale 0.15,0.15 \
  --seed 42 --output-dir dataFiles/custom_sequence --device auto --yes

# 图片目录：custom_image/source/<类别名>/<图片文件>。
python src/data.py --lang cn --input-format BCHW --source-type images \
  --inputFile dataFiles/custom_image/source --image-mode RGB --image-size 28 28 \
  --outputFileNum 3 --outputFileName train,val,test --valScale 0.15,0.15 \
  --seed 42 --output-dir dataFiles/custom_image --device auto --yes
```

使用标签表时，通过 `--label-file labels.csv` 指定：`file` 列保存源文件相对路径，`target` 列保存类别标签；其他列名使用 `--file-column` 和 `--labelName` 指定。多标签表格通过 JSON 或 `--set` 设置 `labelColumns`，数组标签使用 `[N, K]` 二值矩阵。数组字段不是 `x`、`y` 时，使用 `--feature-field`、`--label-field` 指定。

| 数据 | N 个样本的特征形状 | 标签形状 |
| --- | --- | --- |
| 特征向量 | `[N, F]` | `[N]` 类别索引，或 `[N, K]` 二值标签 |
| 数值序列 | `[N, L, D]` | `[N]` 类别索引，或 `[N, K]` 二值标签 |
| 图像／空间特征 | `[N, C, H, W]` | `[N]` 类别索引，或 `[N, K]` 二值标签 |

数值源支持 CSV/TSV（含 gzip）、Parquet、NPY/NPZ、PT/PTH、JSON/JSONL、HDF5、MAT（含 MATLAB 7.3 数值数组）。目录支持带标签的图片，或配标签表的序列文件集合。图片支持 JPG/JPEG、PNG、BMP 和单帧 TIFF。原始文本和五维体数据需要专用准备程序。 本地 WFDB `.hea`／`.dat` 支持带头信息校准参数的单文件交错 format-16 信号；多条记录使用序列目录及标签表。本地 ZIP 内的数值文件可通过 `--archive-member path/inside/archive.npz` 选择；配套的 WFDB 头文件和数据文件应位于相同相对目录。

源轴顺序不同时，使用 `--input-layout BDL`、`BHWC` 或 `BHW`。变长序列会填充并生成有效位置掩码，特征维数需一致。图片尺寸需相同，或通过 `--image-size HEIGHT WIDTH` 指定尺寸；`--image-mode` 选择 `RGB`、`L` 或 `preserve`，`--image-scale unit` 将 8 位像素值除以 255。

默认使用 `outputFileNum=3`、`valScale=0.15,0.15` 和 `seed=42`，生成 `train.pt`、`val.pt`、`test.pt`。自定义文件名通过 `outputFileName` 以英文逗号分隔，如 `fit,validation,holdout`（可带 `.pt` 后缀），矩阵、序列和图像的命名方式一致。设为 `outputFileNum=1` 可仅转换而不划分。输出三个文件时，`valScale=0.15,0.15` 先选取验证样本，再从剩余数据中选取测试样本，最终剩余部分作为训练集；每个值均作用于当前剩余样本。通过 `seed` 复现随机划分，或通过 `shuffleIdx` 提供明确的样本顺序。各集合的特征顺序和标签编码需一致，归一化仅使用训练集拟合。数据集特有的官方划分由第 5 节的准备程序处理。生成的 PT 包含对应数据与样本元信息，可用于训练、预测和可视化。

准备完成后，可检查输入形状、标签和字段，检查功能也支持字典型 PT：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
python src/data.py --lang cn --inspect-data dataFiles/custom_matrix/train.pt --inspect-format auto
```

自定义准备程序可复用 `common.datasets.dataset_process`：`read_source`／`read_table` 读取本地文件或内存表，`prepare_arrays` 转换数组，`split_sample_indices` 提供默认划分，`validate_split_indices`／`subset_samples`／`save_dataset` 用于校验并导出外部定义的划分。源文件获取、标签含义和特殊划分规则由准备程序补充；`src/` 不包含数据下载。

数据处理参数也可以保存为自己的 JSON，通过 `--config` 运行。使用引导式操作时，运行 `python src/data.py --lang cn`，选择数据处理、数据检查或 JSON 处理。实验数据集的下载与准备程序在第 5 节介绍。

#### 4.2 使用自己的数据训练模型

`--engine matrix` 选择矩阵实现，`modelMode` 进一步选择 Dense 或 Sparse/Offload，默认 Dense。CNN–Landmark 与 Attention–Landmark 通过各自骨干提取特征，由 Landmark 分类头完成分类，并非直接使用普通 CNN 或 Transformer 分类器。

根据特征的组织方式选择模型。训练集用于拟合模型，验证集用于选择最佳状态；测试评估和可视化可在训练完成后，分别通过第 4.3、4.4 节的入口执行。

| 模型 | 选择的输入格式 | 使用场景 |
| --- | --- | --- |
| 矩阵 Landmark（Dense） | `BF`；`modelMode=dense` | 数值特征矩阵，可包含离散特征 |
| 矩阵 Landmark（Sparse/Offload） | `BF`；`modelMode=sparse` | 稀疏参数更新及可选参数表卸载 |
| 序列 Landmark（`landmark3d`） | `BLD` | Token 或时间序列特征 |
| 空间 Landmark（`landmark4d`） | `BCHW` | 空间特征图或图像 |
| 分层 CNN–Landmark（`cnn`） | `BF`、`BLD`、`BCHW` | 分层提取序列或图像特征 |
| 分层 Attention–Landmark（`attention`） | `BF`、`BLD`、`BCHW` | 数值 Token 或图像 Patch 的注意力建模 |

`B` 为批量大小，`F` 为特征数，`L` 为序列长度，`D` 为特征宽度，`C/H/W` 为通道／高度／宽度。单标签任务每个样本对应一个类别，多标签任务每个标签对应一个二值目标。各划分的特征顺序和标签编码应一致。入口处理数值数据；文本分词与编码需由预处理或自定义组件提供。

对于第 4.1 节得到的矩阵数据，可直接建立训练任务：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
python src/train.py --lang cn --engine matrix \
  --trainFile dataFiles/custom_matrix/train.pt --valFile dataFiles/custom_matrix/val.pt \
  --set device=auto outputDir=runs/my_matrix_task/model numLM=32 epoches=100 \
  enableVisualization=false saveNoVisCheckpoints=true checkpointInterval=10 --yes
```

对于序列／图像模型，`--new` 根据输入参数建立任务。下面分别训练一个序列多标签模型和一个图像单标签模型：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
# 数值序列的多标签分类。
python src/train.py --lang cn --new --set runtime.device=auto \
  task.type=multi_label model.type=landmark3d model.common.kernel=rbf \
  data.input_format=BLD \
  data.train_path=dataFiles/custom_sequence/train.pt \
  data.validation_path=dataFiles/custom_sequence/val.pt \
  paths.output_dir=runs/my_sequence_task/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes

# 图像的单标签分类。
python src/train.py --lang cn --new --set runtime.device=auto \
  task.type=single_label model.type=cnn model.common.kernel=rbf \
  data.input_format=BCHW \
  data.train_path=dataFiles/custom_image/train.pt \
  data.validation_path=dataFiles/custom_image/val.pt \
  paths.output_dir=runs/my_image_task/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes

# 数值序列的多标签 Attention–Landmark（BLD）。
python src/train.py --lang cn --new --set runtime.device=auto \
  task.type=multi_label model.type=attention model.common.kernel=cosine \
  model.common.lm_num=128 model.common.lm_dim=64 \
  model.attention.frontend=native model.attention.dim_model=64 \
  model.attention.num_layers=2 model.attention.num_heads=4 \
  model.attention.ff_dim=256 model.attention.readout=pool \
  model.attention.pos_max_len=512 \
  data.input_format=BLD \
  data.train_path=dataFiles/custom_sequence/train.pt \
  data.validation_path=dataFiles/custom_sequence/val.pt \
  paths.output_dir=runs/my_sequence_attention/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes

# 图像的单标签 Attention–Landmark（BCHW）；patch 4、stride 2，适用于 28×28 图像。
python src/train.py --lang cn --new --set runtime.device=auto \
  task.type=single_label model.type=attention model.common.kernel=cosine \
  model.common.lm_num=128 model.common.lm_dim=64 \
  model.attention.frontend=native model.attention.dim_model=64 \
  model.attention.num_layers=2 model.attention.num_heads=4 \
  model.attention.ff_dim=256 model.attention.readout=reassign \
  model.attention.patch_size=4 model.attention.patch_stride=2 \
  model.attention.pos_max_len=169 \
  data.input_format=BCHW \
  data.train_path=dataFiles/custom_image/train.pt \
  data.validation_path=dataFiles/custom_image/val.pt \
  paths.output_dir=runs/my_image_attention/model training.epochs=100 \
  visualization.enabled=false \
  output.save_process_checkpoints=true output.checkpoint_interval=10 --yes
```

模型规模、优化器、批量大小、精度、早停和保存方式可按任务调整，具体含义和默认值见 `--help-params` 中的模型与训练分类。矩阵参数使用 `trainFile`、`numLM` 等名称，序列／图像参数使用 `data.train_path`、`model.common.lm_num` 等名称，均可通过 `--set` 设置。Attention 的 `patch_size`／`patch_stride` 适用于 `BCHW` 图像输入；`pos_max_len` 必须覆盖 token 或 patch 数量。

可以将设置保存为 JSON，便于后续使用。先创建父目录（`mkdir -p runs/my_matrix_task`），再将下面的矩阵任务保存为 `runs/my_matrix_task/training.json`：

```json
{
  "trainFile": "dataFiles/custom_matrix/train.pt",
  "valFile": "dataFiles/custom_matrix/val.pt",
  "outputDir": "runs/my_matrix_from_json/model",
  "numLM": 32,
  "epoches": 100,
  "enableVisualization": false,
  "saveNoVisCheckpoints": true,
  "checkpointInterval": 10
}
```

读取该文件，并为本次运行修改训练轮次：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
python src/train.py --lang cn --config runs/my_matrix_task/training.json --set device=auto epoches=200 --yes
```

序列／图像 JSON 使用对应的嵌套字段，入口会根据配置识别实现。若以实验 JSON 为起点，应替换数据路径，并根据自己的任务检查模型、标签和预处理设置。实验的完整命令见第 5 节。

使用引导式训练时，运行 `python src/train.py --lang cn`，选择新建任务或从 JSON 训练，再选择模型并按提示填写参数。训练将 `paraDict.pt` 和 `bestStatDict.pt` 保存于任务目录。上述示例还每 10 轮保存一次中间状态，供后续过程可视化使用；只需最佳模型时，可关闭过程保存。

#### 4.3 使用已训练模型预测与评估

提供自己训练的任务目录，以及使用相同特征组织和标签编码的带标签测试文件。入口从 `paraDict.pt` 识别模型，并加载最佳权重：

```sh
# 将 custom_* 输入路径替换为自己的对应文件；my_* 任务路径指向自己的训练结果或输出目录。
python src/predict.py --lang cn \
  --split validation --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export --set runtime.device=auto --yes &&
python src/predict.py --lang cn \
  --split test --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export --set runtime.device=auto --yes
```

选定模型目录后，同一入口评估矩阵和序列／图像 Landmark 模型。核对验证集时，使用 `--split validation`，程序自动选择已登记的验证集；也可用 `--test-file` 指定输入。两种划分可共用同一评估根目录，其中保存 `validation_metrics.json` 与 `test_metrics.json`。若向已有指标文件重复运行同一划分，会触发覆盖提示；需要全新重跑时请使用新的根目录。矩阵任务还需将 `runtime.device=auto` 改为 `device=auto`。独立评估只读取测试数据，无需原训练集或验证集文件。多标签判定使用已保存的验证集校准阈值，或配置的固定阈值。

矩阵和序列／图像 Landmark 模型采用统一评估格式，包含 ACC、MCC、AUC、Precision、Recall、Specificity、F1 及逐类别混淆计数；零分母等情况按导出的 `zero_denominator_policy` 处理；null 应保留，不应替换为零。`--evaluation-output` 指定评估根目录；`--split validation` 保存到其 `validation_metrics.json`，默认 `--split test` 保存到其 `test_metrics.json`。未指定输出时，默认使用与 `model/` 同级的 `evaluation_export/`；通过 `--evaluation-output` 可指定其他目录，实验命令明确指定各自的 `runs/` 目录。可选的 `visualization_export/` 与两者同级。

已保存的过程 PT 位于对应实验的 `model/checkpoints/` 下。下方命令将评估结果保存到 `runs/` 下对应编号的实验目录。这些操作参数也可通过 `--set` 设置，或使用 `--config` 读取预测 JSON。使用引导式评估时，运行 `python src/predict.py --lang cn`，填写已训练任务、测试文件和输出目录。

预测出现 GPU 或 CPU 内存不足时，只需降低推理 batch size；这不会重新训练模型，也不会修改权重、结构、数据划分或判定阈值。序列／图像模型可将 `{"training": {"evaluation_batch_size": 1}}` 保存为独立 JSON，并通过 `--config` 传入；矩阵模型使用 `{"batchSize": 1}`。如果 GPU 仍无法运行，可在程序调用前设置 `CUDA_VISIBLE_DEVICES=-1`，并传入 `--device cpu`，改用 CPU float32。不同设备及精度可能产生少量数值差异，比较时应采用已记录参考指标对应的设备与精度，而不应修改模型或指标定义。

```sh
# 示例：上方自定义序列／图像任务使用独立的 batch-size JSON。
mkdir -p runs
cat > runs/predict_batch1.json <<'EOF'
{"training": {"evaluation_batch_size": 1}}
EOF
python src/predict.py --lang cn --split test \
  --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export_batch1 \
  --config runs/predict_batch1.json --set runtime.device=auto --yes

# CPU 回退：环境变量在程序调用之前设置。
CUDA_VISIBLE_DEVICES=-1 python src/predict.py --lang cn --split test \
  --task-dir runs/my_image_task/model \
  --evaluation-output runs/my_image_task/evaluation_export_cpu \
  --config runs/predict_batch1.json --device cpu --yes
```

```text
<experiment>/
├── model/
│   └── checkpoints/
├── evaluation_export/
│   ├── validation_metrics.json
│   └── test_metrics.json
└── visualization_export/  # 可选：图片、视频等
```

#### 4.4 可视化模型预测与证据

可视化读取最佳权重、参数 PT 及其中登记的数据路径，不启动训练。默认只输出最佳权重对应的静态主图；使用其他数据时才显式指定数据文件。

矩阵模型会为训练／验证样本及 Landmark 生成一张 UMAP 图：

```sh
# 将 my_* 替换为自己的任务与输出目录。
MATRIX_MODEL=runs/my_matrix_task/model
MATRIX_FIGURES=runs/my_matrix_task/visualization_export
python src/visualize.py --lang cn --engine matrix \
  --task-dir "$MATRIX_MODEL" --best-only \
  --config src/common/resources/visualization/default.json \
  --output-dir "$MATRIX_FIGURES" --device auto \
  --set batchSize=1 make_video=false show_landmark_trajectory=false --yes
```

序列／图像模型默认解释验证集样本 0。`--best-only` 跳过全部过程状态，`video_mode=none` 关闭视频；下例只开启主图：

```sh
# 将 my_* 替换为自己的任务与输出目录。
IMAGE_MODEL=runs/my_image_task/model
IMAGE_FIGURES=runs/my_image_task/visualization_export
python src/visualize.py --lang cn \
  --task-dir "$IMAGE_MODEL" --best-only --split val \
  --config src/common/resources/visualization/sequence.json \
  --output-dir "$IMAGE_FIGURES" --device auto \
  --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
    video_mode=none save_best=true save_primary_figure=true \
    save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
    save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

静态图保存在 `visualization_export/best/` 下。多标签解释可通过 `target_mode=selected target_classes='[0]'` 选择标签 0，或使用 `target_mode=all`；标签编号必须遵循模型登记的标签顺序。

过程视频是可选操作。随附过程 checkpoint 仅存在于 GSE-083、BR-128 与 P100-055；Random Forest 不提供本项目的 Landmark 可视化。RetinaMNIST、DermaMNIST、OrganSMNIST、PTB-XL 500 Hz 及最终 Attention 模型仅提供最佳权重。其他编号需要重新训练并保存至少两个过程状态：矩阵训练设置 `saveNoVisCheckpoints=true checkpointInterval=10`，序列／图像训练设置 `output.save_process_checkpoints=true output.checkpoint_interval=10`。不要将不同训练任务的状态混用。

| 实验组 | 随附过程 checkpoint |
| --- | --- |
| GSE211146 | GSE-083，76 个状态 |
| BreastMNIST | BR-128，193 个状态 |
| PTB-XL 100 Hz | P100-055，40 个状态 |

需要过程回放时，取消下方对应命令的注释。矩阵模型先恢复过程图再汇总视频；序列／图像通过一条命令完成。视频及过程帧写入独立的 `process/` 子目录，保留默认静态图：

```sh
# python src/visualize.py --lang cn --engine matrix \
#   --parameters "$MATRIX_MODEL/paraDict.pt" \
#   --config src/common/resources/visualization/default.json \
#   --output-dir "$MATRIX_FIGURES/process" --device auto \
#   recover-dir --modelDir "$MATRIX_MODEL/checkpoints" --visInterval 1 \
#   --set batchSize=1 show_landmark_trajectory=true --yes &&
# python src/visualize.py --lang cn --engine matrix video \
#   --inputDir "$MATRIX_FIGURES/process" \
#   --output "$MATRIX_FIGURES/process/videos/umap_training.mp4" --fps 10 --yes

# python src/visualize.py --lang cn \
#   --task-dir "$IMAGE_MODEL" --split val \
#   --config src/common/resources/visualization/sequence.json \
#   --output-dir "$IMAGE_FIGURES/process" --device auto \
#   --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
#     video_mode=mp4 video_include_best=false save_best=false save_primary_figure=true \
#     save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
#     save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

过程回放使用已保存状态，无法恢复未保存的轮次。序列／图像读取全部数值命名的 `epoch_*.pt`；`replay_interval` 不过滤已有状态。GSE-083 含实际初始状态；BR-128 与 P100-055 从其最早保存的过程状态开始。

<a id="user-cn-visual-controls"></a>

Landmark 3D 提供 Token／时间位置的 Landmark 响应，Landmark 4D 提供空间证据；CNN 与 Attention 提供多个尺度或层的证据。单标签共识图使用目标类证据减去当前模型状态下 logit 最高的其他类别证据。多标签任务则独立解释各个 sigmoid 标签：正证据支持该标签，负证据反对该标签，不减去其他标签。训练时若采用验证集阈值校准模式，评估和多标签可视化均复用已记录的验证集判定阈值。

提供的 CNN 配置以各层证据绝对值的第 95 百分位数归一化，并将结果截断到 [-1, 1]。共识方向取带符号证据的均值；强度由证据幅度的正则化几何均值与跨层连续一致性因子共同确定。主图展示带符号的共识强度；可选的稀疏 ROI 保留强度不低于 0.15 与强度第 80 百分位数两者较大值的位置。这些归一化、聚合与阈值选择属于解释方法，记录在提供的 JSON 和导出元数据中。

生成的图形将模型的类别证据映射至输入空间。为便于检查，证据按空间或序列坐标插值对齐，因此对齐是近似的，不能视为像素／时间点的精确归因。图形表示模型对所选目标的证据，不应直接解释为生物学机制或临床有效性。

通过 `--output-dir` 指定可视化根目录；重复导出时按提示选择覆盖、更换目录或取消。默认静态图位于 `best/`，上述可选命令将过程帧和视频写入 `process/`。序列／图像另记录 `visualization_summary.json` 及多标签逐目标 `frame_metadata.json`。默认只开启主图；恢复训练历史需要已有过程状态。使用引导式操作时，运行 `python src/visualize.py --lang cn`，依次选择任务、数据、配置与输出目录。

#### 4.5 结果文件

各功能将结果写入指定的输出目录。通用矩阵转换产生所需的数据 PT，实验数据准备程序还保存处理记录；训练结果保存在任务目录，独立评估和绘图可以使用各自的输出位置。

| 输出 | 文件与用途 |
| --- | --- |
| 实验数据准备 | `train.pt`、`val.pt`、`test.pt`；`preprocessing.json` 记录处理信息；GSE211146 在各划分目录保存 `split.json` 和 `split_manifest.csv`；PTB-XL 另保存 `index.csv` |
| 通用数据转换与划分 | 数据 PT，如 `train.pt`、`val.pt`、`test.pt` |
| 训练 | `paraDict.pt`（模型元信息及任务设置）、`bestStatDict.pt`（最佳权重）、`logs/train.log` |
| CNN 参考指标 | `model/` 同级的 `evaluation_export/validation_metrics.json`、`evaluation_export/test_metrics.json` |
| 最终 Attention 参考指标 | `evaluation_export/validation_metrics.json`；记录的测试导出位于 `evaluation_export_test/test_metrics.json` |
| 可选过程权重 | `checkpoints/epoch_*.pt`；每个文件保存对应轮次的完整模型状态 |
| 独立评估 | 指定评估根目录下的 `validation_metrics.json` 或 `test_metrics.json` |
| 矩阵 UMAP | 静态图 `visualization_export/best/umap.png`；可选过程帧及视频位于 `visualization_export/process/` |
| 序列／图像解释 | 静态主图位于 `visualization_export/best/`；可选过程帧及视频位于 `visualization_export/process/`；`visualization_summary.json` 记录选样与配置 |

各图像、心电及受体标签数据目录内的 `preprocessing.json` 记录处理规则；GSE211146 转移潜能数据在各划分目录的 `split.json` 中记录处理规则、类别顺序、划分标识、源行号列表和样本数，`split_manifest.csv` 记录每个细胞的源文件行、Tumor_ID、转移潜能类别和集合归属；PTB-XL 的 `index.csv` 对应记录、患者、折次和标签。训练与评估直接读取数据 PT。处理新的心电数据或恢复原始量纲时，应保留归一化记录。多标签图片另保存逐目标 `frame_metadata.json`，记录样本、标签、概率及阈值。

后续预测和可视化需要保留同一任务的 `paraDict.pt` 与 `bestStatDict.pt`；绘制训练过程时，还需保留中间 PT。


<a id="user-cn-examples"></a>

### 5. 完整示例

CNN 参考实验在 `example/<数据集>/experiment/<实验编号>/training.json` 下提供训练配置；最终 Attention 模型使用 `experiments/<组>/<数据集>/<ID>/training.json`（GSE Landmark 和随机森林示例分别存放）。所选 JSON 与模型目录共同确定配置。JSON 保留训练精度、编译等设置。重新训练从头开始，跨硬件运行仍可能有数值差异。默认评估和静态图读取所选参数 PT 登记的数据，可选训练读取所选 JSON；若使用新准备的数据，请显式覆盖配套训练／验证路径。

以下分别用基因表达矩阵、单标签图像和多标签心电序列，展示从数据准备到训练、测试评估和可解释性分析的完整过程。可以使用提供的材料跳过相应步骤，也可以从头运行。这里给出命令行操作；引导式操作可进入第 4 节介绍的对应功能。

| 示例 | 输入 | 任务与最终输出 |
| --- | --- | --- |
| GSE211146 | `BF` 基因表达矩阵 | 转移潜能三分类、测试指标和 UMAP |
| BreastMNIST | `BCHW`，`1×28×28` | 图像二分类、指标与图像解释 |
| PTB-XL 100 Hz | `BLD`，`1000×12` | 五个独立标签、指标与序列解释 |

<a id="user-cn-gse211146"></a>

#### 5.1 GSE211146

本例使用 `metastatic_potential_group` 标签进行三分类和 UMAP 可视化，默认选择独立三肿瘤可视化实验 GSE-083。项目提供以下模型：

| 模型 | 标签／用途 | 实验编号 |
| --- | --- | --- |
| Landmark | `receptor_status` | GSE-001–GSE-022 |
| Landmark | `metastatic_potential_group`; Leave-One-Tumor-Out cross-validation | GSE-027, GSE-032, GSE-037, GSE-042, GSE-047, GSE-052, GSE-057, GSE-062, GSE-067, GSE-072, GSE-077, GSE-082 |
| Landmark | `metastatic_potential_group`; 可视化 | GSE-083 |

先设置以下路径：数据和模型变量指向随附材料，运行目录用于保存新结果：

```sh
GSE_DATA=example/gse211146/dataFiles/visual
GSE_ID=GSE-083  # 随附参考模型；修改编号可检查其他实验。
GSE_MODEL="example/gse211146/experiment/$GSE_ID/model"
GSE_RUN="example/gse211146/runs/$GSE_ID"
GSE_EVALUATION="$GSE_RUN/evaluation_export"
GSE_FIGURES="$GSE_RUN/visualization_export"
```

| 路径变量 | 使用提供的材料 | 自行完成对应步骤后 |
| --- | --- | --- |
| `GSE_DATA` | `example/gse211146/dataFiles/visual` | 数据处理后改为 `example/gse211146/dataFiles/reproduced/visual` |
| `GSE_MODEL` | `example/gse211146/experiment/GSE-083/model` | 训练后改为 `$GSE_RUN/model` |
| `GSE_RUN` | 自行运行的输出 | `example/gse211146/runs/GSE-083` |

##### 5.1.1 数据准备

**如果使用提供的 `example/gse211146/dataFiles/visual/` 数据，可跳过本小节，继续训练部分。** 该目录包含 `train.pt`、`val.pt` 和 `test.pt`。

官方源文件：计数矩阵 (https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211146/suppl/GSE211146_SS2_raw_counts.csv.gz)、元信息 (https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211146/suppl/GSE211146_SS2_metadata.csv.gz)。手动下载后放入 `example/gse211146/dataFiles/raw/`，或由准备程序自动下载缺少的源文件。

本流程使用 `--gse-split visualization`：留出 HCI005、H5471、HCI010 作为测试集，其余细胞以种子 42 按标签分层划分，得到 Train 927、Val 398、Test 765。程序会复用已有源文件，并生成新的处理后 PT 数据。

```sh
python example/gse211146/dataFiles/prepare.py --lang cn --gse-split visualization --yes &&
GSE_DATA=example/gse211146/dataFiles/reproduced/visual
```

其他数据准备选项为：`training` 表示 12 折 Leave-One-Tumor-Out 划分，`receptor_status` 表示受体标签二分类，`both` 表示两种转移潜能协议，`all` 表示全部三种。12 折每次留出一个完整肿瘤作为测试集；将 SHA256(`42:<留出肿瘤 ID>`) 的前四个字节按大端整数解释，作为该折的随机种子，打乱剩余细胞后按 7∶3 分配 Train/Validation。两种转移潜能协议的测试肿瘤均与 Train/Validation 隔离，但 Train 与 Validation 可以包含来自同一肿瘤的细胞。受体标签保留原二分类及固定划分。

##### 5.1.2 模型训练

**如果使用提供的 `example/gse211146/experiment/GSE-083/model/` 模型，可跳过本小节，继续预测部分。** 两个核心模型文件为 `paraDict.pt` 和 `bestStatDict.pt`。

下方命令读取所选实验 JSON 的模型、优化和数据设置，仅更改输出路径并自动选择设备。若使用新准备的数据，请在 `--set` 后增加 `"trainFile=$GSE_DATA/train.pt" "valFile=$GSE_DATA/val.pt"`，确保与所选实验的划分匹配。过程保存遵循 JSON，评估和可视化在后续步骤单独执行：

```sh
python src/train.py --lang cn --config "example/gse211146/experiment/$GSE_ID/training.json" --set device=auto "outputDir=$GSE_RUN/model" --yes &&
GSE_MODEL="$GSE_RUN/model"
```

##### 5.1.3 预测与评估

**如果使用提供的评估结果，查看 `example/gse211146/experiment/GSE-083/evaluation_export/` 中的验证／测试指标，可跳过本小节，继续可视化部分。**

跳过训练时，`GSE_MODEL` 仍指向提供的模型；自行训练后，它已指向新任务。下面评估所选模型的最佳权重，依次运行验证集和测试集；数据路径按所选模型参数 PT 的登记值读取：

```sh
python src/predict.py --lang cn --split validation --task-dir "$GSE_MODEL" --evaluation-output "$GSE_EVALUATION" --set device=auto --yes &&
python src/predict.py --lang cn --split test --task-dir "$GSE_MODEL" --evaluation-output "$GSE_EVALUATION" --set device=auto --yes
```

验证指标保存在 `$GSE_EVALUATION/validation_metrics.json`，测试指标保存在 `$GSE_EVALUATION/test_metrics.json`。

Leave-One-Tumor-Out 的单个测试折仅含一种真实类别。按当前导出规则，该折整体 MCC、AUC、Precision、Recall、Specificity 和 F1 为 null；ACC 与逐类别混淆计数仍可查看。


随机森林使用独立 CPU 入口 `example/gse211146_random_forest/src/predict.py`；完整命令见 Zenodo 实验指南。

##### 5.1.4 可视化与结果查看

默认读取所选模型参数 PT 中登记的数据，输出最佳权重对应的静态主图，不回放过程状态。矩阵图展示配套的训练／验证样本及 Landmark。

```sh
python src/visualize.py --lang cn --engine matrix \
  --task-dir "$GSE_MODEL" --best-only \
  --config src/common/resources/visualization/default.json \
  --output-dir "$GSE_FIGURES" --device auto \
  --set batchSize=1 make_video=false show_landmark_trajectory=false --yes

# 可选过程视频：本组仅 GSE-083 随附过程 PT；需要时取消注释以下命令。
# 其他编号需先按其 JSON 重训并开启过程 PT 保存，再将模型变量指向新任务。
# 至少保留两个过程状态；视频输出到图片目录下的 process/。
# python src/visualize.py --lang cn --engine matrix \
#   --parameters "$GSE_MODEL/paraDict.pt" \
#   --config src/common/resources/visualization/default.json \
#   --output-dir "$GSE_FIGURES/process" --device auto \
#   recover-dir --modelDir "$GSE_MODEL/checkpoints" --visInterval 1 \
#   --set batchSize=1 show_landmark_trajectory=true --yes &&
# python src/visualize.py --lang cn --engine matrix video \
#   --inputDir "$GSE_FIGURES/process" \
#   --output "$GSE_FIGURES/process/videos/umap_training.mp4" --fps 10 --yes
```

静态主图位于 `$GSE_FIGURES/best/`；可选过程图与视频位于 `$GSE_FIGURES/process/`。`GSE211146_Visualization.zip` 提供 GSE-083 Movie，位于 `example/gse211146/experiment/GSE-083/visualization/matrix_GSE-083.mp4`（76 帧，包含初始状态）。其他编号的评估和静态图自动使用其登记的数据；重新准备数据后，才显式覆盖对应路径。

<a id="user-cn-breastmnist"></a>

#### 5.2 BreastMNIST

本例使用同一组 1×28×28 乳腺超声图像，提供两种模型选择：CNN–Landmark `BR-128` 与 Attention–Landmark `BR-A`。两者均可执行验证／测试评估并生成最佳权重的静态证据图。

| 选择 | 论文模型 | 实验 ID | 随附模型目录 |
| --- | --- | --- | --- |
| CNN–Landmark | BR-128 | `BR-128` | `example/breastmnist/experiment/BR-128/model` |
| Attention–Landmark | BR-A | `g2_dn_breastmnist_l4_w128` | `experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/model` |

先设置以下路径：CNN 为默认参考，Attention 变体使用同一处理后的数据：

```sh
MED_DATA=example/breastmnist/dataFiles
# CNN 参考（默认）
MED_MODEL=example/breastmnist/experiment/BR-128/model
MED_TRAIN_JSON=example/breastmnist/experiment/BR-128/training.json
MED_RUN=example/breastmnist/runs/BR-128
# Attention 变体（同一数据）：
# MED_MODEL=experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/model
# MED_TRAIN_JSON=experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/training.json
# MED_RUN=runs/BR-A
MED_EVALUATION="$MED_RUN/evaluation_export"
MED_FIGURES="$MED_RUN/visualization_export"
```

| 路径变量 | 使用提供的材料 | 自行完成对应步骤后 |
| --- | --- | --- |
| `MED_DATA` | `example/breastmnist/dataFiles` | 数据处理后改为 `example/breastmnist/dataFiles/reproduced` |
| `MED_MODEL` | CNN：`example/breastmnist/experiment/BR-128/model`；Attention：`experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/model` | 训练后改为 `$MED_RUN/model` |
| `MED_TRAIN_JSON` | CNN：`example/breastmnist/experiment/BR-128/training.json`；Attention：`experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/training.json` | 所选训练 JSON |
| `MED_RUN` | 自行运行的输出 | CNN：`example/breastmnist/runs/BR-128`；Attention：`runs/BR-A` |

##### 5.2.1 数据准备

**如果使用提供的 `example/breastmnist/dataFiles/` 数据，可跳过本小节，继续训练部分。** 该目录包含 `train.pt`、`val.pt` 和 `test.pt`。

官方数据集：<https://medmnist.com/>。源文件：<https://zenodo.org/records/10519652>。

BreastMNIST 直接下载：<https://zenodo.org/records/10519652/files/breastmnist.npz?download=1>。

将 NPZ 源文件放入 `example/breastmnist/dataFiles/raw/`，无需解压。使用所选示例中的准备程序下载或复用源文件，保持其官方训练／验证／测试划分。本流程选择 BreastMNIST；运行其他图像实验时，使用下表中对应的数据准备命令及训练 JSON。

准备程序会使用目录中已有的源文件，下载缺少的文件，并生成处理后的 PT 数据。大型文件自动下载可能较慢，也可从上述官方链接手动下载，放入指定目录后运行同一准备命令。

```sh
python example/breastmnist/dataFiles/prepare.py --lang cn --yes &&
MED_DATA=example/breastmnist/dataFiles/reproduced
```

| 数据集 | 数据准备命令 |
| --- | --- |
| BreastMNIST | `python example/breastmnist/dataFiles/prepare.py --lang cn --yes` |
| RetinaMNIST | `python example/retinamnist/dataFiles/prepare.py --lang cn --yes` |
| DermaMNIST | `python example/dermamnist/dataFiles/prepare.py --lang cn --yes` |
| OrganSMNIST | `python example/organsmnist/dataFiles/prepare.py --lang cn --yes` |

##### 5.2.2 模型训练

**如果使用任一随附模型，可跳过本小节，继续预测部分。** 两个核心模型文件为 `paraDict.pt` 和 `bestStatDict.pt`。

下方命令读取所选训练 JSON 的模型、优化和数据设置，仅更改输出路径并自动选择设备。若使用新准备的数据，请在 `--set` 后同时增加三个匹配路径：`"data.train_path=$MED_DATA/train.pt" "data.validation_path=$MED_DATA/val.pt" "data.test_path=$MED_DATA/test.pt"`。过程保存遵循 JSON，评估和可视化在后续步骤单独执行：

```sh
python src/train.py --lang cn --config "$MED_TRAIN_JSON" --set runtime.device=auto "paths.output_dir=$MED_RUN/model" --yes &&
MED_MODEL="$MED_RUN/model"
```

##### 5.2.3 预测与评估

**如果使用随附评估结果，可跳过本小节，继续可视化部分。** CNN `BR-128` 的验证／测试指标位于 `example/breastmnist/experiment/BR-128/evaluation_export/`；Attention `BR-A` 的验证指标位于 `experiments/medmnist_attention/breastmnist/g2_dn_breastmnist_l4_w128/evaluation_export/`，测试指标位于 `evaluation_export_test/`。

跳过训练时，`MED_MODEL` 仍指向提供的模型；自行训练后，它已指向新任务。下面从所选模型参数 PT 登记的数据路径评估其最佳权重：

```sh
python src/predict.py --lang cn --split validation --task-dir "$MED_MODEL" --evaluation-output "$MED_EVALUATION" --set runtime.device=auto --yes &&
python src/predict.py --lang cn --split test --task-dir "$MED_MODEL" --evaluation-output "$MED_EVALUATION" --set runtime.device=auto --yes
```

验证指标保存在 `$MED_EVALUATION/validation_metrics.json`，测试指标保存在 `$MED_EVALUATION/test_metrics.json`。比较顶层 F1 前应读取 `averaging` 字段。`BR-A` 的历史训练导出使用 `multiclass_macro`，公开预测导出报告 `binary_report_positive`（正类 F1）；ACC、AUC、MCC 与 per-class 数值可直接比较。

##### 5.2.4 可视化与结果查看

默认读取所选模型参数 PT 登记的数据，输出最佳权重对应的静态主图，不回放过程状态。默认选择验证集样本 0。

```sh
python src/visualize.py --lang cn \
  --task-dir "$MED_MODEL" --best-only --split val \
  --config src/common/resources/visualization/sequence.json \
  --output-dir "$MED_FIGURES" --device auto \
  --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
    video_mode=none save_best=true save_primary_figure=true \
    save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
    save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes

# 可选过程视频：本组仅 BR-128 随附过程 PT；需要时取消注释以下命令。
# BR-A 仅提供最佳权重。若需过程视频，请开启过程 PT 保存重新训练，
# 并使用新的模型目录；至少保留两个过程状态。
# python src/visualize.py --lang cn \
#   --task-dir "$MED_MODEL" --split val \
#   --config src/common/resources/visualization/sequence.json \
#   --output-dir "$MED_FIGURES/process" --device auto \
#   --set sample_mode=indices sample_indices='[0]' target_mode=best_pred \
#     video_mode=mp4 video_include_best=false save_best=false save_primary_figure=true \
#     save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
#     save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

静态主图位于 `$MED_FIGURES/best/`；可选过程图与视频位于 `$MED_FIGURES/process/`。CNN 证据写入 `stage3_cnn/`，Attention 证据写入 `stage4_attention/`。重新准备数据后，才显式覆盖对应路径。

RetinaMNIST、DermaMNIST、OrganSMNIST 及其 Attention 变体的完整命令见 Zenodo 实验指南。

<a id="user-cn-ptbXL100HZ"></a>

#### 5.3 PTB-XL 100 Hz

本例使用 1000×12 心电序列，提供两种模型选择：CNN–Landmark `P100-055` 与最终 Attention–Landmark `PTB-A100`。两者均预测五个诊断标签；Attention 模型使用 80/40 ms 滑窗 token（`BLD`）。

| 选择 | 论文模型 | 实验 ID | 随附模型目录 |
| --- | --- | --- | --- |
| CNN–Landmark | P100-055 | `P100-055` | `example/ptbXL100HZ/experiment/P100-055/model` |
| Attention–Landmark | PTB-A100 | `g5_seed48_100_l8_w32` | `experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model` |

先设置以下路径：CNN 为默认参考，Attention 变体使用随附 token 划分：

```sh
PTB_CNN_DATA="example/ptbXL100HZ/dataFiles"
PTB_ATT_DATA="experiments/ptbxl_attention/data/100hz/tokens_80_40ms"
# CNN 参考（默认）
PTB_DATA="$PTB_CNN_DATA"
PTB_MODEL=example/ptbXL100HZ/experiment/P100-055/model
PTB_TRAIN_JSON=example/ptbXL100HZ/experiment/P100-055/training.json
PTB_RUN=example/ptbXL100HZ/runs/P100-055
# Attention 变体（取消注释以下四项赋值）：
# PTB_DATA="$PTB_ATT_DATA"
# PTB_MODEL=experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model
# PTB_TRAIN_JSON=experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/training.json
# PTB_RUN=runs/PTB-A100
PTB_EVALUATION="$PTB_RUN/evaluation_export"
PTB_FIGURES="$PTB_RUN/visualization_export"
```

| 路径变量 | 使用提供的材料 | 自行完成对应步骤后 |
| --- | --- | --- |
| `PTB_DATA` | CNN：`example/ptbXL100HZ/dataFiles`；Attention：`experiments/ptbxl_attention/data/100hz/tokens_80_40ms` | CNN：数据处理后改为 `example/ptbXL100HZ/dataFiles/reproduced`；Attention：保持随附 token 路径 |
| `PTB_MODEL` | CNN：`example/ptbXL100HZ/experiment/P100-055/model`；Attention：`experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model` | 训练后改为 `$PTB_RUN/model` |
| `PTB_TRAIN_JSON` | CNN：`example/ptbXL100HZ/experiment/P100-055/training.json`；Attention：`experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/training.json` | 所选训练 JSON |
| `PTB_RUN` | 自行运行的输出 | CNN：`example/ptbXL100HZ/runs/P100-055`；Attention：`runs/PTB-A100` |

##### 5.3.1 数据准备

**如果使用提供的 `example/ptbXL100HZ/dataFiles/` 数据，可跳过本小节，继续训练部分。** 该目录包含 `train.pt`、`val.pt` 和 `test.pt`。

官方 PTB-XL 1.0.3：<https://physionet.org/content/ptb-xl/1.0.3/>。

官方 ZIP：<https://physionet.org/content/ptb-xl/get-zip/1.0.3/>。自动获取通过已安装的 `boto3` 依赖访问官方公共源 `s3://physionet-open/ptb-xl/1.0.3/`。

手动获取时，将 `ptb-xl-1.0.3.zip` 或 `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip` 放入 `example/ptbXL100HZ/dataFiles/raw/`。程序直接读取 ZIP 并保存处理后的数据，不写出解压后的原始文件。也可复用 `example/ptbXL100HZ/dataFiles/raw/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` 下完整的单文件源（`ptbxl_database.csv`、`scp_statements.csv`、`records100/`、`records500/`）。

PhysioNet 网站的下载带宽限制说明见 <https://physionet.org/about/faqs/>。

本命令仅准备 100 Hz 原始心电，用于 CNN 路线；它不会创建或改写 Attention token 划分。Attention 路线 `PTB-A100` 使用 `experiments/ptbxl_attention/data/100hz/tokens_80_40ms/` 下的 80/40 ms token 划分；这些文件包含在 `PTB-XL_100Hz_Data.zip` 中，不由 `prepare.py` 生成。原始处理后心电为 `1000×12`；最终 Attention token 张量为 `249×96`（249 个窗口，每个窗口 12 导联 × 8 个采样点）。可选重新生成时，`scripts/prepare_sliding_tokens.py` 使用固定输入 `example/ptbXL100HZ/dataFiles/{train,val,test}.pt` 和固定输出 `experiments/ptbxl_attention/data/100hz/tokens_80_40ms/`，没有 `--input-dir` 或 `--output-dir` 参数，并会覆盖这些 token 文件。只能在独立工作副本中运行，不能针对正式资产或实验目录运行。使用 `example/ptbXL500HZ/dataFiles/prepare.py` 可单独准备 500 Hz。折次 1–8、9、10 分别对应训练、验证和测试；逐导联归一化使用训练集拟合。五个标签依次为 `NORM`、`MI`、`STTC`、`CD`、`HYP`。

准备程序会使用目录中已有的源文件，下载缺少的文件，并生成处理后的 PT 数据。大型文件自动下载可能较慢，也可从上述官方链接手动下载，放入指定目录后运行同一准备命令。

```sh
# 仅 CNN：本步骤将原始心电划分写入 reproduced/。
# Attention 路线请保持 PTB_DATA="$PTB_ATT_DATA"，不要运行本块。
python example/ptbXL100HZ/dataFiles/prepare.py --lang cn --yes &&
PTB_CNN_DATA="example/ptbXL100HZ/dataFiles/reproduced" &&
PTB_DATA="$PTB_CNN_DATA"
```

##### 5.3.2 模型训练

**如果使用任一随附模型，可跳过本小节，继续预测部分。** 两个核心模型文件为 `paraDict.pt` 和 `bestStatDict.pt`。

下方命令读取所选训练 JSON 的模型、优化和数据设置，仅更改输出路径并自动选择设备。若使用新准备的数据，请在 `--set` 后同时增加三个匹配路径：`"data.train_path=$PTB_DATA/train.pt" "data.validation_path=$PTB_DATA/val.pt" "data.test_path=$PTB_DATA/test.pt"`；CNN 使用原始心电划分，Attention 使用 token 划分。过程保存遵循 JSON，评估和可视化在后续步骤单独执行：

```sh
python src/train.py --lang cn --config "$PTB_TRAIN_JSON" --set runtime.device=auto "paths.output_dir=$PTB_RUN/model" --yes &&
PTB_MODEL="$PTB_RUN/model"
```

##### 5.3.3 预测与评估

**如果使用随附评估结果，可跳过本小节，继续可视化部分。** CNN `P100-055` 的验证／测试指标位于 `example/ptbXL100HZ/experiment/P100-055/evaluation_export/`；Attention `PTB-A100` 的验证指标位于 `experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/evaluation_export/`，测试指标位于 `evaluation_export_test/`。

跳过训练时，`PTB_MODEL` 仍指向提供的模型；自行训练后，它已指向新任务。下面从所选模型参数 PT 登记的数据路径评估其最佳权重：

```sh
python src/predict.py --lang cn --split validation --task-dir "$PTB_MODEL" --evaluation-output "$PTB_EVALUATION" --set runtime.device=auto --yes &&
python src/predict.py --lang cn --split test --task-dir "$PTB_MODEL" --evaluation-output "$PTB_EVALUATION" --set runtime.device=auto --yes
```

验证指标保存在 `$PTB_EVALUATION/validation_metrics.json`，测试指标保存在 `$PTB_EVALUATION/test_metrics.json`。PTB 模型使用一个在验证集校准的 probability cutoff，并应用于全部五个诊断标签；不是逐标签阈值。

##### 5.3.4 可视化与结果查看

默认读取所选模型参数 PT 登记的数据，输出最佳权重对应的静态主图，不回放过程状态。默认选择验证集样本 0。心电图解释独立的 NORM 标签（编号 0），沿用模型保存的判定阈值。

```sh
python src/visualize.py --lang cn \
  --task-dir "$PTB_MODEL" --best-only --split val \
  --config src/common/resources/visualization/sequence.json \
  --output-dir "$PTB_FIGURES" --device auto \
  --set sample_mode=indices sample_indices='[0]' target_mode=selected target_classes='[0]' \
    video_mode=none save_best=true save_primary_figure=true \
    save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
    save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes

# 可选过程视频：本组仅 P100-055 随附过程 PT；需要时取消注释以下命令。
# PTB-A100 仅提供最佳权重。若需过程视频，请开启过程 PT 保存重新训练，
# 并使用新的模型目录；至少保留两个过程状态。
# python src/visualize.py --lang cn \
#   --task-dir "$PTB_MODEL" --split val \
#   --config src/common/resources/visualization/sequence.json \
#   --output-dir "$PTB_FIGURES/process" --device auto \
#   --set sample_mode=indices sample_indices='[0]' target_mode=selected target_classes='[0]' \
#     video_mode=mp4 video_include_best=false save_best=false save_primary_figure=true \
#     save_scale_figures=false save_normalized_figure=false save_roi_mask=false \
#     save_raw_evidence=false save_landmark_heatmaps=false show_delta_panel=false --yes
```

静态主图位于 `$PTB_FIGURES/best/`；可选过程图与视频位于 `$PTB_FIGURES/process/`。CNN 证据写入 `stage3_cnn/`，Attention 证据写入 `stage4_attention/`。重新准备数据后，才显式覆盖对应路径。

P100-055 还随附 40 个过程 checkpoint 及 `PTB-XL_Visualization.zip` 中的 Token–Landmark Movie。PTB-A100 仅提供最佳权重，不随附过程轨迹或 Movie。可为 PTB-A100 生成静态 Token–Landmark UMAP：

```sh
python src/visualize.py --lang cn \
  --task-dir experiments/ptbxl_attention/100hz/g5_seed48_100_l8_w32/model \
  --token-umap --split val --token-sample-count 3 \
  --config configs/visualization/token_umap_paper.json \
  --output-dir runs/PTB-A100-umap --set runtime.device=auto --yes
```

PTB-XL 500 Hz 以及其余 Attention 变体（PTB-A500、BR-A、RE-A、DE-A、OR-A）见完整 Zenodo 实验指南；GitHub `example/README.md` 列出所需资产 ZIP。
