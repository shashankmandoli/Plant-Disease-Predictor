# Plant Disease Predictor — YOLO + DINOv3

Research project for plant-disease classification under cross-domain shift: **PlantVillage** is the source domain and **PlantDoc** is the unseen target domain.

The latest completed experiment is **Experiment C: source-only YOLO localization + frozen DINOv3 ViT-B/16 + the existing 16-class linear classifier**.

> **Current result:** Experiment C achieved **52.21% accuracy** and **0.4821 Macro-F1** on the fixed 136-image PlantDoc test set. Experiment B (frozen DINOv3 baseline) achieved 50.00% accuracy and 0.4602 Macro-F1. The paired exact McNemar test was not statistically significant (`p = 0.375`), so this is a numerical—not statistically conclusive—improvement.

## Repository layout

Recommended tracked structure:

```text
Plant-Disease-Predictor/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   └── YOLO_DINOv3_linear_FINAL_C_only.ipynb
├── docs/
│   └── README_latest_Experiment_C_YOLO_DINOv3.md
├── src/       # reusable Python modules, if available
├── configs/   # small config files, if available
└── scripts/   # setup/data scripts, if available
```

Update the notebook and documentation filenames to match the files actually committed. Large `data/`, `models/`, `results/`, cache, and environment folders should remain local or live in approved shared storage.

## Pipeline

```text
PlantDoc image
   ↓
Frozen YOLO11n checkpoint (trained on PlantVillage only)
   ↓
Highest-confidence detection → deterministic crop
   ↓
Frozen DINOv3 ViT-B/16 → 768-D CLS feature
   ↓
Existing Linear(768 → 16) classifier
   ↓
Prediction, metrics, confusion matrix, paired comparison, XAI
```

Experiment C reuses the classifier trained in Experiment B. PlantDoc must not be used for training, checkpoint selection, or hyperparameter/crop tuning.

## Current evaluation

| Metric | Experiment B: DINOv3 baseline | Experiment C: YOLO + DINOv3 |
|---|---:|---:|
| PlantDoc test images | 136 | 136 |
| Accuracy | 50.00% | 52.21% |
| Macro Precision | 0.4849 | 0.5128 |
| Macro Recall | 0.4905 | 0.5100 |
| Macro-F1 | 0.4602 | 0.4821 |
| Correct predictions | 68/136 | 71/136 |

Paired comparison: 4 predictions changed from incorrect to correct; 1 changed from correct to incorrect. Exact two-sided McNemar `p = 0.375`, not significant at 0.05.

**Localization caveat:** YOLO detected an object in all 136 images, but mean crop area was 89.02% and median crop area was 99.69% of the original image. Describe the method as **YOLO-guided localization with variable localization strength**, not uniformly precise leaf localization.

## Tested environment

Previously recorded working environment:

- Python 3.11.9
- PyTorch 2.14.1+cu126
- NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)
- Transformers 5.19.0
- Ultralytics 8.4.174
- NumPy 2.4.6
- Pandas 3.0.6

These versions reflect the recorded environment and are not a universal compatibility guarantee. Create and test a `requirements.txt` from the actual working environment. Install PyTorch according to the teammate's operating system, GPU driver, and the official selector: https://pytorch.org/get-started/locally/

## Setup from scratch (Windows PowerShell)

### 1. Install prerequisites

Install Git, Python 3.11, VS Code, and the VS Code **Python** and **Jupyter** extensions. For GPU inference, install a compatible NVIDIA driver.

```powershell
git --version
py -3.11 --version
```

### 2. Clone the repository

```powershell
git clone https://github.com/<YOUR-ORG-OR-USERNAME>/<YOUR-REPOSITORY>.git
cd <YOUR-REPOSITORY>
```

Replace the placeholders with the real GitHub repository URL/name.

### 3. Create a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, activate from Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### 4. Install PyTorch

Install the correct PyTorch build from https://pytorch.org/get-started/locally/. Verify CUDA support after installation; do not assume a separate CUDA toolkit installation guarantees that PyTorch can use the GPU.

### 5. Install dependencies

The notebook has used packages from these groups:

```text
transformers
ultralytics
datasets
numpy
pandas
scikit-learn
Pillow
matplotlib
seaborn
tqdm
captum
ipykernel
jupyter
```

Put the verified dependencies into `requirements.txt`, preferably with versions pinned from the working environment, then install:

```powershell
python -m pip install -r requirements.txt
python -m ipykernel install --user --name plant-disease-predictor --display-name "Python (Plant Disease Predictor)"
```

The list above is a checklist, not a tested lockfile. Review the environment's package versions before committing `requirements.txt`. Install PyTorch separately if needed to match the machine's CUDA setup.

### 6. Make project paths portable

The notebook may contain an absolute path tied to one computer. Replace it with a repository-relative root, for example:

```python
from pathlib import Path

PROJECT_ROOT = Path.cwd()
# If running with the notebook in notebooks/, you may need:
# PROJECT_ROOT = Path.cwd().parent
```

Check the notebook's current working directory in VS Code before selecting the correct root. Create all output directories under this root.

### 7. Obtain the required data and checkpoints

Large assets are intentionally excluded from Git. Teammates need access to the team's approved shared drive/artifact storage or documented download process.

Experiment C expects these assets at the paths used by the notebook:

1. **DINOv3 pretrained model**: `facebook/dinov3-vitb16-pretrain-lvd1689m` (downloaded through Hugging Face Transformers; follow its access/model-card terms).
2. **Experiment B linear classifier**: `results/experiment_B_dinov3/checkpoints/dinov3_linear_best.pt`.
3. **Frozen YOLO checkpoint**: `results/experiment_C_yolo_dinov3/yolo_source_best.pt`.
4. **PlantDoc dataset**: Hugging Face dataset `geraldmc/plantdoc-full`, revision `v0.1.0`.
5. **Experiment B predictions for paired comparison**: `results/experiment_B_dinov3/final_results/plantdoc_predictions.csv`.

The classifier checkpoint, YOLO checkpoint, and prediction CSV are generated artifacts and are not included by default. Store them in approved shared storage and copy them into the expected paths, or adapt the project to download them from your team's artifact location. Do not commit them directly if they make the repository too large.

The PlantVillage YOLO training data and annotations are needed only if reproducing YOLO training. For inference using the frozen checkpoint, the checkpoint and PlantDoc access are the main requirements.

### 8. Select the VS Code notebook kernel

Open the notebook, choose the `Python (Plant Disease Predictor)` kernel, and run:

```python
import torch
import transformers
import ultralytics
import datasets
import sklearn
from PIL import Image

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Transformers:", transformers.__version__)
print("Ultralytics:", ultralytics.__version__)
```

If CUDA is unavailable, inference may run on CPU but will be slower. Verify dependencies, paths, model access, and checkpoints before running all cells.

### 9. Run the notebook

Use the final C-only notebook committed to the repository and follow its documented cell order.

- Check that the required checkpoints and prediction CSV exist.
- Do not rerun YOLO training just to perform inference.
- Do not retrain the Experiment B classifier for Experiment C.
- The first run may download DINOv3 weights and create crop/feature caches, requiring internet and disk space.
- Keep PlantDoc test labels out of training, checkpoint selection, crop-policy tuning, and hyperparameter selection.

## Expected local outputs

These folders are generated and should usually remain out of Git:

```text
results/
├── experiment_B_dinov3/
│   ├── checkpoints/
│   ├── features/
│   └── final_results/
└── experiment_C_yolo_dinov3/
    ├── features/
    ├── plantdoc_crops/
    ├── xai/
    ├── yolo_source_best.pt
    ├── plantdoc_localization_manifest.csv
    ├── experiment_c_predictions.npy
    ├── experiment_c_probabilities.npy
    ├── experiment_c_true_labels.npy
    ├── experiment_c_metrics.json
    └── experiment_c_confusion_matrix.png
```

Exact files depend on the cells run. Version small summary tables/figures only if the team intentionally wants them tracked; otherwise use shared storage or GitHub Release assets.

## What to commit

**Commit:** source code, the final notebook, README/docs, a verified `requirements.txt`, small configs, setup scripts, and selected small result summaries.

**Do not commit:** `.venv/`, raw/extracted datasets, model weights, feature caches, crops, generated prediction arrays, temporary notebooks, logs, secrets, tokens, or absolute paths tied to a person's computer.

Use approved shared storage, Hugging Face Hub, or Git LFS for large assets only after checking team policy and storage quotas. Git LFS still has storage and bandwidth limits.

## First-time teammate checklist

- [ ] Clone repository
- [ ] Create Python 3.11 virtual environment
- [ ] Install compatible PyTorch/CUDA
- [ ] Install verified dependencies
- [ ] Select the notebook kernel
- [ ] Set a portable project root
- [ ] Obtain Experiment B classifier checkpoint
- [ ] Obtain frozen YOLO checkpoint
- [ ] Confirm PlantDoc dataset access
- [ ] Obtain Experiment B prediction CSV if paired analysis is required
- [ ] Run the environment verification cell
- [ ] Run the final C-only notebook in order
- [ ] Check results against the documented metrics

## Reproducibility rules

- Fixed target evaluation: 136 PlantDoc images, 16 classes.
- Experiment B and C must use identical test images and canonical label order.
- Do not use PlantDoc test labels for model training, checkpoint selection, crop tuning, threshold tuning, or model selection.
- Detection confidence is not proof of tight localization.
- Report accuracy, Macro-F1, per-class metrics, and the confusion matrix.
- The B-vs-C accuracy change is not statistically significant under the exact paired McNemar test (`p = 0.375`).
- Historical CNN/quantum results used earlier evaluation configurations and are not direct same-protocol comparisons without re-evaluation.

## Team contribution workflow

```powershell
git checkout -b feature/<short-description>
git status
git add README.md .gitignore requirements.txt notebooks/
git commit -m "Document reproducible project setup"
git push -u origin feature/<short-description>
```

Before pushing, inspect `git status` and confirm no datasets, checkpoints, environments, secrets, or oversized notebook outputs are staged.
