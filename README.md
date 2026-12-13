# DDR Retinal Disease Analysis

Reproducible notebooks for DDR diabetic retinopathy grading, lesion
segmentation, representation learning, and fusion. Classification uses grades
`0` through `4`; DDR grade `5` is treated as ungradable and excluded.

## Setup

Use Python 3.10 or newer and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the unmodified DDR data under `data/raw/`. The grading data must include
the official `train.txt`, `valid.txt`, and `test.txt` lists and corresponding
`train`, `valid`, and `test` image directories under `data/raw/DR_grading/`.
The original dataset and generated audit outputs are ignored by Git.

## Workflow

Run the notebooks in numerical order:

1. `01_explore.ipynb`: explore dataset splits, class distributions, dimensions, and annotations.
2. `02_preprocessing.ipynb`: verify crop, resize, normalization, and image-mask alignment.
3. `03_baseline_classique.ipynb`: classical descriptors and classifiers.
4. `04_embeddings_ssl_ae.ipynb`: SSL or autoencoder embeddings.
5. `05_finetuning_cnn.ipynb`: retinal grading with a CNN.
6. `06_ensembles.ipynb`: bagging, boosting, and stacking.
7. `07_segmentation_unet.ipynb`: lesion segmentation.
8. `08_fusion_seg_cls.ipynb`: classification and segmentation fusion.
9. `09_evaluation_erreurs.ipynb`: final metrics, Grad-CAM, and error analysis.

Configuration is stored in `config.yaml`. Shared functions are limited to:

- `src/data.py`: cropping, resizing, normalization, and PyTorch datasets.
- `src/metrics.py`: QWK, macro F1, Dice, and IoU.
- `src/utils.py`: configuration loading and reproducibility.

The official DDR train, validation, and test splits are preserved. The
exploration and preprocessing notebooks inspect data and transforms without
changing the source images. No patient identifier is available in the grading
metadata.

## Outputs

- Aggregated CSVs, figures, and JSON summaries: `results/`
- Model checkpoints: `checkpoints/`
- Final project text: `report/`

Checkpoints and large generated results are not intended for version control.
