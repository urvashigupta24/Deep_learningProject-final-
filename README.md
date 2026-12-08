# Linear Probe vs. Fine-Tuning with Limited Labels (Oxford-IIIT Pet, ResNet-18)

CS 4715 final project. Question: with 10%, 25%, or 100% of the labeled training images, when does full
fine-tuning of an ImageNet-pretrained ResNet-18 beat a linear probe on its frozen features, with equal tuning budgets?

## Design (matches the proposal)
- **Data:** `torchvision.datasets.OxfordIIITPet` (`trainval` = 3,680, `test` = 3,669). `trainval` is split 80/20 by breed
  into a training pool (about 2,944) and a validation set (about 736), fixed by `SPLIT_SEED=0`. Subsets (10%, 25%, 100%)
  are stratified by breed and drawn per seed; both methods share the same subsets.
- **Methods:** `src/probe.py` (frozen features, logistic regression, AdamW) and `src/finetune.py` (all layers,
  random crop + flip, AdamW, cosine schedule, 15 epochs, fp16 on GPU). Both evaluate the final-step model (no checkpoint picking).
- **Budget:** 12 random-search configs (lr, weight decay) x 3 seeds per method per fraction. Ranges are in `src/config.py`.
- **Selection:** best mean *validation* accuracy over seeds (`src/analyze.py`). Test accuracy never influences selection.
- **Uncertainty:** mean +/- std (ddof=1) over 3 seeds; paired per-seed difference with a 95% t-interval (df=2).
- **Note:** test predictions are saved for every run so that Colab disconnects do not force re-runs. They are used only after
  selection. Say this in the report if you describe "test evaluated once per selected configuration".
- **Preprocessing:** images are resized once (short side 256, center crop 256) and cached as uint8; training uses random 224
  crops + horizontal flip on the GPU; evaluation uses the center 224 crop.

## Reproduce
```bash
git clone <your-repo-url> && cd <repo>
pip install -r requirements.txt          # on Colab you may skip pinned torch/torchvision if already installed
python -m pytest -q tests                # split/leakage unit tests, no data needed
python -m src.run_experiments --smoke    # tiny end-to-end check (2 configs, 1 seed, 2 epochs)
python -m src.run_experiments            # full grid: 2 methods x 3 fractions x 12 configs x 3 seeds
python -m src.analyze                    # tables, figures, error analysis -> results/analysis/
```
The dataset is downloaded automatically by torchvision into `data/` (no data is committed). The image cache and features go
in `cache/` (git-ignored). All seeds are fixed (`SEEDS=[0,1,2]`, `CONFIG_SEED=1234`, `SPLIT_SEED=0`); cuDNN is set to
deterministic mode, but GPU kernels can still cause tiny run-to-run differences.

### Google Colab (resume after disconnects)
```python
from google.colab import drive; drive.mount('/content/drive')
!python -m src.run_experiments --results_dir /content/drive/MyDrive/pets/results
!python -m src.analyze --results_dir /content/drive/MyDrive/pets/results
```
Finished runs are skipped on restart, so just re-run the same command.

## Layout
| File | Purpose |
|---|---|
| `src/splits.py` | Stratified hold-out and per-seed subsets (numpy only, unit-tested) |
| `src/data.py` | Dataset download and uint8 image cache |
| `src/common.py` | Seeding, GPU augmentation, ResNet-18 builder, prediction |
| `src/probe.py` | Linear probe |
| `src/finetune.py` | Full fine-tuning |
| `src/run_experiments.py` | Resumable experiment grid |
| `src/analyze.py` | Selection, tables, paired CIs, figures, error analysis |
| `tests/test_splits.py` | No-leakage and stratification tests |

## Outputs (`results/analysis/`)
`summary.md` / `summary.csv` (headline table, compute), `paired_differences.csv`, `fig1_accuracy_vs_fraction.png`
(grayscale-safe markers and line styles), `fig2_tuning_sensitivity.png`, `error_analysis.md`, `per_breed_accuracy.csv`.
