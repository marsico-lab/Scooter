# Scooter

**Scooter** is a deep learning framework for predicting **translation efficiency (TE)** from mRNA sequence, RNA secondary structure, and RNA methylation profiles.

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Scooter
```

Create the Conda environment:

```bash
conda create --name scooter --file requirements.txt
conda activate scooter
```

If you only intend to train the models (without preprocessing or figure generation), a lightweight environment is available:

```bash
conda create --name scooter --file min_env.txt
conda activate scooter
```

---

## Data preprocessing

The raw datasets are not included in this repository.

1. Download the **BigFiles** directory from the Zenodo archive [https://doi.org/10.5281/zenodo.21515426](https://doi.org/10.5281/zenodo.24939978).
3. Place the directory in the project root.
4. Run the preprocessing notebooks in the `Data/` directory (m6A processing needs to be run after HEK processing).

---

## Training models

### Human model

Train the full Scooter model on the human dataset:

```bash
python train.py \
    --model_type utr5+cds+utr5+cds+utr55hot+utr35hot \
    --model_name Scooter \
    --linear_features [] \
    --test_fold 1
```

### Mouse model

Train the full model on the mouse dataset:

```bash
python train.py \
    --model_type utr5+cds+utr5+cds+utr55hot+utr35hot+mouse \
    --model_name Scooter \
    --linear_features [] \
    --test_fold 1
```

### Mouse model (sequence + structure only)

```bash
python train.py \
    --model_type utr5+cds+utr5+cds+mouse \
    --model_name Scooter \
    --linear_features [] \
    --test_fold 1
```

### Human model with m6A features

m6A features are currently available only for the human dataset.

```bash
python train.py \
    --model_type utr5+cds+utr5+cds+utr55hot+utr35hot \
    --model_name Scooter \
    --linear_features m6A_bins \
    --test_fold 1
```

---

## Reproducing figures

All analyses used in the manuscript can be reproduced by running the notebooks in the `Results/` directory.

---

## Repository structure

```
Data/          Data preprocessing notebooks
Results/       Analysis and figure generation
Modeling/         Model training functions
```

---

## Citation

If you use Scooter in your research, please cite:

```
[Paper citation will be added upon publication]
```

---

## License

MIT
