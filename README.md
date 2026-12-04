# ToxiGraph AI

Explainable molecular activity prediction under scaffold shift using traditional machine learning and RDKit descriptors. Built on the original Tox21 SR-MMP research notebooks.

## Run locally

```bash
uv sync
uv run python -m src.train  # only needed to regenerate model/results
uv run streamlit run app.py
```

The model is a trusted local joblib artifact; never load arbitrary uploaded model files. On macOS, XGBoost may require `brew install libomp`. Python 3.11 or 3.12 is recommended.

## Research design

5,694 eligible molecules (897 active, 4,797 inactive), 217 descriptors before filtering. The original split manifest is retained. Each protocol has 4,555 training, 569 validation and 570 test molecules. The scaffold split keeps Bemis–Murcko groups disjoint. Variance and correlation filtering are fit only on training data; logistic regression is standardized. A compact 14-configuration search per split compares LR, RF and XGBoost, with and without class weighting. Average precision selects each model configuration and the deployed scaffold model; validation MCC selects the threshold. Test data are used only after selection within each protocol. No Morgan fingerprints, Docker or deep learning.

## Repository

- `notebook/`: original exploratory and baseline notebooks (historical outputs).
- `data/`: original Tox21 archive, cleaned descriptors and split assignments.
- `src/features.py`: shared RDKit extraction.
- `src/train.py`: reproducible training, selection and evaluation.
- `src/predict.py`: inference, scaffold and range checks, model explanations.
- `app.py`: Streamlit interface.
- `figures/`: original research plots (notebook reruns may recreate plots in notebook/).
- `results/`: original validation and new tuning/test tables when training completes.
- `models/`: deployment bundle and runtime versions when training completes.

## Limitations

The original data cleaning excluded descriptor failures; excluded molecules were not reconsidered. The saved split assigns acyclic molecules together, and scaffold novelty is not equivalent to all forms of chemical novelty. The random and scaffold protocols have different class prevalence and may overlap across protocols. A single split per protocol is not a robustness or significance analysis. Validation is reused for tuning and threshold selection. The score is not calibrated; the application predicts an in-vitro assay label, not human toxicity. Applicability checks are descriptor ranges and scaffold membership only. XGBoost uses native TreeSHAP log-odds contributions; LR uses linear contributions; RF displays global importance rather than local SHAP. No claim of publication novelty is made.

Original notebooks used a different RDKit release. The new pipeline recomputes descriptors using the pinned deployment release, so results can differ. Original figures are retained as historical evidence. The original dependency lock was replaced with pinned core dependencies; `uv sync` generates a new lock.

## Dataset
[Tox21 via DeepChem](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz). Cite Tox21 and MoleculeNet in research use; verify dataset redistribution terms before public publication.

## Held-out results (executed)

| Split | Model | AP | ROC-AUC | MCC | Recall |
|---|---|---:|---:|---:|---:|
| Random | LR | .6262 | .8837 | .5607 | .6222 |
| Random | RF | .7625 | .9374 | .6511 | .6444 |
| Random | XGBoost | .7449 | .9257 | .5927 | .5444 |
| Scaffold | LR | .4832 | .7875 | .3974 | .7168 |
| Scaffold | RF | .5563 | .8187 | .3939 | .6195 |
| Scaffold | XGBoost | .5158 | .8145 | .4473 | .7434 |

XGBoost was selected on validation AP (.7450 for scaffold), not test performance. RF achieved higher test AP; this does not justify changing the deployed model after seeing test results. The deployed threshold is .13. The model detects 84 of 113 active test molecules, with 100 false positives. Training and inference smoke tests passed. Streamlit could not be installed in the offline build environment; the UI was syntax-checked but not browser-tested.

## Resume example

**ToxiGraph AI — Explainable Molecular Activity Prediction** | Python, RDKit, XGBoost, scikit-learn, Streamlit
- Developed a scaffold-aware ML pipeline using 5,694 Tox21 compounds and 217 molecular descriptors, comparing three classifiers across random and scaffold-disjoint splits.
- Optimized class weighting, hyperparameters and decision thresholds using validation data; achieved 0.814 ROC-AUC and 74.3% recall on the scaffold-held-out test set with the validation-selected XGBoost model.
- Built a Streamlit inference interface with molecular visualization, TreeSHAP explanations and training-domain checks.
