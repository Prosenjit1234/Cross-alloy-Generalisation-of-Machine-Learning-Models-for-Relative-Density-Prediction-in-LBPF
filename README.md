# Material identity leakage in cross-material LPBF density prediction

Code and results for the ICNC 2027 submission on how randomly shuffled cross
validation overstates cross-alloy transfer for laser powder bed fusion (LPBF)
relative density models, and why physics-derived descriptors make the gap wider.

Every number in the paper traces to a CSV in `results/`. The paper names the
source file beside each figure and table.

## Quick start

```bash
pip install -r requirements.txt
# place dataset.xlsx in data/  (see data/README.md)
python src/run_main.py --quick      # ~5 min sanity check
python src/run_main.py              # full run, writes results/
python src/run_extensions.py        # MLP, importance shift, CORAL
python src/make_fig2.py             # regenerate individual figures
```

Stages skip if their output CSV already exists, so an interrupted run resumes.
Pass `--force` to recompute, `--only E4` to rerun one stage.

## Layout

```
data/       dataset.xlsx goes here (not redistributed; see data/README.md)
src/        analysis and figure scripts
results/    CSVs and figures produced by the scripts
paper/      LaTeX source and the figures it includes
```

## Experiments

| Stage | Question | Output |
|---|---|---|
| E0 | dataset composition | `e0_materials.csv`, `e0_descriptor_medians.csv` |
| E1 | featurization x split protocol x model family | `e1_featurization.csv` |
| E2 | can a classifier recover the alloy from the features? | `e2_fingerprint.csv` |
| E3 | residualisation strength sweep | `e3_residual_sweep.csv` |
| E4 | residualisation variants | `e4_residual_variants.csv` |
| E5 | four regimes, with matched training-set size | `e5_regimes.csv` |
| E6 | adaptation curves | `e6_recovery.csv` |
| E7 | sensitivity to assumed thermal properties | `e7_sensitivity.csv` |
| E8 | MLP added to the model comparison | `e8_mlp.csv` |
| E9 | does feature importance shift with protocol? | `e9_importance_shift.csv` |
| E10 | CORAL vs mean residualisation | `e10_coral.csv` |
| E11 | why Table I and Section V-D differ | `e11_featureset_difference.csv` |
| E12 | per-alloy fold breakdown | `e12_per_alloy_folds.csv` |

## Method notes

Leave-one-cluster-out cross validation is Meredig et al.'s protocol; we apply
it, we do not propose it.

Residualisation subtracts each feature's alloy-conditional mean. It uses inputs
only and never the target, but the conditional mean for a held-out alloy is
estimated from that alloy's unlabelled features in the evaluation fold. This is
unsupervised transductive adaptation, not strict zero-shot prediction. The same
applies to CORAL.

Thermal properties are literature values listed in `PROP` at the top of
`src/run_main.py`. They are not part of the dataset. E7 perturbs them by up to
+/-25% to test whether the conclusions depend on them.

Source-held-out evaluation uses grouped ten-fold CV over the 86 source studies,
so each fold holds out roughly nine studies. The four-regime analysis (E5)
instead holds out one study at a time, restricted to the 33 studies with at
least 20 samples. These are different estimands and should not be compared
directly.

## Reproducibility

Seeds are fixed. Random forest and gradient boosting are deterministic at a
fixed seed and run once. Adaptation curves average ten seeds; the MLP averages
three. Exact package versions are recorded in `results/run_config.json` after a
run. All experiments are CPU-bound; no GPU is required.

## Citing the dataset

Barrionuevo, La Fe-Perdomo and Ramos-Grez, "Laser powder bed fusion dataset for
relative density prediction of commercial metallic alloys," Scientific Data 12,
375 (2025). doi:10.1038/s41597-025-04576-x

## License

Code released under the MIT License (`LICENSE`). The dataset is distributed by
its own authors under their terms and is not redistributed here.
