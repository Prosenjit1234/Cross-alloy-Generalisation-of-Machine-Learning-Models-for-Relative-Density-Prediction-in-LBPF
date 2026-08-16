# Claim sheet

Every claim below is generated from the CSVs in this folder. If a number
changes on a rerun, the sentence must change with it.

## C1  The benchmark protocol overstates performance

- random 5-fold R2 = 0.735; leave-one-material-out = -0.014; leave-one-source-out = -0.147
- holds across model families: see e1_featurization.csv (models: GradientBoosting, RandomForest, Ridge)
- LOCO-CV is Meredig et al.'s protocol; cite it as theirs.

## C2  Physics featurization: better benchmark, worse transfer

- raw: random 0.734, new-material -0.015
- dimensionless: random 0.750, new-material -0.785
- CLAIM PRECISELY: *replacing* raw parameters with dimensionless groups
  keeps benchmark score and destroys transfer. *Adding* them is harmless
  (raw+therm+dim: random 0.787, new-material -0.033). Do not write the
  blanket claim "physics features hurt transfer" - the combined row disproves it.

## C3  Mechanism: the descriptors carry alloy identity

- material-ID accuracy from dimensionless groups = 0.716 vs chance 0.227
- shuffled-label control = 0.164 (sanity: must sit at or below chance)
- NOTE: raw+thermal gives 1.000 by construction (one value per alloy) and
  still transfers fine. So identifiability is not intrinsically harmful -
  what matters is whether the identifying information is *available* for an
  unseen alloy. Thermal properties are; process-space regions are not.

## C4  Removing identity is cheap on the benchmark, large on transfer

- lambda 0 -> 1: material-ID 0.716 -> 0.519
- random R2 0.652 -> 0.638 (cost 0.014)
- new-material R2 -0.584 -> -0.003 (gain 0.582)
- but MAE only reaches 3.38 vs a mean baseline of 3.45: residualization removes the HARM, it does not
  create transferable physics. Say this explicitly - it is the honest core.

## C5  There is a sweet spot, not a monotone "less identity is better"

- best new-material transfer: material residual (mean) (ID 0.519, R2 -0.003)
- lowest identity: material then source (ID 0.235) but transfer -0.043 and random collapses to 0.422
- over-removal strips process signal along with the fingerprint.

## C6  Material shift and source shift are not the same failure

- same_mat_same_src: dimensionless 0.660 -> residualized 0.773
- same_mat_new_src: dimensionless -1.470 -> residualized -1.470
- new_mat_new_src: dimensionless -0.763 -> residualized -0.022
- residualization is bit-identical for same-material/new-source (a constant
  per-material shift cancels when train and test share the material).
- matched-size control: see e5_regimes.csv rows with train_cap 150/250/350.
- CLAIM THE NARROW VERSION only. Under leave-one-source-out (folds spanning
  materials) residualization does help, because part of that shift is
  composition. Do not write "it does nothing for source shift".

## C7  About 20 in-domain samples beat a local mean, for both shifts

- material: k=0 R2=-0.628 (MAE 4.57 vs local-mean 3.40), k=5 R2=-0.417 (MAE 4.13 vs local-mean 3.50), k=10 R2=-0.264 (MAE 3.81 vs local-mean 3.59), k=20 R2=-0.109 (MAE 3.47 vs local-mean 3.43), k=50 R2=0.296 (MAE 2.64 vs local-mean 3.32), k=100 R2=0.475 (MAE 2.15 vs local-mean 3.25)
- source: k=0 R2=-0.458 (MAE 4.72 vs local-mean 3.98), k=5 R2=0.127 (MAE 3.23 vs local-mean 2.47), k=10 R2=0.384 (MAE 2.63 vs local-mean 2.51), k=20 R2=0.613 (MAE 2.01 vs local-mean 2.46), k=50 R2=0.553 (MAE 0.39 vs local-mean 0.45)
- test set is FIXED per group across k; groups under 40 rows are dropped,
  never merged. Both choices matter - see the E6 docstring.
- source curve stops at k=50 because the
  adaptation pools run dry; state this in the caption, do not hide it.

## C8  Robust to the thermal properties we assumed

- literature values: random 0.754, new-material -0.835
- +/-25% perturbations: new-material R2 stays at or below -0.515 in every trial
- properties are literature values, NOT from the dataset; absorptivity is a
  fixed per-material constant. Both belong in Limitations.

## Limitations to write, unprompted

- six alloys; 86 source papers; one corpus. Scope the claim to it.
- residualization removes first moments only, which is why material-ID
  stops around 0.5 rather than reaching chance.
- source and material are nested (each paper studies one alloy), so the two
  groupings are not independent knobs.
- this is a diagnostic contribution, not a new predictor. Position it as
  complementary to the 2026 physics-informed few-shot work: they show few-shot
  transfer succeeds; this explains why the few shots are necessary.
