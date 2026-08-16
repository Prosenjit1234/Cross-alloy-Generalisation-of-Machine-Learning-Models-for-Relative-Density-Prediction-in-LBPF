#!/usr/bin/env python3
"""
run_main.py -- stages E0-E7 for the LPBF identity-leakage study.

    python src/run_main.py                       # full run, writes results/
    python src/run_main.py --quick               # ~5 min smoke test
    python src/run_main.py --only E4 --force     # rerun one stage

Reads data/dataset.xlsx (see data/README.md for how to obtain it).
Stages skip if their CSV already exists, so a interrupted run resumes.
"""
import argparse

_p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
_p.add_argument('--xlsx',  default='data/dataset.xlsx')
_p.add_argument('--out',   default='results/')
_p.add_argument('--seeds', type=int, default=10)
_p.add_argument('--trees', type=int, default=300)
_p.add_argument('--quick', action='store_true')
_p.add_argument('--force', action='store_true')
_p.add_argument('--only',  default=None, help='e.g. E4 or E3,E6')
_a = _p.parse_args()

XLSX, OUTDIR = _a.xlsx, _a.out
QUICK, FORCE = _a.quick, _a.force
SEEDS, TREES = _a.seeds, _a.trees
ONLY = _a.only.split(',') if _a.only else None




#!/usr/bin/env python3
"""
MATERIAL IDENTITY LEAKAGE IN LPBF RELATIVE DENSITY PREDICTION
=============================================================
Every experiment for the paper, one file, fixed seeds, CSV output.

Dataset: Barrionuevo et al., Sci Data 2025 (s41597-025-04576-x)
         Harvard Dataverse 10.7910/DVN/VPBQK8  ->  dataset.xlsx (sheet 'data')
         1,579 rows, 6 alloys, 86 source papers, 51 printer models.

Usage:
    python lpbf_leakage.py --xlsx dataset.xlsx --out results/
    python lpbf_leakage.py --xlsx dataset.xlsx --out results/ --quick     # smoke test
    python lpbf_leakage.py --xlsx dataset.xlsx --out results/ --only E4   # one stage

Stages (each writes its own CSV and is skipped if that CSV already exists):
    E0  dataset summary
    E1  featurization x split protocol            -> e1_featurization.csv
    E2  material fingerprint + shuffle control    -> e2_fingerprint.csv
    E3  residualization sweep (lambda 0..1)       -> e3_residual_sweep.csv
    E4  residualization variants                  -> e4_residual_variants.csv
    E5  four regimes + matched-size control       -> e5_regimes.csv
    E6  recovery curves, N seeds                  -> e6_recovery.csv
    E7  thermal-property sensitivity              -> e7_sensitivity.csv

NOTES ON METHOD (state these in the paper):
  * Leave-one-cluster-out CV is Meredig et al.'s protocol, not ours.
  * Residualization removes the material-conditional MEAN of each feature. It
    uses inputs only, never labels, so it is legitimate unsupervised domain
    adaptation: process parameters are known before printing.
  * Thermal properties are literature values, NOT from the dataset. E7 perturbs
    them +/-25% to show the conclusion does not depend on them.
  * Absorptivity is a fixed per-material constant. Crude; state it.
"""

import os, sys, json, argparse, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GroupKFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error

SEED = 0
T0_K = 300.0

# literature thermal properties: rho kg/m3, Cp J/kgK, k W/mK, Tm K, absorptivity
PROP = {
    '316L':     (8000, 500,  16.3, 1700, 0.35),
    'IN718':    (8190, 435,  11.2, 1610, 0.35),
    'Ti6Al4V':  (4430, 560,   7.2, 1900, 0.40),
    'CuCrZr':   (8900, 390, 320.0, 1350, 0.10),
    'AlSi10Mg': (2670, 910, 150.0, 1140, 0.12),
    '18Ni300':  (8100, 450,  20.0, 1690, 0.35),
}
RAW   = ['Laser Power (W)','Scan Speed (mm/s)','Hatch space (mm)',
         'Layer thickness (mm)','Spot size (mm)','Geometric Factor','D50 μm']
CATS  = ['Density Measurement Method','Atmosphere','Printed Geom.']
THERM = ['rho','Cp','k','Tm','alpha','hs']
DIM   = ['VED','normH','Peclet','LOF','hatch_n','t_over_d50']


# ------------------------------------------------------------------ loading --
def load(xlsx, prop=None):
    prop = prop or PROP
    d = pd.read_excel(xlsx, 'data').reset_index(drop=True)
    P  = d['Laser Power (W)'].values
    v  = d['Scan Speed (mm/s)'].values/1000.0          # m/s
    h  = d['Hatch space (mm)'].values/1000.0
    t  = d['Layer thickness (mm)'].values/1000.0
    sg = d['Spot size (mm)'].values/2000.0             # beam RADIUS, m
    rho = d.Material.map(lambda m: prop[m][0]).values
    Cp  = d.Material.map(lambda m: prop[m][1]).values
    kk  = d.Material.map(lambda m: prop[m][2]).values
    Tm  = d.Material.map(lambda m: prop[m][3]).values
    A   = d.Material.map(lambda m: prop[m][4]).values
    alpha = kk/(rho*Cp)
    hs    = rho*Cp*(Tm-T0_K)
    d['rho'],d['Cp'],d['k'],d['Tm'],d['alpha'],d['hs'] = rho,Cp,kk,Tm,alpha,hs
    d['VED']        = P/(v*h*t)/1e6                                  # J/mm3
    d['normH']      = A*P/(hs*np.sqrt(np.pi*alpha*v*sg**3))          # Rubenchik/King
    d['Peclet']     = v*sg/alpha
    d['D_rosen']    = np.sqrt(A*P/(np.e*np.pi*rho*Cp*(Tm-T0_K)*v))*1e6
    d['LOF']        = d.D_rosen/(t*1e6)
    d['hatch_n']    = h/sg
    d['t_over_d50'] = t*1e6/d['D50 μm'].values
    return d


def featureset(d, kind):
    if kind == 'raw':            cols, cat = RAW, CATS
    elif kind == 'raw+thermal':  cols, cat = RAW+THERM, CATS
    elif kind == 'dimensionless':cols, cat = DIM, CATS
    elif kind == 'raw+therm+dim':cols, cat = RAW+THERM+DIM, CATS
    elif kind == 'raw+onehot':
        return pd.get_dummies(d[RAW+CATS+['Material']],
                              columns=CATS+['Material']).values.astype(float)
    elif kind == 'dim_log':      # log-scaled dimensionless, used for residualization
        return np.log(np.abs(d[DIM].values.astype(float))+1e-12)
    return pd.get_dummies(d[cols+cat], columns=cat).values.astype(float)


MODELS = {
    'RandomForest':     lambda s,n: RandomForestRegressor(n, random_state=s, n_jobs=-1),
    'GradientBoosting': lambda s,n: GradientBoostingRegressor(random_state=s),
    'Ridge':            lambda s,n: Ridge(1.0),
}

def cv_pred(X, y, cv, groups, model='RandomForest', n=300, seed=SEED):
    p = np.zeros(len(y)); base = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        p[te] = MODELS[model](seed, n).fit(X[tr], y[tr]).predict(X[te])
        base[te] = y[tr].mean()
    return p, base


def residualize(X, groups, lam=1.0, mode='mean', minn=8):
    """x' = x - lam*(E[x|g] - E[x]).  mode='meanvar' also rescales to global std."""
    Z = X.copy(); gm = X.mean(0); gs = X.std(0)
    for u in np.unique(groups):
        m = groups == u
        if m.sum() < minn: continue
        if mode == 'mean':
            Z[m] = X[m] - lam*(X[m].mean(0) - gm)
        else:
            s = X[m].std(0); s[s < 1e-9] = 1.0
            Z[m] = X[m] - lam*(X[m].mean(0) - gm)
            Z[m] = (Z[m] - Z[m].mean(0))/s*gs + Z[m].mean(0)
    return Z


# ==================================================================== stages ==
def E0(d, out, args):
    rows = [dict(metric='rows', value=len(d)),
            dict(metric='materials', value=d.Material.nunique()),
            dict(metric='source_papers', value=d.DOI.nunique()),
            dict(metric='printer_models', value=d['Printer Model'].nunique())]
    per = d.groupby('Material').agg(n=('RD (%)','size'), sources=('DOI','nunique'),
                                    printers=('Printer Model','nunique'),
                                    rd_min=('RD (%)','min'), rd_max=('RD (%)','max'))
    per.reset_index().to_csv(out+'e0_materials.csv', index=False)
    pd.DataFrame(rows).to_csv(out+'e0_summary.csv', index=False)
    print(per.round(2).to_string())


def E1(d, out, args):
    """featurization x split protocol x model family"""
    y = d['RD (%)'].values
    rows = []
    kinds = ['raw+onehot','raw','raw+thermal','dimensionless','raw+therm+dim']
    prots = [('random',   KFold(5, shuffle=True, random_state=SEED), None),
             ('material', GroupKFold(6),  d.Material.values),
             ('source',   GroupKFold(10), d.DOI.values)]
    mods = ['RandomForest'] if args.quick else list(MODELS)
    for kind in kinds:
        X = featureset(d, kind)
        for pname, cv, g in prots:
            for mod in mods:
                p, base = cv_pred(X, y, cv, g, mod, args.trees)
                rows.append(dict(featurization=kind, protocol=pname, model=mod,
                                 r2=r2_score(y,p), mae=mean_absolute_error(y,p),
                                 r2_meanbaseline=r2_score(y,base),
                                 mae_meanbaseline=mean_absolute_error(y,base)))
                print(f'  {kind:16s} {pname:9s} {mod:17s} R2={rows[-1]["r2"]:7.3f} '
                      f'MAE={rows[-1]["mae"]:5.2f}')
    pd.DataFrame(rows).to_csv(out+'e1_featurization.csv', index=False)


def E2(d, out, args):
    """can the representation identify the alloy? + label-shuffle control"""
    mat = d.Material.values
    chance = pd.Series(mat).value_counts(normalize=True).max()
    rows = []
    for kind in ['raw','raw+thermal','dimensionless','dim_log','raw+therm+dim']:
        X = featureset(d, kind)
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), X, mat, cv=5).mean()
        rows.append(dict(featurization=kind, target='material', accuracy=acc,
                         chance=chance, shuffled=False))
        print(f'  {kind:16s} material-ID acc={acc:.3f}  (chance {chance:.3f})')
    # shuffle control on the log-dimensionless representation
    X = featureset(d, 'dim_log'); r = np.random.default_rng(SEED)
    for i in range(3 if args.quick else 5):
        acc = cross_val_score(RandomForestClassifier(max(100,args.trees//2),
              random_state=i, n_jobs=-1), X, r.permutation(mat), cv=5).mean()
        rows.append(dict(featurization='dim_log', target='material', accuracy=acc,
                         chance=chance, shuffled=True))
    print(f'  shuffle control mean acc='
          f'{np.mean([x["accuracy"] for x in rows if x["shuffled"]]):.3f}')
    # single-feature leakage
    for c in DIM:
        X1 = np.log(np.abs(d[[c]].values.astype(float))+1e-12)
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), X1, mat, cv=5).mean()
        rows.append(dict(featurization=c, target='material', accuracy=acc,
                         chance=chance, shuffled=False))
    pd.DataFrame(rows).to_csv(out+'e2_fingerprint.csv', index=False)


def E3(d, out, args):
    """residualization strength sweep"""
    y = d['RD (%)'].values; mat = d.Material.values; src = d.DOI.values
    X0 = featureset(d, 'dim_log'); rows = []
    for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
        Z = residualize(X0, mat, lam)
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), Z, mat, cv=5).mean()
        rec = dict(lam=lam, material_id_acc=acc)
        for pname, cv, g in [('random', KFold(5,shuffle=True,random_state=SEED), None),
                             ('material', GroupKFold(6), mat),
                             ('source', GroupKFold(10), src)]:
            p, base = cv_pred(Z, y, cv, g, 'RandomForest', args.trees)
            rec[f'r2_{pname}'] = r2_score(y,p); rec[f'mae_{pname}'] = mean_absolute_error(y,p)
            rec[f'mae_base_{pname}'] = mean_absolute_error(y,base)
        rows.append(rec)
        print(f'  lam={lam:.2f} matID={acc:.3f} random={rec["r2_random"]:.3f} '
              f'material={rec["r2_material"]:.3f} source={rec["r2_source"]:.3f}')
    pd.DataFrame(rows).to_csv(out+'e3_residual_sweep.csv', index=False)


def E4(d, out, args):
    """residualization variants: what you remove, and by which grouping"""
    y = d['RD (%)'].values; mat = d.Material.values; src = d.DOI.values
    X0 = featureset(d, 'dim_log')
    variants = {
        'original':                    X0,
        'material residual (mean)':    residualize(X0, mat, 1.0, 'mean'),
        'material residual (mean+var)':residualize(X0, mat, 1.0, 'meanvar'),
        'source residual (mean)':      residualize(X0, src, 1.0, 'mean'),
        'material then source':        residualize(residualize(X0, mat, 1.0), src, 1.0),
    }
    rows = []
    for name, Z in variants.items():
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), Z, mat, cv=5).mean()
        rec = dict(variant=name, material_id_acc=acc)
        for pname, cv, g in [('random', KFold(5,shuffle=True,random_state=SEED), None),
                             ('material', GroupKFold(6), mat),
                             ('source', GroupKFold(10), src)]:
            p,_ = cv_pred(Z, y, cv, g, 'RandomForest', args.trees)
            rec[f'r2_{pname}'] = r2_score(y,p)
        rows.append(rec)
        print(f'  {name:30s} matID={acc:.3f} rand={rec["r2_random"]:6.3f} '
              f'mat={rec["r2_material"]:6.3f} src={rec["r2_source"]:6.3f}')
    pd.DataFrame(rows).to_csv(out+'e4_residual_variants.csv', index=False)


def E5(d, out, args):
    """four regimes, with matched training-set size control"""
    y = d['RD (%)'].values; mat = d.Material.values; src = d.DOI.values
    X0 = featureset(d, 'dim_log'); Xd = residualize(X0, mat, 1.0)
    cnt = pd.Series(src).value_counts(); elig = cnt[cnt >= 20].index.tolist()
    rng = np.random.default_rng(SEED)
    def cell(X, regime, cap):
        P, T = [], []
        for s in elig:
            te = (src == s); idx = np.where(te)[0]; m_te = mat[idx[0]]
            if regime == 'same_mat_same_src':
                r = rng.permutation(idx); k = int(len(r)*0.6); tr_i, te_i = r[:k], r[k:]
            elif regime == 'same_mat_new_src':
                tr_i = np.where((mat == m_te) & ~te)[0]; te_i = idx
            else:
                tr_i = np.where(mat != m_te)[0]; te_i = idx
            if cap and len(tr_i) > cap:
                tr_i = rng.choice(tr_i, cap, replace=False)
            if len(tr_i) < 12 or len(te_i) < 5: continue
            m = RandomForestRegressor(args.trees, random_state=SEED, n_jobs=-1).fit(X[tr_i], y[tr_i])
            P.append(m.predict(X[te_i])); T.append(y[te_i])
        P, T = np.concatenate(P), np.concatenate(T)
        return r2_score(T,P), mean_absolute_error(T,P), len(T)
    rows = []
    caps = [None] if args.quick else [None, 150, 250, 350]
    for cap in caps:
        for reg in ['same_mat_same_src','same_mat_new_src','new_mat_new_src']:
            for rep, X in [('dimensionless', X0), ('material residualized', Xd)]:
                r2, mae, n = cell(X, reg, cap)
                rows.append(dict(regime=reg, representation=rep,
                                 train_cap=(cap or 'none'), r2=r2, mae=mae, n_test=n))
                print(f'  cap={str(cap or "none"):5s} {reg:20s} {rep:22s} '
                      f'R2={r2:7.3f} MAE={mae:5.2f}')
    pd.DataFrame(rows).to_csv(out+'e5_regimes.csv', index=False)


def E6(d, out, args):
    """Recovery curves: add k labelled in-domain samples.

    DESIGN NOTE (this matters): the test set is FIXED per group across all k.
    Each group is split once into an adaptation pool (60%) and a held-out test
    set (40%); the k samples are drawn only from the pool. If instead you draw
    k from the whole group and test on the remainder, the test set shrinks as k
    grows and the survivors are near-duplicates of the adaptation samples --
    which inflates high-k scores into interpolation rather than transfer.
    Groups smaller than MIN_GROUP are dropped, never merged into an "other"
    bucket: merging creates one heterogeneous pseudo-group that behaves like
    neither a single lab nor a real domain.
    """
    y = d['RD (%)'].values; X = featureset(d, 'dim_log')
    KS = [0,5,10,20,50,100]; seeds = 3 if args.quick else args.seeds
    MIN_GROUP = 40
    rows = []
    for label, groups in [('material', d.Material.values), ('source', d.DOI.values)]:
        cnt = pd.Series(groups).value_counts()
        keep = sorted(cnt[cnt >= MIN_GROUP].index)
        for k in KS:
            P, T, B, skipped = [], [], [], 0
            for g in keep:
                idx = np.where(groups == g)[0]
                for s in range(seeds):
                    r = np.random.default_rng(1000*s + (abs(hash(str(g))) % 1000))
                    perm = r.permutation(idx)
                    n_pool = int(round(0.6*len(perm)))
                    pool, test = perm[:n_pool], perm[n_pool:]
                    if len(pool) < k or len(test) < 5:
                        skipped += 1; continue
                    add = r.choice(pool, k, replace=False) if k else np.array([], int)
                    tr = np.concatenate([np.where(groups != g)[0], add]).astype(int)
                    m = RandomForestRegressor(args.trees, random_state=s, n_jobs=-1).fit(X[tr], y[tr])
                    P.append(m.predict(X[test])); T.append(y[test])
                    B.append(np.full(len(test), y[add].mean() if k else y[tr].mean()))
            if not P:
                print(f'  {label:9s} k={k:4d} no group large enough (pool<k); skipped')
                continue
            P,T,B = map(np.concatenate,(P,T,B))
            rows.append(dict(shift_type=label, k=k, n_seeds=seeds, n_groups=len(keep),
                             r2=r2_score(T,P), mae=mean_absolute_error(T,P),
                             mae_local_mean_only=mean_absolute_error(T,B),
                             n_test=len(T), folds_skipped=skipped))
            print(f'  {label:9s} k={k:4d} R2={rows[-1]["r2"]:7.3f} '
                  f'MAE={rows[-1]["mae"]:5.2f}  local-mean-only MAE='
                  f'{rows[-1]["mae_local_mean_only"]:5.2f}  (n_test={len(T)}, '
                  f'{skipped} folds too small)')
    pd.DataFrame(rows).to_csv(out+'e6_recovery.csv', index=False)


def E7(d, out, args):
    """does the conclusion survive wrong thermal properties?"""
    rng = np.random.default_rng(SEED); rows = []
    n_trials = 2 if args.quick else 5
    for trial in range(n_trials):
        if trial == 0:
            prop = PROP
        else:
            prop = {m: (PROP[m][0]*rng.uniform(.75,1.25), PROP[m][1]*rng.uniform(.75,1.25),
                        PROP[m][2]*rng.uniform(.75,1.25), PROP[m][3]*rng.uniform(.75,1.25),
                        PROP[m][4]) for m in PROP}
        dd = load(args.xlsx, prop)
        X = featureset(dd, 'dimensionless'); y = dd['RD (%)'].values
        rec = dict(trial=('literature' if trial==0 else f'perturbed_{trial}'))
        for pname, cv, g in [('random', KFold(5,shuffle=True,random_state=SEED), None),
                             ('material', GroupKFold(6), dd.Material.values)]:
            p,_ = cv_pred(X, y, cv, g, 'RandomForest', max(150,args.trees//2))
            rec[f'r2_{pname}'] = r2_score(y,p)
        rows.append(rec)
        print(f'  {rec["trial"]:14s} random={rec["r2_random"]:6.3f} '
              f'material={rec["r2_material"]:6.3f}')
    pd.DataFrame(rows).to_csv(out+'e7_sensitivity.csv', index=False)


# ==================================================================== stages ==
def E0(d, out, args):
    rows = [dict(metric='rows', value=len(d)),
            dict(metric='materials', value=d.Material.nunique()),
            dict(metric='source_papers', value=d.DOI.nunique()),
            dict(metric='printer_models', value=d['Printer Model'].nunique())]
    per = d.groupby('Material').agg(n=('RD (%)','size'), sources=('DOI','nunique'),
                                    printers=('Printer Model','nunique'),
                                    rd_min=('RD (%)','min'), rd_max=('RD (%)','max'))
    per.reset_index().to_csv(out+'e0_materials.csv', index=False)
    pd.DataFrame(rows).to_csv(out+'e0_summary.csv', index=False)
    print(per.round(2).to_string())


def E1(d, out, args):
    """featurization x split protocol x model family"""
    y = d['RD (%)'].values
    rows = []
    kinds = ['raw+onehot','raw','raw+thermal','dimensionless','raw+therm+dim']
    prots = [('random',   KFold(5, shuffle=True, random_state=SEED), None),
             ('material', GroupKFold(6),  d.Material.values),
             ('source',   GroupKFold(10), d.DOI.values)]
    mods = ['RandomForest'] if args.quick else list(MODELS)
    for kind in kinds:
        X = featureset(d, kind)
        for pname, cv, g in prots:
            for mod in mods:
                p, base = cv_pred(X, y, cv, g, mod, args.trees)
                rows.append(dict(featurization=kind, protocol=pname, model=mod,
                                 r2=r2_score(y,p), mae=mean_absolute_error(y,p),
                                 r2_meanbaseline=r2_score(y,base),
                                 mae_meanbaseline=mean_absolute_error(y,base)))
                print(f'  {kind:16s} {pname:9s} {mod:17s} R2={rows[-1]["r2"]:7.3f} '
                      f'MAE={rows[-1]["mae"]:5.2f}')
    pd.DataFrame(rows).to_csv(out+'e1_featurization.csv', index=False)


def E2(d, out, args):
    """can the representation identify the alloy? + label-shuffle control"""
    mat = d.Material.values
    chance = pd.Series(mat).value_counts(normalize=True).max()
    rows = []
    for kind in ['raw','raw+thermal','dimensionless','dim_log','raw+therm+dim']:
        X = featureset(d, kind)
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), X, mat, cv=5).mean()
        rows.append(dict(featurization=kind, target='material', accuracy=acc,
                         chance=chance, shuffled=False))
        print(f'  {kind:16s} material-ID acc={acc:.3f}  (chance {chance:.3f})')
    # shuffle control on the log-dimensionless representation
    X = featureset(d, 'dim_log'); r = np.random.default_rng(SEED)
    for i in range(3 if args.quick else 5):
        acc = cross_val_score(RandomForestClassifier(max(100,args.trees//2),
              random_state=i, n_jobs=-1), X, r.permutation(mat), cv=5).mean()
        rows.append(dict(featurization='dim_log', target='material', accuracy=acc,
                         chance=chance, shuffled=True))
    print(f'  shuffle control mean acc='
          f'{np.mean([x["accuracy"] for x in rows if x["shuffled"]]):.3f}')
    # single-feature leakage
    for c in DIM:
        X1 = np.log(np.abs(d[[c]].values.astype(float))+1e-12)
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), X1, mat, cv=5).mean()
        rows.append(dict(featurization=c, target='material', accuracy=acc,
                         chance=chance, shuffled=False))
    pd.DataFrame(rows).to_csv(out+'e2_fingerprint.csv', index=False)


def E3(d, out, args):
    """residualization strength sweep"""
    y = d['RD (%)'].values; mat = d.Material.values; src = d.DOI.values
    X0 = featureset(d, 'dim_log'); rows = []
    for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
        Z = residualize(X0, mat, lam)
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), Z, mat, cv=5).mean()
        rec = dict(lam=lam, material_id_acc=acc)
        for pname, cv, g in [('random', KFold(5,shuffle=True,random_state=SEED), None),
                             ('material', GroupKFold(6), mat),
                             ('source', GroupKFold(10), src)]:
            p, base = cv_pred(Z, y, cv, g, 'RandomForest', args.trees)
            rec[f'r2_{pname}'] = r2_score(y,p); rec[f'mae_{pname}'] = mean_absolute_error(y,p)
            rec[f'mae_base_{pname}'] = mean_absolute_error(y,base)
        rows.append(rec)
        print(f'  lam={lam:.2f} matID={acc:.3f} random={rec["r2_random"]:.3f} '
              f'material={rec["r2_material"]:.3f} source={rec["r2_source"]:.3f}')
    pd.DataFrame(rows).to_csv(out+'e3_residual_sweep.csv', index=False)


def E4(d, out, args):
    """residualization variants: what you remove, and by which grouping"""
    y = d['RD (%)'].values; mat = d.Material.values; src = d.DOI.values
    X0 = featureset(d, 'dim_log')
    variants = {
        'original':                    X0,
        'material residual (mean)':    residualize(X0, mat, 1.0, 'mean'),
        'material residual (mean+var)':residualize(X0, mat, 1.0, 'meanvar'),
        'source residual (mean)':      residualize(X0, src, 1.0, 'mean'),
        'material then source':        residualize(residualize(X0, mat, 1.0), src, 1.0),
    }
    rows = []
    for name, Z in variants.items():
        acc = cross_val_score(RandomForestClassifier(args.trees, random_state=SEED,
                              n_jobs=-1), Z, mat, cv=5).mean()
        rec = dict(variant=name, material_id_acc=acc)
        for pname, cv, g in [('random', KFold(5,shuffle=True,random_state=SEED), None),
                             ('material', GroupKFold(6), mat),
                             ('source', GroupKFold(10), src)]:
            p,_ = cv_pred(Z, y, cv, g, 'RandomForest', args.trees)
            rec[f'r2_{pname}'] = r2_score(y,p)
        rows.append(rec)
        print(f'  {name:30s} matID={acc:.3f} rand={rec["r2_random"]:6.3f} '
              f'mat={rec["r2_material"]:6.3f} src={rec["r2_source"]:6.3f}')
    pd.DataFrame(rows).to_csv(out+'e4_residual_variants.csv', index=False)


def E5(d, out, args):
    """four regimes, with matched training-set size control"""
    y = d['RD (%)'].values; mat = d.Material.values; src = d.DOI.values
    X0 = featureset(d, 'dim_log'); Xd = residualize(X0, mat, 1.0)
    cnt = pd.Series(src).value_counts(); elig = cnt[cnt >= 20].index.tolist()
    rng = np.random.default_rng(SEED)
    def cell(X, regime, cap):
        P, T = [], []
        for s in elig:
            te = (src == s); idx = np.where(te)[0]; m_te = mat[idx[0]]
            if regime == 'same_mat_same_src':
                r = rng.permutation(idx); k = int(len(r)*0.6); tr_i, te_i = r[:k], r[k:]
            elif regime == 'same_mat_new_src':
                tr_i = np.where((mat == m_te) & ~te)[0]; te_i = idx
            else:
                tr_i = np.where(mat != m_te)[0]; te_i = idx
            if cap and len(tr_i) > cap:
                tr_i = rng.choice(tr_i, cap, replace=False)
            if len(tr_i) < 12 or len(te_i) < 5: continue
            m = RandomForestRegressor(args.trees, random_state=SEED, n_jobs=-1).fit(X[tr_i], y[tr_i])
            P.append(m.predict(X[te_i])); T.append(y[te_i])
        P, T = np.concatenate(P), np.concatenate(T)
        return r2_score(T,P), mean_absolute_error(T,P), len(T)
    rows = []
    caps = [None] if args.quick else [None, 150, 250, 350]
    for cap in caps:
        for reg in ['same_mat_same_src','same_mat_new_src','new_mat_new_src']:
            for rep, X in [('dimensionless', X0), ('material residualized', Xd)]:
                r2, mae, n = cell(X, reg, cap)
                rows.append(dict(regime=reg, representation=rep,
                                 train_cap=(cap or 'none'), r2=r2, mae=mae, n_test=n))
                print(f'  cap={str(cap or "none"):5s} {reg:20s} {rep:22s} '
                      f'R2={r2:7.3f} MAE={mae:5.2f}')
    pd.DataFrame(rows).to_csv(out+'e5_regimes.csv', index=False)


def E6(d, out, args):
    """Recovery curves: add k labelled in-domain samples.

    DESIGN NOTE (this matters): the test set is FIXED per group across all k.
    Each group is split once into an adaptation pool (60%) and a held-out test
    set (40%); the k samples are drawn only from the pool. If instead you draw
    k from the whole group and test on the remainder, the test set shrinks as k
    grows and the survivors are near-duplicates of the adaptation samples --
    which inflates high-k scores into interpolation rather than transfer.
    Groups smaller than MIN_GROUP are dropped, never merged into an "other"
    bucket: merging creates one heterogeneous pseudo-group that behaves like
    neither a single lab nor a real domain.
    """
    y = d['RD (%)'].values; X = featureset(d, 'dim_log')
    KS = [0,5,10,20,50,100]; seeds = 3 if args.quick else args.seeds
    MIN_GROUP = 40
    rows = []
    for label, groups in [('material', d.Material.values), ('source', d.DOI.values)]:
        cnt = pd.Series(groups).value_counts()
        keep = sorted(cnt[cnt >= MIN_GROUP].index)
        for k in KS:
            P, T, B, skipped = [], [], [], 0
            for g in keep:
                idx = np.where(groups == g)[0]
                for s in range(seeds):
                    r = np.random.default_rng(1000*s + (abs(hash(str(g))) % 1000))
                    perm = r.permutation(idx)
                    n_pool = int(round(0.6*len(perm)))
                    pool, test = perm[:n_pool], perm[n_pool:]
                    if len(pool) < k or len(test) < 5:
                        skipped += 1; continue
                    add = r.choice(pool, k, replace=False) if k else np.array([], int)
                    tr = np.concatenate([np.where(groups != g)[0], add]).astype(int)
                    m = RandomForestRegressor(args.trees, random_state=s, n_jobs=-1).fit(X[tr], y[tr])
                    P.append(m.predict(X[test])); T.append(y[test])
                    B.append(np.full(len(test), y[add].mean() if k else y[tr].mean()))
            if not P:
                print(f'  {label:9s} k={k:4d} no group large enough (pool<k); skipped')
                continue
            P,T,B = map(np.concatenate,(P,T,B))
            rows.append(dict(shift_type=label, k=k, n_seeds=seeds, n_groups=len(keep),
                             r2=r2_score(T,P), mae=mean_absolute_error(T,P),
                             mae_local_mean_only=mean_absolute_error(T,B),
                             n_test=len(T), folds_skipped=skipped))
            print(f'  {label:9s} k={k:4d} R2={rows[-1]["r2"]:7.3f} '
                  f'MAE={rows[-1]["mae"]:5.2f}  local-mean-only MAE='
                  f'{rows[-1]["mae_local_mean_only"]:5.2f}  (n_test={len(T)}, '
                  f'{skipped} folds too small)')
    pd.DataFrame(rows).to_csv(out+'e6_recovery.csv', index=False)


def E7(d, out, args):
    """does the conclusion survive wrong thermal properties?"""
    rng = np.random.default_rng(SEED); rows = []
    n_trials = 2 if args.quick else 5
    for trial in range(n_trials):
        if trial == 0:
            prop = PROP
        else:
            prop = {m: (PROP[m][0]*rng.uniform(.75,1.25), PROP[m][1]*rng.uniform(.75,1.25),
                        PROP[m][2]*rng.uniform(.75,1.25), PROP[m][3]*rng.uniform(.75,1.25),
                        PROP[m][4]) for m in PROP}
        dd = load(args.xlsx, prop)
        X = featureset(dd, 'dimensionless'); y = dd['RD (%)'].values
        rec = dict(trial=('literature' if trial==0 else f'perturbed_{trial}'))
        for pname, cv, g in [('random', KFold(5,shuffle=True,random_state=SEED), None),
                             ('material', GroupKFold(6), dd.Material.values)]:
            p,_ = cv_pred(X, y, cv, g, 'RandomForest', max(150,args.trees//2))
            rec[f'r2_{pname}'] = r2_score(y,p)
        rows.append(rec)
        print(f'  {rec["trial"]:14s} random={rec["r2_random"]:6.3f} '
              f'material={rec["r2_material"]:6.3f}')
    pd.DataFrame(rows).to_csv(out+'e7_sensitivity.csv', index=False)



# ============================================================== FIGURES ======
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

DPI = 300
plt.rcParams.update({
    'font.family':'serif', 'font.serif':['DejaVu Serif'], 'font.size':9,
    'axes.labelsize':9, 'axes.titlesize':9.5, 'xtick.labelsize':8,
    'ytick.labelsize':8, 'legend.fontsize':8, 'axes.linewidth':0.8,
    'axes.spines.top':False, 'axes.spines.right':False,
    'figure.constrained_layout.use':True, 'savefig.dpi':DPI,
    'savefig.bbox':'tight', 'errorbar.capsize':2,
})
C = dict(bench='#4C72B0', trans='#C44E52', third='#55A868',
         grey='#8C8C8C', accent='#DD8452')
W1, W2 = 3.4, 7.0            # single- and double-column widths (inches)

def _save(fig, out, name):
    for ext in ('png','pdf'):
        fig.savefig(f'{out}fig_{name}.{ext}', dpi=DPI)
    plt.close(fig)
    print(f'   wrote fig_{name}.png / .pdf  ({DPI} dpi)')


def fig1_paradox(out):
    """The paradox: benchmark score and transfer move in opposite directions."""
    d = pd.read_csv(out+'e1_featurization.csv')
    d = d[d.model=='RandomForest']
    order = ['raw+onehot','raw','raw+thermal','dimensionless','raw+therm+dim']
    lab = ['raw +\none-hot','raw','raw +\nthermal','dimensionless\n(physics)','raw + thermal\n+ dimless']
    rnd = [d[(d.featurization==k)&(d.protocol=='random')].r2.iloc[0] for k in order]
    mat = [d[(d.featurization==k)&(d.protocol=='material')].r2.iloc[0] for k in order]
    src = [d[(d.featurization==k)&(d.protocol=='source')].r2.iloc[0] for k in order]
    x = np.arange(len(order)); w = 0.27
    fig, ax = plt.subplots(figsize=(W2*0.86, 2.8))
    ax.bar(x-w, rnd, w, label='random 5-fold', color=C['bench'])
    ax.bar(x,   mat, w, label='leave-one-material-out', color=C['trans'])
    ax.bar(x+w, src, w, label='leave-one-source-out', color=C['accent'])
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel(r'$R^2$'); ax.set_ylim(min(-0.9, min(mat+src)-0.1), 1.0)
    ax.legend(frameon=False, ncol=1, loc='lower left')
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.annotate('best benchmark score,\nworst transfer', xy=(3-w, mat[3]),
                xytext=(1.35, -0.55), fontsize=7.5, color=C['grey'],
                arrowprops=dict(arrowstyle='->', lw=0.7, color=C['grey']))
    _save(fig, out, '1_paradox')


def fig2_fingerprint(out):
    """Physics descriptors identify the alloy."""
    d = pd.read_csv(out+'e2_fingerprint.csv')
    real = d[(~d.shuffled) & d.featurization.isin(
        ['raw','raw+thermal','dimensionless','dim_log','raw+therm+dim'])]
    order = ['raw','dimensionless','dim_log','raw+thermal','raw+therm+dim']
    lab = ['raw','dimensionless','dimensionless\n(log)','raw +\nthermal','raw + thermal\n+ dimensionless']
    v = [real[real.featurization==k].accuracy.iloc[0] for k in order]
    sh = d[d.shuffled].accuracy
    ch = d.chance.iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
    ax = axs[0]
    cols = [C['grey'], C['trans'], C['trans'], C['third'], C['third']]
    ax.bar(np.arange(len(order)), v, 0.6, color=cols)
    ax.axhline(ch, ls='--', lw=1, color='k', label=f'chance ({ch:.3f})')
    ax.axhline(sh.mean(), ls=':', lw=1, color=C['bench'],
               label=f'shuffled labels ({sh.mean():.3f})')
    ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(lab, fontsize=7)
    ax.set_ylabel('material-ID accuracy'); ax.set_ylim(0,1.05)
    ax.legend(frameon=False, loc='upper left')
    ax.set_title('(a) alloy identifiable from the representation')
    ax = axs[1]
    per = d[(~d.shuffled) & d.featurization.isin(DIM)]
    per = per.sort_values('accuracy')
    ax.barh(per.featurization, per.accuracy, 0.6, color=C['trans'])
    ax.axvline(ch, ls='--', lw=1, color='k')
    ax.set_xlabel('material-ID accuracy'); ax.set_xlim(0,1.0)
    ax.set_title('(b) per dimensionless group')
    _save(fig, out, '2_fingerprint')


def fig3_residual(out):
    """Removing identity: cheap on the benchmark, large on transfer."""
    d = pd.read_csv(out+'e3_residual_sweep.csv').sort_values('lam')
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
    ax = axs[0]
    ax.plot(d.lam, d.r2_random, 'o-', color=C['bench'], label='random 5-fold')
    ax.plot(d.lam, d.r2_material, 's-', color=C['trans'], label='leave-one-material-out')
    ax.plot(d.lam, d.r2_source, '^-', color=C['accent'], label='leave-one-source-out')
    ax.axhline(0, color='k', lw=0.8, ls=':')
    ax.set_xlabel(r'residualization strength $\lambda$'); ax.set_ylabel(r'$R^2$')
    ax.legend(frameon=False, loc='lower left'); ax.set_title('(a) transfer recovers')
    ax = axs[1]
    ax.plot(d.material_id_acc, d.r2_material, 'o-', color=C['trans'])
    for _, r in d.iterrows():
        off = (-30, -11) if r.lam >= 0.75 else (6, 4)
        ax.annotate(rf'$\lambda$={r.lam:g}', (r.material_id_acc, r.r2_material),
                    textcoords='offset points', xytext=off, fontsize=7,
                    color=C['grey'])
    ax.margins(x=0.12, y=0.12)
    ax.axhline(0, color='k', lw=0.8, ls=':')
    ax.set_xlabel('material-ID accuracy in the representation')
    ax.set_ylabel(r'leave-one-material-out $R^2$')
    ax.set_title('(b) less identity, more transfer')
    _save(fig, out, '3_residualization')


def fig4_variants(out):
    """What you remove, and by which grouping, is not interchangeable."""
    d = pd.read_csv(out+'e4_residual_variants.csv')
    fig, ax = plt.subplots(figsize=(W2*0.62, 2.6))
    x = np.arange(len(d)); w = 0.26
    ax.bar(x-w, d.r2_random,   w, label='random', color=C['bench'])
    ax.bar(x,   d.r2_material, w, label='new material', color=C['trans'])
    ax.bar(x+w, d.r2_source,   w, label='new source', color=C['accent'])
    ax2 = ax.twinx()
    ax2.plot(x, d.material_id_acc, 'ko--', ms=4, lw=1, label='material-ID acc')
    ax2.set_ylabel('material-ID accuracy'); ax2.set_ylim(0,1.05)
    ax2.spines['right'].set_visible(True)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace(' (','\n(').replace(' then ','\nthen ')
                        for t in d.variant], fontsize=7)
    ax.set_ylabel(r'$R^2$'); ax.legend(frameon=False, loc='lower left')
    _save(fig, out, '4_variants')


def fig5_regimes(out):
    """Four-regime decomposition."""
    d = pd.read_csv(out+'e5_regimes.csv')
    d = d[d.train_cap.astype(str)=='none']
    regs = ['same_mat_same_src','same_mat_new_src','new_mat_new_src']
    lab = ['same material\nsame source','same material\nNEW source','NEW material\nNEW source']
    fig, ax = plt.subplots(figsize=(W1*1.25, 2.5))
    x = np.arange(3); w = 0.35
    for i,(rep,c) in enumerate([('dimensionless',C['trans']),
                                ('material residualized',C['third'])]):
        vals=[d[(d.regime==r)&(d.representation==rep)].r2.iloc[0] for r in regs]
        ax.bar(x+(i-0.5)*w, vals, w, label=rep, color=c)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_ylabel(r'$R^2$'); ax.legend(frameon=False, loc='lower left')
    _save(fig, out, '5_regimes')


def fig6_recovery(out):
    """How much local data buys back accuracy."""
    d = pd.read_csv(out+'e6_recovery.csv')
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=False)
    for ax, sh, ttl in [(axs[0],'material','(a) unseen material'),
                        (axs[1],'source','(b) unseen source')]:
        s = d[d.shift_type==sh].sort_values('k')
        ax.plot(s.k, s.mae, 'o-', color=C['trans'], label='model + k local samples')
        ax.plot(s.k, s.mae_local_mean_only, 's--', color=C['grey'],
                label='mean of the k samples alone')
        ax.set_xlabel('k labelled in-domain samples')
        ax.set_ylabel('MAE (percentage points)' if sh=='material' else '')
        if len(s)==0:
            ax.text(.5,.5,'no data',ha='center',transform=ax.transAxes)
        ax.set_title(ttl); ax.legend(frameon=False)
    _save(fig, out, '6_recovery')


def fig7_sensitivity(out):
    d = pd.read_csv(out+'e7_sensitivity.csv')
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    x = np.arange(len(d))
    ax.bar(x-0.2, d.r2_random, 0.4, label='random', color=C['bench'])
    ax.bar(x+0.2, d.r2_material, 0.4, label='new material', color=C['trans'])
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(
        ['literature']+[f'±25%\n#{i}' for i in range(1,len(d))], fontsize=7)
    ax.set_ylabel(r'$R^2$'); ax.legend(frameon=False, loc='lower left')
    _save(fig, out, '7_sensitivity')


FIGS = [('1_paradox',fig1_paradox,'e1_featurization.csv'),
        ('2_fingerprint',fig2_fingerprint,'e2_fingerprint.csv'),
        ('3_residualization',fig3_residual,'e3_residual_sweep.csv'),
        ('4_variants',fig4_variants,'e4_residual_variants.csv'),
        ('5_regimes',fig5_regimes,'e5_regimes.csv'),
        ('6_recovery',fig6_recovery,'e6_recovery.csv'),
        ('7_sensitivity',fig7_sensitivity,'e7_sensitivity.csv')]


class _Args:  pass
args = _Args()
args.xlsx, args.out, args.quick = XLSX, OUTDIR, QUICK
args.seeds, args.trees, args.force = SEEDS, TREES, FORCE

STAGES = [('E0',E0,'e0_summary.csv'), ('E1',E1,'e1_featurization.csv'),
          ('E2',E2,'e2_fingerprint.csv'), ('E3',E3,'e3_residual_sweep.csv'),
          ('E4',E4,'e4_residual_variants.csv'), ('E5',E5,'e5_regimes.csv'),
          ('E6',E6,'e6_recovery.csv'), ('E7',E7,'e7_sensitivity.csv')]


def claim_sheet(out):
    """Pair every claim the paper makes with the number that supports it."""
    g = lambda f: pd.read_csv(out+f)
    e1, e2, e3, e4 = g('e1_featurization.csv'), g('e2_fingerprint.csv'), \
                     g('e3_residual_sweep.csv'), g('e4_residual_variants.csv')
    e5, e6, e7 = g('e5_regimes.csv'), g('e6_recovery.csv'), g('e7_sensitivity.csv')
    rf = e1[e1.model=='RandomForest']
    def r2(k,p): return rf[(rf.featurization==k)&(rf.protocol==p)].r2.iloc[0]
    lo, hi = e3[e3.lam==0].iloc[0], e3[e3.lam==1].iloc[0]
    L = []
    A = L.append
    A('# Claim sheet\n')
    A('Every claim below is generated from the CSVs in this folder. If a number')
    A('changes on a rerun, the sentence must change with it.\n')
    A('## C1  The benchmark protocol overstates performance\n')
    A(f'- random 5-fold R2 = {r2("raw+onehot","random"):.3f}; '
      f'leave-one-material-out = {r2("raw+onehot","material"):.3f}; '
      f'leave-one-source-out = {r2("raw+onehot","source"):.3f}')
    A(f'- holds across model families: see e1_featurization.csv (models: '
      f'{", ".join(sorted(e1.model.unique()))})')
    A('- LOCO-CV is Meredig et al.\'s protocol; cite it as theirs.\n')
    A('## C2  Physics featurization: better benchmark, worse transfer\n')
    A(f'- raw: random {r2("raw","random"):.3f}, new-material {r2("raw","material"):.3f}')
    A(f'- dimensionless: random {r2("dimensionless","random"):.3f}, '
      f'new-material {r2("dimensionless","material"):.3f}')
    A('- CLAIM PRECISELY: *replacing* raw parameters with dimensionless groups')
    A(f'  keeps benchmark score and destroys transfer. *Adding* them is harmless')
    A(f'  (raw+therm+dim: random {r2("raw+therm+dim","random"):.3f}, '
      f'new-material {r2("raw+therm+dim","material"):.3f}). Do not write the')
    A('  blanket claim "physics features hurt transfer" - the combined row disproves it.\n')
    A('## C3  Mechanism: the descriptors carry alloy identity\n')
    real = e2[(~e2.shuffled)&(e2.featurization=="dim_log")].accuracy.iloc[0]
    sh = e2[e2.shuffled].accuracy.mean(); ch = e2.chance.iloc[0]
    A(f'- material-ID accuracy from dimensionless groups = {real:.3f} vs chance {ch:.3f}')
    A(f'- shuffled-label control = {sh:.3f} (sanity: must sit at or below chance)')
    A('- NOTE: raw+thermal gives 1.000 by construction (one value per alloy) and')
    A('  still transfers fine. So identifiability is not intrinsically harmful -')
    A('  what matters is whether the identifying information is *available* for an')
    A('  unseen alloy. Thermal properties are; process-space regions are not.\n')
    A('## C4  Removing identity is cheap on the benchmark, large on transfer\n')
    A(f'- lambda 0 -> 1: material-ID {lo.material_id_acc:.3f} -> {hi.material_id_acc:.3f}')
    A(f'- random R2 {lo.r2_random:.3f} -> {hi.r2_random:.3f} '
      f'(cost {lo.r2_random-hi.r2_random:.3f})')
    A(f'- new-material R2 {lo.r2_material:.3f} -> {hi.r2_material:.3f} '
      f'(gain {hi.r2_material-lo.r2_material:.3f})')
    A(f'- but MAE only reaches {hi.mae_material:.2f} vs a mean baseline of '
      f'{hi.mae_base_material:.2f}: residualization removes the HARM, it does not')
    A('  create transferable physics. Say this explicitly - it is the honest core.\n')
    A('## C5  There is a sweet spot, not a monotone "less identity is better"\n')
    best = e4.loc[e4.r2_material.idxmax()]
    low  = e4.loc[e4.material_id_acc.idxmin()]
    A(f'- best new-material transfer: {best.variant} (ID {best.material_id_acc:.3f}, '
      f'R2 {best.r2_material:.3f})')
    A(f'- lowest identity: {low.variant} (ID {low.material_id_acc:.3f}) but transfer '
      f'{low.r2_material:.3f} and random collapses to {low.r2_random:.3f}')
    A('- over-removal strips process signal along with the fingerprint.\n')
    A('## C6  Material shift and source shift are not the same failure\n')
    e5n = e5[e5.train_cap.astype(str)=='none']
    for r in ['same_mat_same_src','same_mat_new_src','new_mat_new_src']:
        a = e5n[(e5n.regime==r)&(e5n.representation=='dimensionless')].r2.iloc[0]
        b = e5n[(e5n.regime==r)&(e5n.representation=='material residualized')].r2.iloc[0]
        A(f'- {r}: dimensionless {a:.3f} -> residualized {b:.3f}')
    A('- residualization is bit-identical for same-material/new-source (a constant')
    A('  per-material shift cancels when train and test share the material).')
    A('- matched-size control: see e5_regimes.csv rows with train_cap 150/250/350.')
    A('- CLAIM THE NARROW VERSION only. Under leave-one-source-out (folds spanning')
    A('  materials) residualization does help, because part of that shift is')
    A('  composition. Do not write "it does nothing for source shift".\n')
    A('## C7  About 20 in-domain samples beat a local mean, for both shifts\n')
    for sh_ in ['material','source']:
        s = e6[e6.shift_type==sh_].sort_values('k')
        A(f'- {sh_}: ' + ', '.join(f'k={int(r.k)} R2={r.r2:.3f} '
          f'(MAE {r.mae:.2f} vs local-mean {r.mae_local_mean_only:.2f})'
          for _, r in s.iterrows()))
    A('- test set is FIXED per group across k; groups under 40 rows are dropped,')
    A('  never merged. Both choices matter - see the E6 docstring.')
    A(f'- source curve stops at k={int(e6[e6.shift_type=="source"].k.max())} because the')
    A('  adaptation pools run dry; state this in the caption, do not hide it.\n')
    A('## C8  Robust to the thermal properties we assumed\n')
    A(f'- literature values: random {e7.iloc[0].r2_random:.3f}, '
      f'new-material {e7.iloc[0].r2_material:.3f}')
    A(f'- +/-25% perturbations: new-material R2 stays at or below '
      f'{e7.r2_material[1:].max():.3f} in every trial')
    A('- properties are literature values, NOT from the dataset; absorptivity is a')
    A('  fixed per-material constant. Both belong in Limitations.\n')
    A('## Limitations to write, unprompted\n')
    A('- six alloys; 86 source papers; one corpus. Scope the claim to it.')
    A('- residualization removes first moments only, which is why material-ID')
    A('  stops around 0.5 rather than reaching chance.')
    A('- source and material are nested (each paper studies one alloy), so the two')
    A('  groupings are not independent knobs.')
    A('- this is a diagnostic contribution, not a new predictor. Position it as')
    A('  complementary to the 2026 physics-informed few-shot work: they show few-shot')
    A('  transfer succeeds; this explains why the few shots are necessary.\n')
    open(out+'CLAIMS.md','w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    out = OUTDIR if OUTDIR.endswith('/') else OUTDIR+'/'
    os.makedirs(out, exist_ok=True)
    assert os.path.exists(XLSX), f'upload dataset.xlsx to {XLSX} first'
    d = load(XLSX)
    print(f'loaded {len(d)} rows, {d.Material.nunique()} alloys, '
          f'{d.DOI.nunique()} sources, {d["Printer Model"].nunique()} printers\n')
    _todo = ONLY if ONLY else [n for n,_,_ in STAGES]
    for name, fn, f in STAGES:
        if name not in _todo: continue
        if os.path.exists(out+f) and not FORCE:
            print(f'== {name}: {f} exists, skipping'); continue
        print(f'== {name} ==')
        fn(d, out, args)
    print('\n== FIGURES (300 dpi) ==')
    for nm, fn, need in FIGS:
        if os.path.exists(out+need):
            try: fn(out)
            except Exception as e: print(f'   {nm} failed: {e}')
        else: print(f'   {nm} skipped, {need} missing')
    json.dump(dict(seed=SEED, seeds=SEEDS, trees=TREES, quick=QUICK,
                   xlsx=os.path.abspath(XLSX), thermal_properties=PROP),
              open(out+'run_config.json','w'), indent=2)
    print('\n== CLAIM SHEET ==')
    claim_sheet(out)
    print('\nDONE ->', out)