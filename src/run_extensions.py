#!/usr/bin/env python3
"""
run_extensions.py -- stages E8-E10 (MLP, importance shift, CORAL).

    python src/run_extensions.py

Run AFTER run_main.py; reads results/e1_featurization.csv.
E8 is the slow stage, roughly 20 minutes. Stages skip if their CSV exists.
"""
import argparse
_p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
_p.add_argument('--xlsx',  default='data/dataset.xlsx')
_p.add_argument('--out',   default='results/')
_p.add_argument('--trees', type=int, default=300)
_p.add_argument('--seeds', type=int, default=3, help='MLP seeds')
_p.add_argument('--quick', action='store_true')
_p.add_argument('--force', action='store_true')
_a = _p.parse_args()
XLSX, OUTDIR, QUICK, FORCE = _a.xlsx, _a.out, _a.quick, _a.force
TREES, MLP_SEEDS = _a.trees, _a.seeds

# ==============================================================================
#  CELL 2 — AI/ML EXTENSIONS
#  Run AFTER run_main.py. Reads results/, adds three stages + figures.
#
#  E8   MLP added to the model comparison.
#       Point is NOT "does a neural net score higher". It is: does more model
#       capacity mean more exploitation of the material fingerprint? Ridge
#       (low capacity) barely drops under material shift; trees collapse. The
#       MLP completes that axis so the claim spans linear / ensemble / neural.
#
#  E9   Feature-importance shift.
#       Does the model's EXPLANATION change with the evaluation domain, not just
#       its score? Compares RF importance rankings across protocols. Includes the
#       control that matters: within-protocol fold-to-fold instability. Without
#       it you cannot tell a domain effect from ordinary variance.
#
#  E10  CORAL vs mean residualization.
#       CORAL (Sun & Saenko) aligns second-order statistics in closed form, no
#       training. Gives a citable domain-adaptation baseline, so the intervention
#       is a method comparison rather than "we subtracted a mean".
#
#  Figures 8/9/10 at 300 dpi, PNG + PDF, same style as cell 1.
#
#  RUNTIME: E8 ~22 min, E9 ~10 s, E10 ~50 s. Stages skip if their CSV exists,
#  so a disconnect costs one stage. Set QUICK=True for a ~7 min smoke test.
# ==============================================================================

import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, GroupKFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr

                  # so 5 featurizations x 3 protocols x 3 seeds ~= 22 min
SEED   = 0
T0_K   = 300.0

PROP = {'316L':(8000,500,16.3,1700,0.35), 'IN718':(8190,435,11.2,1610,0.35),
        'Ti6Al4V':(4430,560,7.2,1900,0.40), 'CuCrZr':(8900,390,320.0,1350,0.10),
        'AlSi10Mg':(2670,910,150.0,1140,0.12), '18Ni300':(8100,450,20.0,1690,0.35)}
RAW   = ['Laser Power (W)','Scan Speed (mm/s)','Hatch space (mm)',
         'Layer thickness (mm)','Spot size (mm)','Geometric Factor','D50 μm']
CATS  = ['Density Measurement Method','Atmosphere','Printed Geom.']
THERM = ['rho','Cp','k','Tm','alpha','hs']
DIM   = ['VED','normH','Peclet','LOF','hatch_n','t_over_d50']


def load(xlsx):
    d = pd.read_excel(xlsx, 'data').reset_index(drop=True)
    P = d['Laser Power (W)'].values; v = d['Scan Speed (mm/s)'].values/1000.0
    h = d['Hatch space (mm)'].values/1000.0; t = d['Layer thickness (mm)'].values/1000.0
    sg = d['Spot size (mm)'].values/2000.0
    rho = d.Material.map(lambda m: PROP[m][0]).values
    Cp  = d.Material.map(lambda m: PROP[m][1]).values
    kk  = d.Material.map(lambda m: PROP[m][2]).values
    Tm  = d.Material.map(lambda m: PROP[m][3]).values
    A   = d.Material.map(lambda m: PROP[m][4]).values
    alpha = kk/(rho*Cp); hs = rho*Cp*(Tm-T0_K)
    d['rho'],d['Cp'],d['k'],d['Tm'],d['alpha'],d['hs'] = rho,Cp,kk,Tm,alpha,hs
    d['VED']=P/(v*h*t)/1e6
    d['normH']=A*P/(hs*np.sqrt(np.pi*alpha*v*sg**3))
    d['Peclet']=v*sg/alpha
    d['LOF']=np.sqrt(A*P/(np.e*np.pi*rho*Cp*(Tm-T0_K)*v))*1e6/(t*1e6)
    d['hatch_n']=h/sg; d['t_over_d50']=t*1e6/d['D50 μm'].values
    return d


def featureset(d, kind, names=False):
    if kind=='raw':             cols=RAW
    elif kind=='raw+thermal':   cols=RAW+THERM
    elif kind=='dimensionless': cols=DIM
    elif kind=='raw+therm+dim': cols=RAW+THERM+DIM
    elif kind=='dim_log':
        X=np.log(np.abs(d[DIM].values.astype(float))+1e-12)
        return (X, DIM) if names else X
    elif kind=='raw+onehot':
        F=pd.get_dummies(d[RAW+CATS+['Material']], columns=CATS+['Material'])
        return (F.values.astype(float), list(F.columns)) if names else F.values.astype(float)
    F = pd.get_dummies(d[cols+CATS], columns=CATS)
    return (F.values.astype(float), list(F.columns)) if names else F.values.astype(float)


def mk_mlp(seed):
    return make_pipeline(StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(128,64), activation='relu', alpha=1e-3,
                     learning_rate_init=1e-3, max_iter=600, early_stopping=True,
                     n_iter_no_change=15, validation_fraction=0.15,
                     random_state=seed))


def residual_mean(X, g, lam=1.0):
    Z=X.copy(); gm=X.mean(0)
    for u in np.unique(g):
        m=g==u; Z[m]=X[m]-lam*(X[m].mean(0)-gm)
    return Z


def coral(X, g, eps=1e-3, minn=10):
    """CORAL: whiten each group by its own covariance, recolour with the global
    covariance. Removes first AND second order domain statistics in closed form."""
    def sqrtm_psd(C, power):
        w, V = np.linalg.eigh(C)
        w = np.clip(w, eps, None)
        return V @ np.diag(w**power) @ V.T
    gm = X.mean(0)
    Cg = np.cov(X.T) + eps*np.eye(X.shape[1])
    Cg_half = sqrtm_psd(Cg, 0.5)
    Z = X.copy()
    for u in np.unique(g):
        m = g == u
        if m.sum() < minn: continue
        Xu = X[m]; mu = Xu.mean(0)
        Cu = np.cov(Xu.T) + eps*np.eye(X.shape[1])
        Z[m] = (Xu - mu) @ sqrtm_psd(Cu, -0.5) @ Cg_half + gm
    return Z


# ================================================================== stages ====
def E8(d, out):
    """MLP across featurizations and protocols; capacity vs shortcut use."""
    y = d['RD (%)'].values
    kinds = ['raw','dimensionless','raw+therm+dim'] if QUICK else \
            ['raw+onehot','raw','raw+thermal','dimensionless','raw+therm+dim']
    prots = [('random', KFold(5,shuffle=True,random_state=SEED), None),
             ('material', GroupKFold(6), d.Material.values),
             ('source', GroupKFold(10), d.DOI.values)]
    seeds = 2 if QUICK else MLP_SEEDS
    rows=[]
    for kind in kinds:
        X = featureset(d, kind)
        for pname, cv, g in prots:
            r2s, maes = [], []
            for s in range(seeds):
                p=np.zeros(len(y))
                for tr,te in cv.split(X,y,g):
                    p[te]=mk_mlp(s).fit(X[tr],y[tr]).predict(X[te])
                r2s.append(r2_score(y,p)); maes.append(mean_absolute_error(y,p))
            rows.append(dict(featurization=kind, protocol=pname, model='MLP',
                             n_seeds=seeds, r2=np.mean(r2s), r2_std=np.std(r2s),
                             mae=np.mean(maes), mae_std=np.std(maes)))
            print(f'  {kind:16s} {pname:9s} MLP  R2={np.mean(r2s):7.3f} '
                  f'+/-{np.std(r2s):.3f}  MAE={np.mean(maes):5.2f}')
    pd.DataFrame(rows).to_csv(out+'e8_mlp.csv', index=False)


def E9(d, out):
    """Does the explanation change with the evaluation domain?"""
    y = d['RD (%)'].values
    X, names = featureset(d, 'dim_log', names=True)
    prots = [('random', KFold(5,shuffle=True,random_state=SEED), None),
             ('material', GroupKFold(6), d.Material.values),
             ('source', GroupKFold(10), d.DOI.values)]
    imps = {}
    for pname, cv, g in prots:
        per_fold=[]
        for tr,_ in cv.split(X,y,g):
            m=RandomForestRegressor(TREES, random_state=SEED, n_jobs=-1).fit(X[tr],y[tr])
            per_fold.append(m.feature_importances_)
        imps[pname]=np.array(per_fold)
    ref = imps['random'].mean(0)
    rows=[]
    for pname, arr in imps.items():
        # cross-protocol: how far is each fold's ranking from the random-split mean
        cross=[spearmanr(ref, a).correlation for a in arr]
        # WITHIN-protocol control: fold-to-fold agreement inside this protocol
        within=[spearmanr(arr[i],arr[j]).correlation
                for i in range(len(arr)) for j in range(i+1,len(arr))]
        rows.append(dict(protocol=pname, n_folds=len(arr),
                         rank_corr_vs_random=np.mean(cross),
                         rank_corr_vs_random_std=np.std(cross),
                         within_protocol_rank_corr=np.mean(within),
                         within_protocol_std=np.std(within)))
        print(f'  {pname:9s} rank-corr vs random split = {np.mean(cross):6.3f}'
              f'   within-protocol control = {np.mean(within):6.3f}')
    pd.DataFrame(rows).to_csv(out+'e9_importance_shift.csv', index=False)
    imp_tab = pd.DataFrame({p: a.mean(0) for p,a in imps.items()}, index=names)
    imp_tab.to_csv(out+'e9_importances.csv')
    print(imp_tab.round(3).to_string())


def E10(d, out):
    """CORAL vs mean residualization vs nothing."""
    y=d['RD (%)'].values; mat=d.Material.values; src=d.DOI.values
    X0=featureset(d,'dim_log')
    variants={'none':X0,
              'mean residualization':residual_mean(X0,mat),
              'CORAL (material)':coral(X0,mat),
              'CORAL (source)':coral(X0,src)}
    rows=[]
    for name,Z in variants.items():
        acc=cross_val_score(RandomForestClassifier(TREES,random_state=SEED,n_jobs=-1),
                            Z,mat,cv=5).mean()
        rec=dict(method=name, material_id_acc=acc)
        for pname,cv,g in [('random',KFold(5,shuffle=True,random_state=SEED),None),
                           ('material',GroupKFold(6),mat),('source',GroupKFold(10),src)]:
            p=np.zeros(len(y))
            for tr,te in cv.split(Z,y,g):
                p[te]=RandomForestRegressor(TREES,random_state=SEED,n_jobs=-1)\
                        .fit(Z[tr],y[tr]).predict(Z[te])
            rec[f'r2_{pname}']=r2_score(y,p); rec[f'mae_{pname}']=mean_absolute_error(y,p)
        rows.append(rec)
        print(f'  {name:24s} matID={acc:.3f} random={rec["r2_random"]:6.3f} '
              f'material={rec["r2_material"]:6.3f} source={rec["r2_source"]:6.3f}')
    pd.DataFrame(rows).to_csv(out+'e10_coral.csv', index=False)


# ================================================================== figures ===
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DPI=300
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
    'font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'xtick.labelsize':8,
    'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':0.8,
    'axes.spines.top':False,'axes.spines.right':False,
    'figure.constrained_layout.use':True,'savefig.dpi':DPI,'savefig.bbox':'tight'})
C=dict(bench='#4C72B0',trans='#C44E52',third='#55A868',grey='#8C8C8C',accent='#DD8452')
W1,W2=3.4,7.0

def _save(fig,out,name):
    for ext in ('png','pdf'): fig.savefig(f'{out}fig_{name}.{ext}',dpi=DPI)
    plt.close(fig); print(f'   wrote fig_{name}.png / .pdf  ({DPI} dpi)')


def fig8_capacity(out):
    """Model capacity mediates the shortcut."""
    e1=pd.read_csv(out+'e1_featurization.csv'); e8=pd.read_csv(out+'e8_mlp.csv')
    both=pd.concat([e1[['featurization','protocol','model','r2']],
                    e8[['featurization','protocol','model','r2']]])
    both=both[both.featurization=='dimensionless']
    order=['Ridge','GradientBoosting','RandomForest','MLP']
    order=[m for m in order if m in set(both.model)]
    rnd=[both[(both.model==m)&(both.protocol=='random')].r2.iloc[0] for m in order]
    mat=[both[(both.model==m)&(both.protocol=='material')].r2.iloc[0] for m in order]
    fig,axs=plt.subplots(1,2,figsize=(W2,2.5))
    x=np.arange(len(order)); w=0.36
    ax=axs[0]
    ax.bar(x-w/2,rnd,w,label='random 5-fold',color=C['bench'])
    ax.bar(x+w/2,mat,w,label='leave-one-material-out',color=C['trans'])
    ax.axhline(0,color='k',lw=0.8); ax.set_xticks(x)
    if min(mat) < -2:
        ax.set_yscale('symlog', linthresh=1); ax.set_ylabel(r'$R^2$ (symlog)')
    LBL={'Ridge':'Ridge\n(linear)','GradientBoosting':'Gradient\nBoosting',
         'RandomForest':'Random\nForest','MLP':'MLP\n(neural)'}
    ax.set_xticklabels([LBL[m] for m in order],fontsize=7.5)
    ax.set_ylabel(r'$R^2$'); ax.legend(frameon=False,loc='lower left')
    ax.set_title('(a) dimensionless features, by model')
    ax=axs[1]
    gap=np.array(rnd)-np.array(mat)
    ax.plot(range(len(order)),gap,'o-',color=C['accent'])
    for i,g in enumerate(gap):
        ax.annotate(f'{g:.2f}',(i,g),textcoords='offset points',xytext=(0,6),
                    ha='center',fontsize=7,color=C['grey'])
    ax.set_xticks(range(len(order)))
    SH={'Ridge':'Ridge','GradientBoosting':'GB','RandomForest':'RF','MLP':'MLP'}
    ax.set_xticklabels([SH[m] for m in order])
    ax.set_ylabel('benchmark $-$ transfer gap')
    ax.set_title('(b) the gap grows with capacity')
    _save(fig,out,'8_capacity')


def fig9_importance(out):
    e9=pd.read_csv(out+'e9_importance_shift.csv')
    imp=pd.read_csv(out+'e9_importances.csv',index_col=0)
    fig,axs=plt.subplots(1,2,figsize=(W2,2.5))
    ax=axs[0]; x=np.arange(len(e9))
    ax.bar(x-0.2,e9.rank_corr_vs_random,0.4,yerr=e9.rank_corr_vs_random_std,
           label='vs random-split ranking',color=C['trans'])
    ax.bar(x+0.2,e9.within_protocol_rank_corr,0.4,yerr=e9.within_protocol_std,
           label='within-protocol control',color=C['grey'])
    ax.set_xticks(x); ax.set_xticklabels(e9.protocol); ax.set_ylim(0,1.05)
    ax.set_ylabel("Spearman rank corr."); ax.legend(frameon=False,loc='lower left')
    ax.set_title('(a) importance ranking stability')
    ax=axs[1]
    imp.plot.barh(ax=ax,width=0.75,color=[C['bench'],C['trans'],C['accent']],legend=True)
    ax.set_xlabel('mean RF importance'); ax.legend(frameon=False,title=None)
    ax.set_title('(b) which features the model uses')
    _save(fig,out,'9_importance_shift')


def fig10_coral(out):
    d=pd.read_csv(out+'e10_coral.csv')
    fig,ax=plt.subplots(figsize=(W2*0.62,2.6))
    x=np.arange(len(d)); w=0.26
    ax.bar(x-w,d.r2_random,w,label='random',color=C['bench'])
    ax.bar(x,  d.r2_material,w,label='new material',color=C['trans'])
    ax.bar(x+w,d.r2_source,w,label='new source',color=C['accent'])
    ax2=ax.twinx(); ax2.plot(x,d.material_id_acc,'ko--',ms=4,lw=1)
    ax2.set_ylabel('material-ID accuracy'); ax2.set_ylim(0,1.05)
    ax2.spines['right'].set_visible(True)
    ax.axhline(0,color='k',lw=0.8); ax.set_xticks(x)
    ax.set_xticklabels([t.replace(' (','\n(') for t in d.method],fontsize=7.5)
    ax.set_ylabel(r'$R^2$'); ax.legend(frameon=False,loc='lower left')
    _save(fig,out,'10_adaptation_methods')


# ===================================================================== run ====
if __name__ == '__main__':
    out = OUTDIR if OUTDIR.endswith('/') else OUTDIR+'/'
    assert os.path.exists(out+'e1_featurization.csv'), 'run cell 1 first'
    d = load(XLSX)
    print(f'loaded {len(d)} rows\n')
    for name, fn, f in [('E8',E8,'e8_mlp.csv'), ('E9',E9,'e9_importance_shift.csv'),
                        ('E10',E10,'e10_coral.csv')]:
        if os.path.exists(out+f) and not FORCE:
            print(f'== {name}: {f} exists, skipping'); continue
        print(f'== {name} ==')
        fn(d, out)
    print('\n== FIGURES (300 dpi) ==')
    for nm,fn,need in [('8_capacity',fig8_capacity,'e8_mlp.csv'),
                       ('9_importance_shift',fig9_importance,'e9_importance_shift.csv'),
                       ('10_adaptation',fig10_coral,'e10_coral.csv')]:
        if os.path.exists(out+need):
            try: fn(out)
            except Exception as e: print(f'   {nm} failed: {e}')
        else: print(f'   {nm} skipped, {need} missing')

    # --- append to the claim sheet -------------------------------------------
    e8=pd.read_csv(out+'e8_mlp.csv'); e9=pd.read_csv(out+'e9_importance_shift.csv')
    e10=pd.read_csv(out+'e10_coral.csv'); e1=pd.read_csv(out+'e1_featurization.csv')
    L=['\n## C9  Model capacity mediates the shortcut\n']
    dm=e1[(e1.featurization=='dimensionless')]
    for m in ['Ridge','GradientBoosting','RandomForest']:
        r=dm[(dm.model==m)&(dm.protocol=='random')].r2.iloc[0]
        t=dm[(dm.model==m)&(dm.protocol=='material')].r2.iloc[0]
        L.append(f'- {m}: random {r:.3f}, new-material {t:.3f}, gap {r-t:.3f}')
    m8=e8[(e8.featurization=='dimensionless')]
    r=m8[m8.protocol=='random'].r2.iloc[0]; t=m8[m8.protocol=='material'].r2.iloc[0]
    L.append(f'- MLP: random {r:.3f}, new-material {t:.3f}, gap {r-t:.3f} '
             f'(mean of {int(m8.n_seeds.iloc[0])} seeds)')
    L.append('- the fingerprint is only exploitable by models flexible enough to')
    L.append('  memorise per-alloy regions. Report the gap, not just the scores.\n')
    L.append('## C10  The explanation shifts with the evaluation domain\n')
    for _,r_ in e9.iterrows():
        L.append(f'- {r_.protocol}: rank-corr vs random split {r_.rank_corr_vs_random:.3f} '
                 f'(within-protocol control {r_.within_protocol_rank_corr:.3f})')
    L.append('- the control is essential: only claim a domain effect if the')
    L.append('  cross-protocol correlation is clearly below the within-protocol one.\n')
    L.append('## C11  Adaptation method comparison\n')
    for _,r_ in e10.iterrows():
        L.append(f'- {r_.method}: matID {r_.material_id_acc:.3f}, random {r_.r2_random:.3f}, '
                 f'new-material {r_.r2_material:.3f}, new-source {r_.r2_source:.3f}')
    L.append('- CORAL is Sun & Saenko; cite it. If mean residualization matches or')
    L.append('  beats it, say so plainly - the simpler method winning is a result.\n')
    open(out+'CLAIMS.md','a').write('\n'.join(L))
    print('\n'.join(L))
    print('\nDONE ->', out)