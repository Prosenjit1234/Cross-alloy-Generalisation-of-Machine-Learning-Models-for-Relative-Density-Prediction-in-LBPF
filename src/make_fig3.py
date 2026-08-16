import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd, numpy as np

DPI=300
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
 'font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':7,
 'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':0.8,
 'axes.spines.top':False,'axes.spines.right':False,
 'figure.constrained_layout.use':True,'savefig.dpi':DPI,'savefig.bbox':'tight'})
C=dict(bench='#4C72B0',trans='#C44E52',accent='#DD8452',grey='#8C8C8C')

d=pd.read_csv('results/e3_residual_sweep.csv').sort_values('lam')

fig,axs=plt.subplots(1,2,figsize=(7.0,3.0))

# ---- (a) performance vs lambda -------------------------------------------
ax=axs[0]
ax.plot(d.lam,d.r2_random,'o-',color=C['bench'],ms=4,lw=1.4,
        label='interpolative (random 5-fold)')
ax.plot(d.lam,d.r2_material,'s-',color=C['trans'],ms=4,lw=1.4,
        label='alloy held out')
ax.plot(d.lam,d.r2_source,'^-',color=C['accent'],ms=4,lw=1.4,
        label='source study held out')
ax.axhline(0,color='k',lw=0.7,ls=':')
ax.set_xlabel(r'residualisation strength $\lambda$')
ax.set_ylabel(r'$R^2$')
ax.set_xlim(-0.06,1.06); ax.set_ylim(-0.70,0.76)
ax.set_title('(a) transfer recovers, benchmark barely moves')
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.28),ncol=1,
          handlelength=1.8,borderaxespad=0.0)

# ---- (b) identity vs transfer --------------------------------------------
ax=axs[1]
ax.plot(d.material_id_acc,d.r2_material,'o-',color=C['trans'],ms=5,lw=1.4,
        zorder=3)
ax.axhline(0,color='k',lw=0.7,ls=':')
# offsets chosen per point so no label sits on the line or off the axes
off={0.00:(-9,-11),0.25:(-9,-11),0.50:(10,3),0.75:(10,-11),1.00:(10,3)}
ha ={0.00:'right',0.25:'right',0.50:'left',0.75:'left',1.00:'left'}
for _,r in d.iterrows():
    ax.annotate(rf'$\lambda={r.lam:g}$',(r.material_id_acc,r.r2_material),
                textcoords='offset points',xytext=off[r.lam],
                ha=ha[r.lam],fontsize=7,color=C['grey'])
ax.set_xlabel('alloy-ID accuracy in the representation')
ax.set_ylabel(r'alloy-held-out $R^2$')
ax.set_xlim(0.478,0.782); ax.set_ylim(-0.72,0.09)
ax.set_title('(b) less alloy identity, more transfer')

for ext in ('pdf','png'):
    fig.savefig(f'results/fig_3_residualization.{ext}',dpi=DPI)
print('written')
