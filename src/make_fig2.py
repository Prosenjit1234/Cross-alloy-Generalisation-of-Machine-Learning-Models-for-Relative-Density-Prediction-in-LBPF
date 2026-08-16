import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd, numpy as np

DPI=300
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
 'font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':7,
 'ytick.labelsize':7,'legend.fontsize':6.8,'axes.linewidth':0.8,
 'axes.spines.top':False,'axes.spines.right':False,
 'figure.constrained_layout.use':True,'savefig.dpi':DPI,'savefig.bbox':'tight'})
C=dict(bench='#4C72B0',trans='#C44E52',third='#55A868',grey='#8C8C8C')

d=pd.read_csv('results/e2_fingerprint.csv')
real=d[~d.shuffled]; ch=d.chance.iloc[0]; sh=d[d.shuffled].accuracy
UNI=1/6

# panel (a): horizontal bars -> no rotated/overlapping x labels
order=['raw','dimensionless','dim_log','raw+thermal','raw+therm+dim']
lab={'raw':'raw','dimensionless':'physics-derived',
     'dim_log':'physics-derived (log)','raw+thermal':'raw + thermal',
     'raw+therm+dim':'raw + thermal + phys.'}
v=[real[real.featurization==k].accuracy.iloc[0] for k in order]
col=[C['grey'],C['trans'],C['trans'],C['third'],C['third']]

# panel (b)
DIM=['VED','normH','Peclet','LOF','hatch_n','t_over_d50']
nice={'VED':r'$E_v$','normH':r'$\Delta H/h_s$','Peclet':r'$\mathrm{Pe}$',
      'LOF':r'$d/t$','hatch_n':r'$h/\sigma$','t_over_d50':r'$t/D_{50}$'}
p=real[real.featurization.isin(DIM)].sort_values('accuracy')

fig,axs=plt.subplots(1,2,figsize=(7.0,2.65))

ax=axs[0]
y=np.arange(len(order))
ax.barh(y,v,0.62,color=col)
ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in order])
ax.invert_yaxis()
ax.axvline(UNI,ls='--',lw=1,color='k')
ax.axvline(ch,ls='-.',lw=1,color=C['bench'])
ax.axvline(sh.mean(),ls=':',lw=1.2,color=C['third'])
ax.set_xlim(0,1.08); ax.set_xlabel('alloy-ID accuracy')
ax.set_title('(a) by representation')
for yi,val in zip(y,v):
    ax.text(val+0.015,yi,f'{val:.2f}',va='center',fontsize=6.8,color='#333333')
h=[plt.Line2D([],[],ls='--',c='k',lw=1,label=f'uniform chance {UNI:.3f}'),
   plt.Line2D([],[],ls='-.',c=C['bench'],lw=1,label=f'majority class {ch:.3f}'),
   plt.Line2D([],[],ls=':',c=C['third'],lw=1.2,label=f'shuffled labels {sh.mean():.3f}')]
ax.legend(handles=h,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.30),
          ncol=3,handlelength=1.6,columnspacing=1.2,borderaxespad=0.0)

ax=axs[1]
y2=np.arange(len(p))
ax.barh(y2,p.accuracy,0.62,color=C['trans'])
ax.set_yticks(y2); ax.set_yticklabels([nice[k] for k in p.featurization])
ax.axvline(UNI,ls='--',lw=1,color='k')
ax.axvline(ch,ls='-.',lw=1,color=C['bench'])
ax.set_xlim(0,0.82); ax.set_xlabel('alloy-ID accuracy')
ax.set_title('(b) each physics-derived descriptor alone')
for yi,val in zip(y2,p.accuracy):
    ax.text(val+0.012,yi,f'{val:.2f}',va='center',fontsize=6.8,color='#333333')

for ext in ('pdf','png'):
    fig.savefig(f'results/fig_2_fingerprint.{ext}',dpi=DPI)
print('written')
