import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')

src=open('src/run_extensions.py').read(); ns={'np':np,'pd':pd,'T0_K':300.0}
exec(src[src.index('PROP = {'):src.index('def featureset')], ns)
d=ns['load']('data/dataset.xlsx')

DPI=300
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
 'font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':7,
 'ytick.labelsize':7,'legend.fontsize':6.6,'axes.linewidth':0.8,
 'axes.spines.top':False,'axes.spines.right':False,
 'figure.constrained_layout.use':True,'savefig.dpi':DPI,'savefig.bbox':'tight'})

order=['316L','AlSi10Mg','18Ni300','IN718','Ti6Al4V','CuCrZr']
col=dict(zip(order,['#4C72B0','#DD8452','#55A868','#C44E52','#8172B3','#937860']))
mk =dict(zip(order,['o','s','^','D','v','P']))

fig,axs=plt.subplots(1,3,figsize=(7.0,2.35))

# (a) how many samples, and from how many studies
ax=axs[0]
n=[ (d.Material==a).sum() for a in order]
srcn=[ d[d.Material==a].DOI.nunique() for a in order]
y=np.arange(len(order))
ax.barh(y,n,0.62,color=[col[a] for a in order])
ax.set_yticks(y); ax.set_yticklabels(order); ax.invert_yaxis()
ax.set_xlabel('samples'); ax.set_xlim(0,430)
ax.set_title('(a) six alloys, 86 source studies')
for yi,(v,sn) in enumerate(zip(n,srcn)):
    ax.text(v+8,yi,f'{v}  ({sn} studies)',va='center',fontsize=6.6,color='#333333')

# (b) the target
ax=axs[1]
data=[d.loc[d.Material==a,'RD (%)'].values for a in order]
bp=ax.boxplot(data,vert=False,widths=0.6,patch_artist=True,
              flierprops=dict(marker='.',ms=2,alpha=.45,mec='none',mfc='#666666'),
              medianprops=dict(color='k',lw=1))
for p,a in zip(bp['boxes'],order):
    p.set_facecolor(col[a]); p.set_alpha(.75); p.set_edgecolor('none')
ax.set_yticks(np.arange(1,len(order)+1)); ax.set_yticklabels(order)
ax.invert_yaxis(); ax.set_xlim(30,101)
ax.set_xlabel('relative density (%)')
ax.set_title('(b) target variable')

# (c) alloys occupy separate regions of descriptor space
ax=axs[2]
for a in order:
    m=d.Material==a
    ax.scatter(d.loc[m,'VED'],d.loc[m,'Peclet'],s=7,alpha=.5,
               c=col[a],marker=mk[a],linewidths=0,label=a)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('$E_v$  (J m$^{-3}$)'); ax.set_ylabel('P\u00e9clet number')
ax.set_title('(c) descriptor space, by alloy')
ax.legend(frameon=False,ncol=2,loc='lower left',handletextpad=0.2,
          columnspacing=0.8,borderaxespad=0.3,markerscale=1.6)

for ext in ('pdf','png'):
    fig.savefig(f'results/fig_0_dataset.{ext}',dpi=DPI)
print('written')
