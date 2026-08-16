import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

DPI=300
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
 'savefig.dpi':DPI,'savefig.bbox':'tight'})

INK='#1a1a1a'; MUTE='#7a7a7a'; RULE='#d8d8d8'
BLUE='#3b6ea5'; RED='#b04a4a'; GREY='#8a8a8a'; ORANGE='#c47a3c'; GREEN='#4a8c5f'
def tint(hexc,a):
    h=hexc.lstrip('#'); r,g,b=[int(h[i:i+2],16)/255 for i in (0,2,4)]
    return (1-a+a*r, 1-a+a*g, 1-a+a*b)

fig,ax=plt.subplots(figsize=(7.16,3.35))
ax.set_xlim(0,130); ax.set_ylim(0,58); ax.axis('off')

def box(x,y,w,h,text,c,fs=7.0,weight='normal'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,
        boxstyle='round,pad=0.45,rounding_size=0.9',
        fc=tint(c,0.11), ec=c, lw=0.85, zorder=2))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,color=INK,
            zorder=3,linespacing=1.45,weight=weight)

def arrow(x1,y1,x2,y2,c='#9a9a9a',ls='-',lw=0.75):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',
        mutation_scale=6.5,lw=lw,color=c,linestyle=ls,
        shrinkA=1.5,shrinkB=1.5,zorder=1))

def stage(x,y,t):
    ax.text(x,y,' '.join(t.upper()),ha='center',fontsize=5.8,color=MUTE)

# ---- stage labels + hairline rule ---------------------------------------
for x,t in [(13,'dataset'),(43,'representation'),(75,'protocol'),(111,'outcome')]:
    stage(x,52.5,t)
ax.plot([1,129],[50.3,50.3],lw=0.6,color=RULE,zorder=0)

# ---- pipeline ------------------------------------------------------------
box(2,29,22,13,'Public LPBF corpus\n1,579 samples\n6 alloys, 86 studies',BLUE,6.9)

box(30,37,26,7.5,'Raw process\nparameters',GREY,6.9)
box(30,27,26,7.5,'Physics-derived\ndescriptors',RED,6.9)

box(62,40,27,5.8,'Random 5-fold',ORANGE,6.9)
box(62,32.5,27,5.8,'Alloy held out',ORANGE,6.9)
box(62,25,27,5.8,'Source study held out',ORANGE,6.9)

box(95,38.5,33,7.2,'$R^2\\approx0.75$',BLUE,7.4)
box(95,25,33,10.5,'$R^2\\leq0$\nat or below the\ntraining-mean baseline',RED,6.9)

arrow(24,37,30,40.7); arrow(24,33,30,31)
for yy in (42.9,35.4,27.9):
    arrow(56,40.7,62,yy); arrow(56,31,62,yy)
arrow(89,42.9,95,42.1)
arrow(89,35.4,95,32); arrow(89,27.9,95,29)

# ---- diagnosis, set apart -------------------------------------------------
ax.add_patch(Rectangle((28,1),100,15.5,fc='#fafafa',ec=RULE,lw=0.6,zorder=0))
stage(41,18.6,'diagnosis')

box(31,4,24,9,'Can a classifier\nrecover the alloy\nfrom the features?',GREEN,6.9)
box(62,5.3,27,6.5,'Yes, far above chance:\nidentity leakage',GREEN,6.9)
box(95,5.3,33,6.5,'Removing it restores transfer\nat little benchmark cost',GREEN,6.9)

arrow(42,27,42,13.2,c=GREEN,ls=(0,(3,2)))
arrow(55,8.5,62,8.5,c=GREEN); arrow(89,8.5,95,8.5,c=GREEN)

for ext in ('pdf','png'):
    fig.savefig(f'results/fig_0_overview.{ext}',dpi=DPI)
print('written')
