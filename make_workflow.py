from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
p=Path(__file__).parent/'figures'/'Framework_Workflow.png'
fig,ax=plt.subplots(figsize=(12.1,4.8));ax.set_xlim(0,12);ax.set_ylim(0,5);ax.axis('off')
def box(x,y,w,h,text,face,fs=10):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.10,rounding_size=.09',facecolor=face,edgecolor='#34485c',linewidth=1))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,fontweight='semibold',color='#183247',linespacing=1.35)
def ar(x1,y1,x2,y2):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,color='#26394c',linewidth=1.35))
box(.3,3.15,2.1,1.1,'3 PUBLIC DATASETS\n60/20/20 split','#dcebf4')
box(3.0,3.15,2.25,1.1,'TRAIN MODELS\nLR · RF · Extra Trees','#dcebf4')
box(5.8,3.15,2.35,1.1,'FIXED EXPLAINERS\nLinearSHAP · TreeSHAP','#dcebf4')
box(8.7,3.15,2.8,1.1,'REFERENCE SIGNATURE\n& NULL THRESHOLDS','#deefe9')
for x1,x2 in [(2.4,3.0),(5.25,5.8),(8.15,8.7)]:ar(x1,3.7,x2,3.7)
box(.35,.85,2.25,1.3,'SYNTHETIC DRIFT\nCovariate · Prior\nGradual · Concept','#ffe4c2')
box(3.2,.85,2.15,1.3,'WINDOW METRICS\nAccuracy · ECE\nSHAP signature','#eef1f4')
box(5.95,.85,2.15,1.3,'ESI & BASELINES\nFeature / Confidence\nchange scores','#deefe9')
box(8.65,.85,2.95,1.3,'RELIABILITY AUDIT\nFalse alarms · Early warning\nMasking faithfulness','#e5e3f2')
for x1,x2 in [(2.6,3.2),(5.35,5.95),(8.1,8.65)]: ar(x1,1.5,x2,1.5)
ar(1.35,3.15,1.35,2.15);ar(10.1,3.15,10.1,2.15)
fig.tight_layout(pad=.4);fig.savefig(p,dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
print(p)
