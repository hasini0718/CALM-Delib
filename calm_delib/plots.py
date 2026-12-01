import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .learning import ece

def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--output',default='outputs/figures');a=p.parse_args()
    Path(a.output).mkdir(parents=True,exist_ok=True)
    summaries=[]
    for path in a.files:
        rows=[json.loads(s) for s in open(path) if s.strip()]
        if not rows:continue
        label=Path(path).stem
        summaries.append((label,np.mean([r['tokens'] for r in rows]),np.mean([r['correct'] for r in rows])))
        bins=np.linspace(0,1,11);xs=[];ys=[]
        for lo,hi in zip(bins[:-1],bins[1:]):
            subset=[r for r in rows if lo<=r['confidence']<(hi if hi<1 else 1.00001)]
            if subset:xs.append(np.mean([r['confidence'] for r in subset]));ys.append(np.mean([r['correct'] for r in subset]))
        plt.figure();plt.plot([0,1],[0,1],'--');plt.plot(xs,ys,'o-');plt.xlabel('Confidence');plt.ylabel('Observed correctness');plt.title('Reliability: '+label);plt.savefig(Path(a.output)/f'{label}_reliability.png',dpi=180,bbox_inches='tight');plt.close()
    if summaries:
        plt.figure()
        for label,tok,acc in summaries:plt.scatter(tok,acc,label=label)
        plt.xlabel('Mean measured token count (backend-specific)');plt.ylabel('Accuracy');plt.legend();plt.savefig(Path(a.output)/'accuracy_vs_tokens.png',dpi=180,bbox_inches='tight')
if __name__=='__main__':main()
