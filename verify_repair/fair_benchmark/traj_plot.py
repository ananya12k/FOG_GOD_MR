import numpy as np, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import SeqInput, read_tum, RESULTS
from evaluate import umeyama, key, visibility_classes
seq=SeqInput.load("SmokeRoom_s2"); gt=seq.gt(); Ek=key(gt[:,0]); cls=visibility_classes(seq.labels(),seq.meta["fps"])
ms=sys.argv[1:]
fig,ax=plt.subplots(1,len(ms),figsize=(5*len(ms),5))
for a,m in zip(ax,ms):
    t,x,q=read_tum(RESULTS/"SmokeRoom_s2"/m/"run_01/trajectory_final.txt"); d=dict(zip(key(t),x))
    idx=[i for i,k in enumerate(Ek) if k in d]; est=np.stack([d[Ek[i]] for i in idx])
    # align on PRE-smoke part only, to show what happens later
    pre=[n for n,i in enumerate(idx) if gt[i,0]-gt[0,0]<140]
    c,R,tt=umeyama(est[pre],gt[np.array(idx)[pre],1:4]); al=(c*(R@est.T)).T+tt
    a.plot(gt[:,1],gt[:,2],'k',lw=1); sc=a.scatter(al[:,0],al[:,1],s=2,c=gt[idx,0]-gt[0,0],cmap='turbo',vmin=0,vmax=280)
    a.set_title(f"{m} (aligned on t<140s)"); a.axis('equal'); a.set_xlim(-35,8); a.set_ylim(-5,20)
plt.colorbar(sc,ax=ax,label="time (s)"); plt.savefig("traj2.png",dpi=70)
