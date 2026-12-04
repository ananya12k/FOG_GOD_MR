import numpy as np, sys
from scipy.spatial.transform import Rotation as R
from common import SeqInput, read_tum
from evaluate import umeyama, key
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
seq=SeqInput.load("SmokeRoom_s2"); gt=seq.gt(); Ek=key(gt[:,0])
fig,ax=plt.subplots(1,3,figsize=(18,6))
for a,(m,f) in zip(ax,[("droid","results/SmokeRoom_s2/droid/run_01/trajectory_final.txt"),("orb","results/SmokeRoom_s2/orb/run_01/trajectory_final.txt")]):
    t,x,q=read_tum(__import__("pathlib").Path(f)); d={k:(xx,qq) for k,xx,qq in zip(key(t),x,q)}
    idx=[i for i,k in enumerate(Ek) if k in d]; est=np.stack([d[Ek[i]][0] for i in idx]); c,Rm,tt=umeyama(est,gt[idx,1:4])
    al=(c*(Rm@est.T)).T+tt
    a.plot(gt[:,1],gt[:,2],'k',lw=1,label='GT'); a.scatter(al[:,0],al[:,1],s=1,c=gt[idx,0]-gt[0,0],cmap='viridis'); a.set_title(f"{m} sim3 scale={c:.2f}"); a.axis('equal')
    # convention test on 10s windows: relative rotation consistency
    for conv in ["Twc","Tcw"]:
        errs=[]
        for i in range(0,len(idx)-130,25):
            j=i+120; gi,gj=idx[i],idx[j]
            Rg=R.from_quat(gt[gi,4:8]).inv()*R.from_quat(gt[gj,4:8])
            qi,qj=R.from_quat(d[Ek[gi]][1]),R.from_quat(d[Ek[gj]][1])
            Re=qi.inv()*qj if conv=="Twc" else qi*qj.inv()
            errs.append(np.degrees((Rg.inv()*Re).magnitude()))
        print(m,conv,"median rel-rot err deg",np.median(errs))
    # per-segment scale over time
    seg=np.array_split(np.arange(len(idx)),8)
    print(m,"local scales",[round(umeyama(est[s],gt[np.array(idx)[s],1:4])[0],2) for s in seg if len(s)>10])
plt.savefig("traj.png",dpi=70)
