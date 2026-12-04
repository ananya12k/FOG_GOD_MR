import sys, cv2, numpy as np, torch
sys.path.insert(0,"/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput
from eval_pairs import Learned, pose
from scipy.spatial.transform import Rotation as R
seq=SeqInput.load("SmokeRoom_s1"); gt=seq.gt(); c=seq.calib
K=np.array([[c["fx"],0,c["cx"]],[0,c["fy"],c["cy"]],[0,0,1]]); Ki=np.linalg.inv(K)
src=np.array([int(p.split("/")[-1][:6]) for p in seq.images])
m=Learned("superpoint",pre=sys.argv[1] if len(sys.argv)>1 and sys.argv[1]!="raw" else None)
rows=[]
for s in [3100,4500,5600,8600]:
    i=int(np.searchsorted(src,s)); j=i+10
    a,b=cv2.imread(seq.images[i]),cv2.imread(seq.images[j])
    p0,p1=m.match(a,b)
    T=np.linalg.inv(pose(gt[j]))@pose(gt[i]); Rm,t=T[:3,:3],T[:3,3]
    tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]); F=Ki.T@tx@Rm@Ki
    h0=np.c_[p0,np.ones(len(p0))]; h1=np.c_[p1,np.ones(len(p1))]
    l=(F@h0.T).T; d=np.abs((h1*l).sum(1))/np.linalg.norm(l[:,:2],axis=1)
    vis=np.hstack([a,b]).copy()
    for q0,q1,e in zip(p0,p1,d):
        col=(0,255,0) if e<2 else (0,0,255)
        cv2.line(vis,tuple(q0.astype(int)),tuple((q1+[a.shape[1],0]).astype(int)),col,1)
    cv2.putText(vis,f"{s}: {len(d)} matches, {np.mean(d<2)*100:.0f}% within 2px of GT epipolar line",(5,22),0,0.6,(0,255,255),2)
    rows.append(cv2.resize(vis,(960,294))); print(s, len(d), round(float(np.mean(d<2)),2), round(float(np.mean(d<4)),2), flush=True)
cv2.imwrite("matches_clear.jpg",np.vstack(rows))
