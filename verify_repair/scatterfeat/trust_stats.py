import torch, cv2, numpy as np, json, glob, sys
sys.path.insert(0,"/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from model import ScatterPoint
from common import SeqInput
ONNX="/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
run=sys.argv[1]; a=json.load(open(f"runs/{run}/args.json"))
net=ScatterPoint(ONNX,use_stem=not a["no_stem"],use_film=not a["no_film"],use_rel=not a["no_rel"],use_sin=a.get("sin",False)).cuda().eval()
net.load_state_dict(torch.load(f"runs/{run}/last.pt"))
def stats(paths):
    res=[]
    for p in paths:
        g=cv2.imread(p,0); g=cv2.resize(g,(480,int(480*g.shape[0]/g.shape[1])),interpolation=cv2.INTER_AREA)
        x=torch.from_numpy(g).float().div(255)[None,None].cuda()
        with torch.no_grad():
            d=net.dense(x); kp,_,_=net.extract(x,rel_power=0)[0]
            H,W=x.shape[-2:]; gr=(kp+0.5)/torch.tensor([W,H],device="cuda")*2-1
            r=torch.nn.functional.grid_sample(d["rel"],gr[None,None],align_corners=False)[0,0,0].cpu().numpy()
        res.append((len(r),(r>=0.3).sum(),(r>=0.5).sum(),np.median(r)))
    r=np.array(res); return dict(n_kp=np.median(r[:,0]),n_ge03=np.median(r[:,1]),n_ge05=np.median(r[:,2]),p10_ge05=np.percentile(r[:,2],10),med_trust=np.median(r[:,3]))
pool=sorted(glob.glob("data/train_pool/*[0-9].png"))[::60]
s=SeqInput.load("SmokeRoom_s1"); lab=s.labels()
from evaluate import visibility_classes
cls=visibility_classes(lab,s.meta["fps"]); src=lab.source_index.values
tr=[s.images[i] for i in range(len(src)) if src[i]>=7200 and cls[i]==2][::10]
trs=[s.images[i] for i in range(len(src)) if src[i]>=7200 and cls[i]==1][::5]
trc=[s.images[i] for i in range(len(src)) if src[i]>=7200 and cls[i]==0][::30]
for name,ps in [("train-pool clear (other seqs)",pool),("SmokeRoom train-fold clear",trc),("train-fold haze",trs),("train-fold dense",tr)]:
    print(name, len(ps), {k:round(float(v),3) for k,v in stats(ps).items()})
