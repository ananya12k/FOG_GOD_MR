import torch,cv2,numpy as np,sys
sys.path.insert(0,"/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from model import ScatterPoint
ONNX="/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
net=ScatterPoint(ONNX).cuda().eval(); net.load_state_dict(torch.load("runs/scatterpoint_v2/last.pt"))
base=ScatterPoint(ONNX).cuda().eval()
rows=[]
for i in [5600,6600,6900,7300,7600,7850]:
    g=cv2.imread(f"/scratch/hanvitha/SLAM_Benchmark/fair_benchmark/inputs/SmokeRoom_images/{i:06d}.png",0)
    x=torch.from_numpy(g).float().div(255)[None,None].cuda()
    with torch.no_grad():
        d=net.dense(x); kp,sc,_=net.extract(x,max_kp=1024)[0]; kb,_,_=base.extract(x,max_kp=1024,rel_power=0)[0]
    t=(d["t"][0,0].cpu().numpy()*255).astype(np.uint8); j=(d["j"][0,0].clamp(0,1).cpu().numpy()*255).astype(np.uint8)
    rel=cv2.resize((d["rel"][0,0].cpu().numpy()*255).astype(np.uint8),(g.shape[1],g.shape[0]),interpolation=cv2.INTER_NEAREST)
    a=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR); b=a.copy()
    for p in kb.cpu().numpy().astype(int): cv2.circle(a,tuple(p),2,(0,255,0),-1)
    for p in kp.cpu().numpy().astype(int): cv2.circle(b,tuple(p),2,(0,0,255),-1)
    cv2.putText(a,f"{i} SP n={len(kb)}",(5,20),0,0.6,(0,255,255),2); cv2.putText(b,f"ours n={len(kp)}",(5,20),0,0.6,(0,255,255),2)
    row=[a,b]+[cv2.cvtColor(z,cv2.COLOR_GRAY2BGR) for z in (j,t,rel)]
    rows.append(np.hstack([cv2.resize(r,(320,196)) for r in row]))
cv2.imwrite("real.jpg",np.vstack(rows))
