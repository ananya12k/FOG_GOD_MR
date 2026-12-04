import torch, cv2
from model import ScatterPoint
ONNX="/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
plain=ScatterPoint(ONNX,use_stem=False,use_film=False,use_rel=False).cuda().eval(); plain.load_state_dict(torch.load("runs/ablate_plain_ft/last.pt"))
v3=ScatterPoint(ONNX,stem_version=3).cuda().eval()
own=v3.state_dict()
for k,v in torch.load("runs/ablate_plain_ft/last.pt").items():
    if k=="sp.conv1a.weight": own[k].zero_(); own[k][:, :1]=v
    elif k in own and own[k].shape==v.shape: own[k].copy_(v)
v3.load_state_dict(own)
g=cv2.imread("/scratch/hanvitha/SLAM_Benchmark/fair_benchmark/inputs/SmokeRoom_images/007600.png",0)
x=torch.from_numpy(g).float().div(255)[None,None].cuda()
with torch.no_grad(): a=plain.dense(x); b=v3.dense(x)
print("logits diff",(a["logits"]-b["logits"]).abs().max().item(),"desc diff",(a["desc"]-b["desc"]).abs().max().item())
