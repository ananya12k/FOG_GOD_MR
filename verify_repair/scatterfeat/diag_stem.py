import torch, random, numpy as np, json
from train import Pool
from fog import synth_scattering
from model import ScatterPoint
ONNX="/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
torch.manual_seed(1); random.seed(1)
net=ScatterPoint(ONNX).cuda().eval(); net.load_state_dict(torch.load("runs/scatterpoint_v2/last.pt"))
ds=Pool("data/train_pool"); J,D=zip(*[ds[0] for _ in range(16)]); J=torch.stack(J).cuda(); D=torch.stack(D).cuda()
with torch.no_grad():
    I,t,A,g,o=synth_scattering(J,D); d=net.dense(I)
    print("t err",(d["t"]-t).abs().mean().item()," t mean gt",t.mean().item()," pred",d["t"].mean().item())
    print("log g err",(d["g"].log()-g.clamp(min=.02).log()).abs().mean().item(), " gt logg range",g.clamp(min=.02).log().min().item(),g.log().max().item())
    print("o err",(d["o"]-o).abs().mean().item()," o gt range",o.min().item(),o.max().item(), "o abs mean", o.abs().mean().item())
    print("J recon err (Jhat vs J, where t>0.2)",((d["j"]-J).abs()[t>0.2]).mean().item(), " vs I-J",((I-J).abs()[t>0.2]).mean().item())
