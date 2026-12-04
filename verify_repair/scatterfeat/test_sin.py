import torch, cv2, numpy as np, sys
from model import ScatterInvariantNorm
sys.path.insert(0,".")
from eval_pairs import scatter_invariant_norm
g=cv2.imread("/scratch/hanvitha/SLAM_Benchmark/fair_benchmark/inputs/SmokeRoom_images/007600.png",0)
a=scatter_invariant_norm(g).astype(np.float32)/255
b=ScatterInvariantNorm()(torch.from_numpy(g).float().div(255)[None,None])[0,0].numpy()
print("max diff torch vs numpy SIN", np.abs(a-b).max(), "mean", np.abs(a-b).mean())
