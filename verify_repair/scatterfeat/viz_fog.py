import torch,cv2,numpy as np,random
from train import Pool
from fog import synth_scattering
random.seed(3); torch.manual_seed(3)
ds=Pool("data/train_pool"); rows=[]
for r in range(4):
    J,D=ds[0]; J=J[None].cuda().repeat(4,1,1,1); D=D[None].cuda().repeat(4,1,1,1)
    I,t,A=synth_scattering(J,D,p_clear=0)
    row=[J[0,0]]+[I[i,0] for i in range(4)]+[t[0,0]]
    rows.append(np.hstack([(x.clamp(0,1).cpu().numpy()*255).astype(np.uint8) for x in row]))
cv2.imwrite("fog.jpg",np.vstack(rows))
