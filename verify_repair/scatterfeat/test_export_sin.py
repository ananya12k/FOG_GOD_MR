import onnxruntime as ort, numpy as np, cv2, torch
from model import ScatterPoint
ONNX="/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
img=cv2.resize(cv2.imread("/scratch/hanvitha/SLAM_Benchmark/fair_benchmark/inputs/SmokeRoom_images/007600.png",0),(480,294),interpolation=cv2.INTER_AREA).astype(np.float32)[None,None]/255
o=ort.InferenceSession("exports/sp_sin_294x480/onnxmodel/superpoint.onnx",providers=["CPUExecutionProvider"]).run(None,{"image":img})
r=ort.InferenceSession(ONNX,providers=["CPUExecutionProvider"]).run(None,{"image":img})
net=ScatterPoint(ONNX,use_stem=False,use_film=False,use_rel=False,use_sin=True).eval()
kp,sc,de=net.extract(torch.from_numpy(img))[0]
print("onnx SP+SIN kp",o[0].shape[1]," torch SP+SIN kp",len(kp)," raw SuperPoint kp",r[0].shape[1])
