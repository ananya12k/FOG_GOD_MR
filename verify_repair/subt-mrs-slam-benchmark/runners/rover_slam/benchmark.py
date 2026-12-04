#!/usr/bin/env python3
"""Reproducible Rover-SLAM monocular benchmark for the three SubT-MRS sequences."""
from __future__ import annotations
import argparse, csv, json, math, os, platform, re, shutil, statistics, subprocess, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HARNESS_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ROVER_SLAM_ROOT", HARNESS_ROOT / "third_party" / "Rover-SLAM")).resolve()
DATA_ROOT = Path(os.environ.get("SUBT_MRS_DATA_ROOT", HARNESS_ROOT / "data")).resolve()
RESULTS = Path(os.environ.get("BENCHMARK_RESULTS_ROOT", HARNESS_ROOT / "results")) / "ROVER_SLAM_Results"
SEQUENCES = (
    "Multi_Floor", "Long_Corridor", "BlockLiDAR", "BlockVisual",
    "SmokeRoom", "OutdoorNight", "FlashLight", "Endofworld",
)

@dataclass
class Dataset:
    name: str; image_dir: Path; timestamp_file: Path; images: list[Path]; timestamps: np.ndarray
    width: int; height: int; fps: float; camera_model: str; intrinsics: dict; extrinsics: dict
    ground_truth: Optional[Path]
    archive_image_count: int = 0
    timing_note: Optional[str] = None

def natural_key(path: Path):
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 10**20, path.name)

def load_yaml(path: Path) -> dict:
    text = path.read_text()
    text = re.sub(r"^%YAML[^\n]*\n", "", text)
    return yaml.safe_load(text) or {}

def normalize_timestamps(values: np.ndarray) -> tuple[np.ndarray, str]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values): raise ValueError("empty timestamp file")
    magnitude = float(np.median(np.abs(values)))
    if magnitude > 1e15: return values * 1e-9, "nanoseconds"
    if magnitude > 1e12: return values * 1e-6, "microseconds"
    if magnitude > 1e9 and len(values)>1 and np.median(np.diff(values)) > 1e3: return values * 1e-3, "milliseconds"
    return values, "seconds"

def png_size(path: Path) -> tuple[int,int]:
    with path.open("rb") as handle:
        header=handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n": raise ValueError(f"unsupported/non-PNG image: {path}")
    return int.from_bytes(header[16:20],"big"), int.from_bytes(header[20:24],"big")

def discover(name: str, gt_override: Optional[Path]=None) -> Dataset:
    if name not in SEQUENCES: raise ValueError(f"unknown sequence {name}")
    base=DATA_ROOT/name
    expected="image_lcam_front" if name=="Endofworld" else "cam_0"
    candidates=[p.parent for p in (base/"data").rglob("timestamps.txt") if p.parent.name==expected]
    if len(candidates)!=1: raise FileNotFoundError(f"{name}: expected exactly one {expected}/timestamps.txt, found {len(candidates)}")
    image_dir=candidates[0]; timestamp_file=image_dir/"timestamps.txt"
    images=sorted([*image_dir.glob("*.png"),*image_dir.glob("*.jpg"),*image_dir.glob("*.jpeg")],key=natural_key)
    raw=np.loadtxt(timestamp_file,ndmin=1); timestamps,unit=normalize_timestamps(raw)
    archive_image_count=len(images); timing_note=None
    if len(images)!=len(timestamps):
        if name=="BlockLiDAR" and len(images)>len(timestamps):
            timing_note=(f"official archive has {len(images)} PNG entries but {len(timestamps)} "
                         "timestamps; benchmark uses the complete timestamp-aligned prefix")
            images=images[:len(timestamps)]
        else:
            raise ValueError(f"{name}: {len(images)} images but {len(timestamps)} timestamps")
    if np.any(np.diff(timestamps)<=0): raise ValueError(f"{name}: timestamps are not strictly increasing")
    width,height=png_size(images[0])
    if any(png_size(p)!=(width,height) for p in (images[0],images[len(images)//2],images[-1])):
        raise ValueError(f"{name}: inconsistent sampled image dimensions")
    intr=load_yaml(base/"calibration"/"intrinsics.yaml"); extr=load_yaml(base/"calibration"/"extrinsics.yaml")
    rgb=intr.get("rgb_camera",{}); declared=(int(rgb.get("image_width",-1)),int(rgb.get("image_height",-1)))
    if declared!=(width,height): raise ValueError(f"{name}: images are {width}x{height}, calibration says {declared}")
    model=str(rgb.get("model_type","PINHOLE")).upper()
    if model not in {"PINHOLE","MEI"}: raise ValueError(f"{name}: unsupported camera model {model}")
    gt=gt_override
    if gt is None:
        # Select only independently usable trajectory files. Archives, plots,
        # raw IMU and FlashLight integrated odometry are not ground truth.
        files=[p for p in (base/"ground_truth").rglob("*") if p.is_file()]
        priority=("trajectory_imu.csv", "trajectory_camera.txt", "ground_truth_path.csv")
        gt=next((p for wanted in priority for p in files if p.name==wanted), None)
    fps=float(1/np.median(np.diff(timestamps)))
    dataset=Dataset(name,image_dir,timestamp_file,images,timestamps,width,height,fps,model,rgb,extr,gt,archive_image_count,timing_note)
    dataset.timestamp_unit=unit
    return dataset

def write_settings(dataset: Dataset, path: Path):
    scale=min(1.0,480.0/max(dataset.width,dataset.height))
    new_width=int(round(dataset.width*scale)); new_height=int(round(dataset.height*scale))
    p=dataset.intrinsics.get("projection_parameters",{}); d=dataset.intrinsics.get("distortion_parameters",{})
    mei=dataset.camera_model=="MEI"
    if mei:
        fx=fy=320.0; cx=dataset.width/2; cy=dataset.height/2
        k1=k2=p1=p2=k3=0.0
    else:
        fx=float(p.get("fx",p.get("gamma1"))); fy=float(p.get("fy",p.get("gamma2")))
        cx=float(p.get("cx",p.get("u0"))); cy=float(p.get("cy",p.get("v0")))
        k1=float(d.get("k1",0)); k2=float(d.get("k2",0)); p1=float(d.get("p1",0)); p2=float(d.get("p2",0)); k3=float(d.get("k3",0))
    lines=["%YAML:1.0",'File.version: "1.0"','Camera.type: "PinHole"',f"Camera1.fx: {fx}",f"Camera1.fy: {fy}",f"Camera1.cx: {cx}",f"Camera1.cy: {cy}",f"Camera1.k1: {k1}",f"Camera1.k2: {k2}",f"Camera1.p1: {p1}",f"Camera1.p2: {p2}",f"Camera1.k3: {k3}",f"Camera.fps: {int(round(dataset.fps))}","Camera.RGB: 1",f"Camera.width: {dataset.width}",f"Camera.height: {dataset.height}",f"Camera.newWidth: {new_width}",f"Camera.newHeight: {new_height}","loopClosing: 1","ORBextractor.nFeatures: 1000","ORBextractor.scaleFactor: 1.2","ORBextractor.nLevels: 1","ORBextractor.iniThFAST: 20","ORBextractor.minThFAST: 7",f"Benchmark.RectifyMEI: {1 if mei else 0}",f"Benchmark.SourceWidth: {dataset.width}",f"Benchmark.SourceHeight: {dataset.height}"]
    if mei:
        m=dataset.intrinsics["mirror_parameters"]
        lines += [f"Benchmark.MEI.xi: {m['xi']}",f"Benchmark.MEI.k1: {d.get('k1',0)}",f"Benchmark.MEI.k2: {d.get('k2',0)}",f"Benchmark.MEI.p1: {d.get('p1',0)}",f"Benchmark.MEI.p2: {d.get('p2',0)}",f"Benchmark.MEI.gamma1: {p['gamma1']}",f"Benchmark.MEI.gamma2: {p['gamma2']}",f"Benchmark.MEI.u0: {p['u0']}",f"Benchmark.MEI.v0: {p['v0']}"]
    lines += ["Viewer.KeyFrameSize: 0.05","Viewer.KeyFrameLineWidth: 1.0","Viewer.GraphLineWidth: 0.9","Viewer.PointSize: 2.0","Viewer.CameraSize: 0.08","Viewer.CameraLineWidth: 3.0","Viewer.ViewpointX: 0.0","Viewer.ViewpointY: -0.7","Viewer.ViewpointZ: -1.8","Viewer.ViewpointF: 500.0",""]
    path.write_text("\n".join(lines))

def inspect_all(output: Optional[Path]=None):
    report={}
    for name in SEQUENCES:
        ds=discover(name)
        report[name]={"image_directory":str(ds.image_dir),"timestamp_file":str(ds.timestamp_file),"frame_count":len(ds.images),"resolution":[ds.width,ds.height],"fps":ds.fps,"duration_s":float(ds.timestamps[-1]-ds.timestamps[0]),"timestamp_source_unit":ds.timestamp_unit,"camera_model":ds.camera_model,"ground_truth":str(ds.ground_truth) if ds.ground_truth else None,"calibration":ds.intrinsics,"extrinsics":ds.extrinsics,"validation":"ok"}
    text=json.dumps(report,indent=2)
    if output: output.write_text(text+"\n")
    print(text)
    return report

def load_trajectory(path: Path):
    if not path.exists() or path.stat().st_size==0: return np.empty(0),np.empty((0,3)),np.empty((0,4))
    rows=[]
    with path.open() as handle:
        for line in handle:
            line=line.strip()
            if not line or line.startswith("#"): continue
            try: values=[float(x) for x in line.split()]
            except ValueError: continue
            if len(values)>=8: rows.append(values[:8])
    if not rows: return np.empty(0),np.empty((0,3)),np.empty((0,4))
    data=np.asarray(rows,float)
    ts,_=normalize_timestamps(data[:,0]); return ts,data[:,1:4],data[:,4:8]

def parse_ground_truth(path: Path, gt_frame: str, extrinsics: dict):
    rows=[]
    with path.open() as handle:
        for line in handle:
            line=line.strip()
            if not line or line.startswith("#") or line.startswith("%"): continue
            try: values=[float(x) for x in re.split(r"[,\s]+",line) if x]
            except ValueError: continue
            if len(values)>=8: rows.append(values[:8])
            elif len(values) in (12,13,16,17):
                offset=1 if len(values) in (13,17) else 0; stamp=values[0] if offset else len(rows)
                flat=values[offset:]
                matrix=np.eye(4); matrix[:3,:4]=np.asarray(flat[:12]).reshape(3,4)
                q=Rotation.from_matrix(matrix[:3,:3]).as_quat(); rows.append([stamp,*matrix[:3,3],*q])
    if not rows: raise ValueError(f"no supported poses in ground truth {path}; supported: TUM timestamp tx ty tz qx qy qz qw or 3x4 matrix")
    array=np.asarray(rows); ts,_=normalize_timestamps(array[:,0]); xyz=array[:,1:4]; quat=array[:,4:8]
    if gt_frame=="imu":
        node=extrinsics.get("rgb_camera_to_imu")
        if not node or len(node.get("data",[]))!=16: raise ValueError("IMU-frame ground truth requested but rgb_camera_to_imu is missing/malformed")
        Tic=np.asarray(node["data"],float).reshape(4,4)
        for i in range(len(xyz)):
            Twi=np.eye(4); Twi[:3,:3]=Rotation.from_quat(quat[i]).as_matrix(); Twi[:3,3]=xyz[i]
            Twc=Twi@Tic; xyz[i]=Twc[:3,3]; quat[i]=Rotation.from_matrix(Twc[:3,:3]).as_quat()
    return ts,xyz,quat

def associate(a: np.ndarray,b: np.ndarray,max_difference: float):
    pairs=[]; j=0
    for i,t in enumerate(a):
        while j+1<len(b) and abs(b[j+1]-t)<abs(b[j]-t): j+=1
        if j<len(b) and abs(b[j]-t)<=max_difference: pairs.append((i,j))
    # enforce one-to-one nearest matches
    best={}
    for i,j in pairs:
        error=abs(a[i]-b[j])
        if j not in best or error<best[j][0]: best[j]=(error,i)
    return np.array(sorted((i,j) for j,(_,i) in best.items()),dtype=int).reshape(-1,2)

def umeyama(source,target):
    if len(source)<3: raise ValueError("at least three associated poses are required for Sim(3)")
    mx=source.mean(0); my=target.mean(0); x=source-mx; y=target-my
    covariance=y.T@x/len(x); u,singular,vt=np.linalg.svd(covariance); sign=np.ones(3)
    if np.linalg.det(u)*np.linalg.det(vt)<0: sign[-1]=-1
    rotation=u@np.diag(sign)@vt; variance=np.sum(x*x)/len(x)
    scale=float(np.dot(singular,sign)/variance); translation=my-scale*rotation@mx
    return scale,rotation,translation

def transform_poses(xyz,quat,scale,rotation,translation):
    out_xyz=(scale*(rotation@xyz.T)).T+translation
    out_rot=Rotation.from_matrix(rotation)*Rotation.from_quat(quat)
    return out_xyz,out_rot.as_quat()

def pose_matrix(xyz,quat):
    matrices=np.repeat(np.eye(4)[None],len(xyz),axis=0); matrices[:,:3,:3]=Rotation.from_quat(quat).as_matrix(); matrices[:,:3,3]=xyz; return matrices

def describe(values):
    values=np.asarray(values,float)
    if not len(values): return None
    return {"rmse":float(np.sqrt(np.mean(values**2))),"mean":float(np.mean(values)),"median":float(np.median(values)),"std":float(np.std(values)),"p95":float(np.percentile(values,95))}

def frame_segments(run: Path):
    mapping={}
    with (run/"frame_stats.csv").open() as handle:
        reader=csv.DictReader(handle); segment=-1; previous=None
        for row in reader:
            idx=int(row["frame_index"]); ok=row["tracking_succeeded"] in ("1","True","true")
            if ok and (previous is None or idx!=previous+1): segment+=1
            if ok: mapping[round(float(row["timestamp_s"]),6)]=(idx,segment)
            previous=idx if ok else None
    return mapping

def evaluate(run: Path, dataset: Dataset, gt_frame="camera", association_tolerance=0.03):
    trajectory_path=run/"trajectory_final.txt"
    if not trajectory_path.exists(): trajectory_path=run/"trajectory_online.txt"
    pred_t,pred_xyz,pred_q=load_trajectory(trajectory_path)
    robustness=robustness_metrics(run)
    metrics={"schema_version":1,"sequence":dataset.name,"trajectory":{"available":False,"reason":None,"ground_truth_file":str(dataset.ground_truth) if dataset.ground_truth else None,"ground_truth_frame":gt_frame},"tracking":robustness,"feature":feature_metrics(run),"mapping":mapping_metrics(run),"definitions":{"pose_optimizer_candidates":"correspondences admitted to final visual Optimizer::PoseOptimization call; not RANSAC","map_point_frame_lifetime":"current frame id - map point first frame id + 1; age, not guaranteed consecutive visibility","map_point_observations":"keyframe observation count","unavailable_csv_fields":"empty fields; JSON uses null"}}
    metrics["trajectory"]["source_file"]=str(trajectory_path)
    try: run_metadata=json.loads((run/"run_metadata.json").read_text())
    except Exception: run_metadata={}
    metrics["run_status"]=run_metadata.get("status","completed")
    metrics["partial_run"]=bool(run_metadata.get("partial_run",False))
    metrics["planned_frames"]=run_metadata.get("planned_frames",robustness["input_frames"])
    if dataset.ground_truth is None:
        metrics["trajectory"]["reason"]="ground_truth directory and sequence archive contain no trajectory file"
        write_metrics_and_plots(run,metrics,None); return metrics
    gt_t,gt_xyz,gt_q=parse_ground_truth(dataset.ground_truth,gt_frame,dataset.extrinsics)
    pairs=associate(pred_t,gt_t,association_tolerance)
    if len(pairs)<3:
        metrics["trajectory"]["reason"]=f"only {len(pairs)} pose associations within {association_tolerance}s"
        write_metrics_and_plots(run,metrics,None); return metrics
    pi,gi=pairs.T; scale,rot,trans=umeyama(pred_xyz[pi],gt_xyz[gi]); aligned_xyz,aligned_q=transform_poses(pred_xyz,pred_q,scale,rot,trans)
    errors=np.linalg.norm(aligned_xyz[pi]-gt_xyz[gi],axis=1)
    segments=frame_segments(run); segment_ids=[]
    for timestamp in pred_t[pi]: segment_ids.append(segments.get(round(float(timestamp),6),(None,-1))[1])
    segment_ids=np.asarray(segment_ids)
    Ep=pose_matrix(aligned_xyz[pi],aligned_q[pi]); Gp=pose_matrix(gt_xyz[gi],gt_q[gi])
    trans_errors=[]; rot_errors=[]; rpe_times=[]
    for k in range(len(pairs)-1):
        if segment_ids[k]<0 or segment_ids[k]!=segment_ids[k+1]: continue
        delta=np.linalg.inv(Gp[k])@Gp[k+1]; estimate=np.linalg.inv(Ep[k])@Ep[k+1]; residual=np.linalg.inv(delta)@estimate
        trans_errors.append(np.linalg.norm(residual[:3,3])); rot_errors.append(np.degrees(Rotation.from_matrix(residual[:3,:3]).magnitude())); rpe_times.append(pred_t[pi[k+1]])
    fixed_t=[]; fixed_r=[]; fixed_time=[]
    for k in range(len(pairs)):
        candidates=np.where((pred_t[pi]-pred_t[pi[k]]>=0.95)&(pred_t[pi]-pred_t[pi[k]]<=1.05)&(segment_ids==segment_ids[k]))[0]
        if not len(candidates): continue
        j=int(candidates[0]); delta=np.linalg.inv(Gp[k])@Gp[j]; estimate=np.linalg.inv(Ep[k])@Ep[j]; residual=np.linalg.inv(delta)@estimate
        fixed_t.append(np.linalg.norm(residual[:3,3])); fixed_r.append(np.degrees(Rotation.from_matrix(residual[:3,:3]).magnitude())); fixed_time.append(pred_t[pi[j]])
    path_length=float(np.linalg.norm(np.diff(gt_xyz[gi],axis=0),axis=1).sum())
    endpoint=np.linalg.inv(Gp[0])@Gp[-1]; endpoint_est=np.linalg.inv(Ep[0])@Ep[-1]; endpoint_error=np.linalg.inv(endpoint)@endpoint_est
    trajectory={"available":True,"ground_truth_file":str(dataset.ground_truth),"ground_truth_frame":gt_frame,"associated_poses":len(pairs),"coverage":float(len(pairs)/np.count_nonzero((gt_t>=pred_t.min()-association_tolerance)&(gt_t<=pred_t.max()+association_tolerance))),"alignment":{"type":"Sim(3)","scale":scale,"rotation":rot.tolist(),"translation_m":trans.tolist()},"ate_m":describe(errors),"rpe_consecutive_translation_m":describe(trans_errors),"rpe_consecutive_rotation_deg":describe(rot_errors),"rpe_1s_translation_m":describe(fixed_t),"rpe_1s_rotation_deg":describe(fixed_r),"path_length_m":path_length,"translational_drift_percent":float(100*np.linalg.norm(endpoint_error[:3,3])/path_length) if path_length>0 else None,"rotational_drift_deg_per_m":float(np.degrees(Rotation.from_matrix(endpoint_error[:3,:3]).magnitude())/path_length) if path_length>0 else None,"distance_rpe_10m":None,"reason":None}
    if path_length>=20:
        dt=[]; dr=[]
        cumulative=np.r_[0,np.cumsum(np.linalg.norm(np.diff(gt_xyz[gi],axis=0),axis=1))]
        for k in range(len(cumulative)):
            candidates=np.where((cumulative-cumulative[k]>=9.5)&(cumulative-cumulative[k]<=10.5)&(segment_ids==segment_ids[k]))[0]
            if len(candidates):
                j=int(candidates[0]); residual=np.linalg.inv(np.linalg.inv(Gp[k])@Gp[j])@(np.linalg.inv(Ep[k])@Ep[j]); dt.append(np.linalg.norm(residual[:3,3])); dr.append(np.degrees(Rotation.from_matrix(residual[:3,:3]).magnitude()))
        if dt: trajectory["distance_rpe_10m"]={"translation_m":describe(dt),"rotation_deg":describe(dr)}
        else: trajectory["distance_rpe_10m"]={"available":False,"reason":"no 10m pair lies within a continuous tracked segment"}
    else: trajectory["distance_rpe_10m"]={"available":False,"reason":"associated ground-truth path is shorter than 20m"}
    metrics["trajectory"]=trajectory
    metrics["trajectory"]["source_file"]=str(trajectory_path)
    plot_data={"pred_t":pred_t,"aligned_xyz":aligned_xyz,"gt_t":gt_t,"gt_xyz":gt_xyz,"error_t":pred_t[pi],"ate":errors,"rpe_t":np.asarray(rpe_times),"rpe":np.asarray(trans_errors)}
    write_metrics_and_plots(run,metrics,plot_data); return metrics

def numeric_column(path,name):
    values=[]
    if not path.exists(): return np.asarray(values)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            try:
                value=float(row[name]);
                if math.isfinite(value) and value>=0: values.append(value)
            except (ValueError,TypeError,KeyError): pass
    return np.asarray(values)

def robustness_metrics(run):
    rows=[r for r in csv.DictReader((run/"frame_stats.csv").open()) if all(r.get(k) not in (None,"") for k in ("tracking_succeeded","timestamp_s","processing_ms"))]
    ok=np.array([r["tracking_succeeded"] in ("1","true","True") for r in rows]); timestamps=np.array([float(r["timestamp_s"]) for r in rows]); runtime=np.array([float(r["processing_ms"]) for r in rows])
    first=int(np.argmax(ok)) if np.any(ok) else None; episodes=0; recoveries=0; lengths=[]; start=None
    for i,value in enumerate(ok):
        if value and start is None: start=i; recoveries += int(i>0)
        if not value and start is not None: lengths.append((start,i-1)); start=None; episodes+=int(i>first if first is not None else False)
    if start is not None: lengths.append((start,len(ok)-1))
    longest=max(lengths,key=lambda x:x[1]-x[0],default=None)
    states=[r["tracking_state_name"] for r in rows]
    return {"input_frames":len(rows),"tracked_frames":int(ok.sum()),"lost_or_untracked_frames":int((~ok).sum()),"tracking_success_rate":float(ok.mean()) if len(ok) else 0,"initialization_delay_frames":first,"initialization_delay_s":float(timestamps[first]-timestamps[0]) if first is not None else None,"tracking_loss_episodes":episodes,"recoveries":recoveries,"longest_continuous_segment_frames":longest[1]-longest[0]+1 if longest else 0,"longest_continuous_segment_s":float(timestamps[longest[1]]-timestamps[longest[0]]) if longest else 0,"map_resets_or_new_maps":max(0,int(numeric_column(run/"mapping_stats.csv","atlas_maps").max(initial=0))-1),"runtime_ms_mean":float(runtime.mean()) if len(runtime) else None,"runtime_ms_median":float(np.median(runtime)) if len(runtime) else None,"processing_fps":float(1000/runtime.mean()) if len(runtime) and runtime.mean()>0 else None,"state_counts":{s:states.count(s) for s in sorted(set(states))}}

def feature_metrics(run):
    return {"mean_orb_features":mean_or_none(numeric_column(run/"feature_stats.csv","detected_orb_keypoints")),"mean_inlier_ratio":mean_or_none(numeric_column(run/"feature_stats.csv","pose_optimizer_inlier_ratio")),"mean_reprojection_error_px":mean_or_none(numeric_column(run/"feature_stats.csv","reprojection_mean_px")),"mean_map_point_frame_lifetime":mean_or_none(numeric_column(run/"feature_stats.csv","map_point_frame_lifetime_mean")),"descriptor_distance_mean":None,"descriptor_distance_reason":"not exposed at a single comparable matching stage without invasive ORBmatcher changes"}

def mapping_metrics(run):
    k=numeric_column(run/"mapping_stats.csv","active_keyframes"); p=numeric_column(run/"mapping_stats.csv","valid_map_points")
    return {"final_active_keyframes":int(k[-1]) if len(k) else 0,"final_valid_map_points":int(p[-1]) if len(p) else 0,"map_points_created":None,"map_points_culled":None,"local_ba_count":None,"local_ba_runtime_ms":None,"loop_closure_count":None,"reason":"these asynchronous event counters are not exposed by this ORB-SLAM3 revision; map big-change events are logged without mislabeling them as loop closures"}

def mean_or_none(values): return float(values.mean()) if len(values) else None

def plot_csv(run,path,xcol,series,title,ylabel,output):
    rows=list(csv.DictReader((run/path).open())); x=[]; ys=[[] for _ in series]
    for row in rows:
        try: xv=float(row[xcol])
        except: continue
        x.append(xv)
        for vals,(column,_) in zip(ys,series):
            try: vals.append(float(row[column]))
            except: vals.append(np.nan)
    plt.figure(figsize=(10,3.8));
    for vals,(_,label) in zip(ys,series): plt.plot(x,vals,label=label,linewidth=.9)
    if len(series)>1:
        plt.legend()
    plt.xlabel("timestamp (s)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(run/output,dpi=150)
    plt.close()

def write_metrics_and_plots(run,metrics,trajectory):
    method="Rover-SLAM"
    try: method=json.loads((run/"run_metadata.json").read_text()).get("method",method)
    except Exception: pass
    (run/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    if trajectory:
        fig=plt.figure(figsize=(7,6)); ax=fig.add_subplot(111,projection="3d"); ax.plot(*trajectory["gt_xyz"].T,label="ground truth"); ax.plot(*trajectory["aligned_xyz"].T,label=f"{method} (Sim3 aligned)"); ax.legend(); ax.set_title("Predicted vs ground-truth trajectory"); fig.tight_layout(); fig.savefig(run/"trajectory_3d.png",dpi=150); plt.close(fig)
        plt.figure(figsize=(10,3.8)); plt.plot(trajectory["error_t"],trajectory["ate"]); plt.xlabel("timestamp (s)"); plt.ylabel("ATE (m)"); plt.tight_layout(); plt.savefig(run/"ate_vs_time.png",dpi=150); plt.close()
        plt.figure(figsize=(10,3.8)); plt.plot(trajectory["rpe_t"],trajectory["rpe"]); plt.xlabel("timestamp (s)"); plt.ylabel("RPE translation (m)"); plt.tight_layout(); plt.savefig(run/"rpe_vs_time.png",dpi=150); plt.close()
    else:
        for name,title in [("trajectory_3d.png","Trajectory unavailable"),("ate_vs_time.png","ATE unavailable"),("rpe_vs_time.png","RPE unavailable")]:
            plt.figure(figsize=(7,3)); plt.text(.5,.5,metrics["trajectory"].get("reason","unavailable"),ha="center",wrap=True); plt.axis("off"); plt.title(title); plt.tight_layout(); plt.savefig(run/name,dpi=150); plt.close()
    plot_csv(run,"feature_stats.csv","timestamp_s",[("detected_orb_keypoints","detected SuperPoint")],"SuperPoint features","count","superpoint_features_vs_time.png")
    plot_csv(run,"feature_stats.csv","timestamp_s",[("pose_optimizer_candidates","pose candidates"),("pose_optimizer_accepted","accepted")],"Pose-optimization correspondences","count","matches_vs_time.png")
    plot_csv(run,"feature_stats.csv","timestamp_s",[("pose_optimizer_inlier_ratio","inlier ratio")],"Pose-optimization inlier ratio","ratio","inlier_ratio_vs_time.png")
    plot_csv(run,"frame_stats.csv","timestamp_s",[("tracking_state","state")],"Tracking-state timeline","state","tracking_state_timeline.png")
    plot_csv(run,"feature_stats.csv","timestamp_s",[("reprojection_mean_px","mean")],"Accepted-correspondence reprojection error","pixels","reprojection_vs_time.png")
    plot_csv(run,"mapping_stats.csv","timestamp_s",[("valid_map_points","map points")],"Valid map points","count","map_points_vs_time.png")
    plot_csv(run,"frame_stats.csv","timestamp_s",[("processing_ms","tracking runtime")],"Tracking runtime","milliseconds","runtime_vs_time.png")

def next_run_dir(sequence,overwrite=False,run_index=None):
    base=RESULTS/sequence; base.mkdir(parents=True,exist_ok=True)
    if run_index is not None: target=base/f"run_{run_index:02d}"
    else:
        existing=[int(p.name.split("_")[-1]) for p in base.glob("run_[0-9][0-9]")]; target=base/f"run_{max(existing,default=0)+1:02d}"
    if target.exists():
        if not overwrite: raise FileExistsError(f"result exists: {target}; use --overwrite")
        shutil.rmtree(target)
    target.mkdir(parents=True); return target

def provenance():
    def command(args):
        try:return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
        except:return None
    return {"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"rover_slam_commit":command(["git","-C",str(ROOT),"rev-parse","HEAD"]),"git_diff_stat":command(["git","-C",str(ROOT),"diff","--stat"]),"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scipy":__import__("scipy").__version__,"matplotlib":matplotlib.__version__}

def run_once(name,args,run_index):
    gt_frame=args.gt_frame or ("imu" if name in ("Multi_Floor","SmokeRoom","Long_Corridor") else "camera")
    gt=Path(args.ground_truth) if args.ground_truth else None; dataset=discover(name,gt)
    run=next_run_dir(name,args.overwrite,run_index)
    write_settings(dataset,run/"config.yaml")
    start=args.start_frame; end=len(dataset.images)-1 if args.end_frame is None else min(args.end_frame,len(dataset.images)-1)
    selected=list(range(start,end+1))
    if args.max_frames is not None: selected=selected[:args.max_frames]
    with (run/"manifest.csv").open("w") as handle:
        for i in selected: handle.write(f"{dataset.timestamps[i]:.12f},{dataset.images[i]}\n")
    metadata={"method":"Rover-SLAM","feature_extractor":"SuperPoint ONNX","matcher":"LightGlue ONNX","sequence":name,"dataset":asdict(dataset)|{"image_dir":str(dataset.image_dir),"timestamp_file":str(dataset.timestamp_file),"images":f"{len(dataset.images)} paths omitted","timestamps":f"{len(dataset.timestamps)} values omitted","ground_truth":str(dataset.ground_truth) if dataset.ground_truth else None},"playback":args.playback,"start_frame":start,"end_frame":end,"max_frames":args.max_frames,"ground_truth_frame":gt_frame,"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"provenance":provenance()}
    (run/"run_metadata.json").write_text(json.dumps(metadata,indent=2,default=str)+"\n")
    command=[str(ROOT/"Examples/Benchmark/rover_slam_benchmark"),"--vocabulary",str(ROOT/"Vocabulary/voc_binary_tartan_8u_6.yml.gz"),"--settings",str(run/"config.yaml"),"--manifest",str(run/"manifest.csv"),"--output",str(run),"--playback",args.playback,"--start-frame","0"]
    if args.max_frames is not None: command += ["--max-frames",str(args.max_frames)]
    environment=os.environ.copy()
    local_libraries=[str(DATA_ROOT/"deps/opencv-3.4.9/lib"),str(DATA_ROOT/"deps/onnxruntime/onnxruntime-linux-x64-gpu-1.16.3/lib"),"/home2/hanvitha.mukkamala/miniconda3/envs/genhand/lib/python3.10/site-packages/nvidia/cublas/lib","/home2/hanvitha.mukkamala/miniconda3/envs/genhand/lib/python3.10/site-packages/nvidia/cuda_runtime/lib","/home2/hanvitha.mukkamala/miniconda3/envs/genhand/lib/python3.10/site-packages/nvidia/cudnn/lib","/home2/hanvitha.mukkamala/miniconda3/envs/smai/lib/python3.11/site-packages/nvidia/cufft/lib",str(DATA_ROOT/"deps/install/lib"),str(DATA_ROOT/"deps/install/lib64")]
    environment["LD_LIBRARY_PATH"]=":".join(local_libraries+[environment.get("LD_LIBRARY_PATH","")]).rstrip(":")
    wall_start=time.perf_counter()
    with (run/"console.log").open("w") as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=environment,cwd=ROOT)
    metadata["wall_seconds"]=time.perf_counter()-wall_start
    metadata["finished_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    (run/"run_metadata.json").write_text(json.dumps(metadata,indent=2,default=str)+"\n")
    if result.returncode: raise RuntimeError(f"Rover-SLAM failed ({result.returncode}); see {run/'console.log'}")
    evaluate(run,dataset,gt_frame,args.association_tolerance)
    return run

def summarize(sequences):
    records=[]
    for sequence in sequences:
        runs=[]
        for run in sorted((RESULTS/sequence).glob("run_*")):
            path=run/"metrics.json"
            if path.exists(): runs.append((run,json.loads(path.read_text())))
        summary={"sequence":sequence,"runs":[],"aggregate":{}}
        keys={"ate_rmse_m":lambda m:m["trajectory"].get("ate_m",{}).get("rmse") if m["trajectory"].get("available") else None,"rpe_translation_rmse_m":lambda m:(m["trajectory"].get("rpe_consecutive_translation_m") or {}).get("rmse"),"rpe_rotation_rmse_deg":lambda m:(m["trajectory"].get("rpe_consecutive_rotation_deg") or {}).get("rmse"),"tracking_success_rate":lambda m:m["tracking"].get("tracking_success_rate"),"tracking_failures":lambda m:m["tracking"].get("lost_or_untracked_frames"),"mean_orb_features":lambda m:m["feature"].get("mean_orb_features"),"mean_inlier_ratio":lambda m:m["feature"].get("mean_inlier_ratio"),"mean_reprojection_px":lambda m:m["feature"].get("mean_reprojection_error_px"),"mean_track_lifetime":lambda m:m["feature"].get("mean_map_point_frame_lifetime"),"runtime_fps":lambda m:m["tracking"].get("processing_fps")}
        for run,m in runs: summary["runs"].append({"run":run.name,"status":m.get("run_status","completed"),"partial_run":bool(m.get("partial_run",False)),"processed_frames":m["tracking"].get("input_frames"),"planned_frames":m.get("planned_frames",m["tracking"].get("input_frames")),**{k:f(m) for k,f in keys.items()}})
        for key in keys:
            vals=[row[key] for row in summary["runs"] if row[key] is not None and not row.get("partial_run",False)]
            summary["aggregate"][key]={"mean":float(np.mean(vals)),"std":float(np.std(vals)),"individual":vals} if vals else {"mean":None,"std":None,"individual":[]}
        (RESULTS/sequence/"summary.json").write_text(json.dumps(summary,indent=2)+"\n"); records.append(summary)
    columns=["sequence",*next(iter(records))["aggregate"].keys()] if records else ["sequence"]
    with (RESULTS/"comparison.csv").open("w",newline="") as handle:
        writer=csv.writer(handle); writer.writerow(columns)
        for record in records: writer.writerow([record["sequence"],*[record["aggregate"][k]["mean"] for k in columns[1:]]])
    return records

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("inspect")
    run=sub.add_parser("run"); run.add_argument("--sequence",choices=[*SEQUENCES,"all"],default="all"); run.add_argument("--runs",type=int,default=1); run.add_argument("--start-frame",type=int,default=0); run.add_argument("--end-frame",type=int); run.add_argument("--max-frames",type=int); run.add_argument("--playback",choices=["offline","paced"],default="offline"); run.add_argument("--ground-truth"); run.add_argument("--gt-frame",choices=["camera","imu"]); run.add_argument("--association-tolerance",type=float,default=.03); run.add_argument("--overwrite",action="store_true")
    ev=sub.add_parser("evaluate"); ev.add_argument("run_dir",type=Path); ev.add_argument("--sequence",choices=SEQUENCES,required=True); ev.add_argument("--ground-truth"); ev.add_argument("--gt-frame",choices=["camera","imu"]); ev.add_argument("--association-tolerance",type=float,default=.03)
    sub.add_parser("summarize")
    args=parser.parse_args(argv)
    if args.command=="inspect": inspect_all(RESULTS/"dataset_inspection.json" if RESULTS.exists() else None); return
    if args.command=="evaluate":
        ds=discover(args.sequence,Path(args.ground_truth) if args.ground_truth else None); evaluate(args.run_dir,ds,args.gt_frame or ("imu" if args.sequence in ("Multi_Floor","SmokeRoom","Long_Corridor") else "camera"),args.association_tolerance); return
    if args.command=="summarize": summarize(SEQUENCES); return
    names=SEQUENCES if args.sequence=="all" else (args.sequence,)
    for name in names:
        if args.overwrite:
            first_index=1
        else:
            existing=[int(p.name.split("_")[-1]) for p in (RESULTS/name).glob("run_[0-9][0-9]")]
            first_index=max(existing,default=0)+1
        for offset in range(args.runs): print(run_once(name,args,first_index+offset))
    summarize(names)
if __name__=="__main__": main()
