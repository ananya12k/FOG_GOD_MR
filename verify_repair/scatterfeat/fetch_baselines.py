from lightglue import LightGlue, ALIKED, DISK
for f in ["aliked", "disk"]:
    try:
        (ALIKED if f == "aliked" else DISK)(max_num_keypoints=1024); LightGlue(features=f); print(f, "ok", flush=True)
    except Exception as e:
        print(f, "FAILED", e, flush=True)
