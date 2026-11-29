"""Train lightweight YOLO11-seg models for Track B RGB perception on Modal GPU.

Usage:
  modal volume put rc-workspace /tmp/rgb_yolo_ds.tar /track_b_rgb_perception/rgb_yolo_ds.tar
  modal run experiments/posefit/train_rgb_modal.py --models yolo11n-seg,yolo11s-seg --epochs 60
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

GPU = os.environ.get("RC_GPU", "L40S")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "ultralytics>=8.3.0", "numpy")
)
vol = modal.Volume.from_name("rc-workspace", create_if_missing=True)
app = modal.App("rc-track-b-rgb-seg", image=image)


@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=3600, cpu=8, memory=32768)
def train_one(model_name: str, epochs: int, imgsz: int, mask_ratio: int = 4, tag: str = "") -> dict:
    import subprocess
    import time

    from ultralytics import YOLO

    run_name = f"{model_name}_img{imgsz}_mr{mask_ratio}" + (f"_{tag}" if tag else "")
    work = Path("/tmp/work")
    work.mkdir(exist_ok=True)
    tar_path = "/vol/track_b_rgb_perception/rgb_yolo_ds.tar"
    subprocess.run(["tar", "-xf", tar_path, "-C", str(work)], check=True)
    root = work / "rgb_yolo_ds"
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            f"path: {root}" if line.startswith("path:") else line
            for line in yaml_path.read_text().splitlines()
        )
        + "\n"
    )

    t0 = time.time()
    m = YOLO(f"{model_name}.pt")
    m.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=32 if imgsz <= 640 else 16,
        workers=8,
        device=0,
        project="/tmp/runs",
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=False,
        mask_ratio=mask_ratio,
        # Tuned augmentations for tabletop perception: preserve geometry & scale variation
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.30,
        degrees=5.0,
        translate=0.10,
        scale=0.30,
        fliplr=0.5,
        mosaic=0.5,
        close_mosaic=12,
        overlap_mask=False,
    )
    train_s = time.time() - t0
    best = Path(f"/tmp/runs/{run_name}/weights/best.pt")
    out_dir = Path(f"/vol/track_b_rgb_perception/models/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "best.pt").write_bytes(best.read_bytes())
    vol.commit()

    tm = YOLO(str(best))
    res = tm.val(data=str(yaml_path), split="val", imgsz=imgsz, batch=32 if imgsz <= 640 else 16, device=0, plots=False, verbose=False)
    names = res.names
    per_class = {}
    for i, c in enumerate(res.seg.ap_class_index):
        per_class[names[int(c)]] = {
            "mask_mAP50": round(float(res.seg.ap50[i]), 3),
            "mask_mAP50_95": round(float(res.seg.ap[i]), 3),
        }
    return {
        "run_name": run_name,
        "model": model_name,
        "imgsz": imgsz,
        "mask_ratio": mask_ratio,
        "epochs": epochs,
        "train_minutes": round(train_s / 60, 1),
        "val_mask_mAP50": round(float(res.seg.map50), 3),
        "val_mask_mAP50_95": round(float(res.seg.map), 3),
        "val_box_mAP50": round(float(res.box.map50), 3),
        "weights_mb": round(best.stat().st_size / 1e6, 2),
        "volume_path": f"/track_b_rgb_perception/models/{run_name}/best.pt",
        "per_class": per_class,
    }


@app.local_entrypoint()
def main(models: str = "yolo11n-seg,yolo11s-seg", epochs: int = 60, imgsz: int = 640, mask_ratio: int = 4):
    names = [m.strip() for m in models.split(",") if m.strip()]
    for name, r in zip(
        names,
        train_one.map(names, kwargs={"epochs": epochs, "imgsz": imgsz, "mask_ratio": mask_ratio}, return_exceptions=True),
    ):
        if isinstance(r, Exception):
            print(f"{name}: FAILED {r!r}")
            continue
        print(json.dumps({k: v for k, v in r.items() if k != "per_class"}, indent=2))
        for c, v in r["per_class"].items():
            print(f"  {c:26s} mask_mAP50={v['mask_mAP50']:.3f}  mAP50-95={v['mask_mAP50_95']:.3f}")
