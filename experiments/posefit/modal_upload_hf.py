"""Upload PoseFit YOLO-seg weights directly from Modal volume `rc-workspace` to a public HF repo.

Usage:
  modal run experiments/posefit/modal_upload_hf.py --src /track_b_rgb_perception/models/yolo11n-seg_img960_mr4/best.pt --dst-name rgb_seg_best.pt
"""
from __future__ import annotations

import os
from pathlib import Path
import modal

app = modal.App("rc-posefit-hf-upload")
vol = modal.Volume.from_name("rc-workspace", create_if_missing=False)
img = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
HF_SECRET = modal.Secret.from_name("huggingface")


@app.function(image=img, volumes={"/vol": vol}, secrets=[HF_SECRET], timeout=300)
def upload_weights(
    src: str = "/track_b_rgb_perception/models/yolo11n-seg_img960_mr4/best.pt",
    repo_name: str = "realitycheck-posefit-weights",
    dst_name: str = "rgb_seg_best.pt",
    check_only: bool = False,
) -> dict:
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi()
    who = api.whoami()
    user = who["name"]
    repo_id = repo_name if "/" in repo_name else f"{user}/{repo_name}"

    v2_dir = Path("/vol/track_b_rgb_perception/models_v2")
    v2_files = sorted(str(p.relative_to("/vol")) for p in v2_dir.rglob("*.pt")) if v2_dir.exists() else []

    if check_only:
        return {"user": user, "repo_id": repo_id, "v2_files": v2_files}

    src_path = Path("/vol") / src.lstrip("/")
    if not src_path.is_file():
        raise FileNotFoundError(f"Weights not found on rc-workspace: {src_path}")

    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    info = api.upload_file(
        path_or_fileobj=str(src_path),
        path_in_repo=dst_name,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload PoseFit weights ({dst_name} from {src})",
    )
    return {
        "user": user,
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "dst_name": dst_name,
        "size_mb": round(src_path.stat().st_size / 1e6, 2),
        "commit_url": str(info),
        "v2_files": v2_files,
    }


@app.local_entrypoint()
def main(
    src: str = "/track_b_rgb_perception/models/yolo11n-seg_img960_mr4/best.pt",
    repo_name: str = "realitycheck-posefit-weights",
    dst_name: str = "rgb_seg_best.pt",
    check_only: bool = False,
):
    res = upload_weights.remote(src=src, repo_name=repo_name, dst_name=dst_name, check_only=check_only)
    print(res)
