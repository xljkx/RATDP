"""
Lightweight smoke test for RATDP project without requiring training.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_demo_data():
    data_dir = PROJECT_ROOT / "data" / "demo"
    stats_npz = data_dir / "action_stats.npz"
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    train_npz = data_dir / "train.npz"
    val_npz = data_dir / "val.npz"

    train_ok = train_dir.exists() or train_npz.exists()
    val_ok = val_dir.exists() or val_npz.exists()
    if not (train_ok and val_ok and stats_npz.exists()):
        print("[WARN] Demo data is missing. Run: python scripts/generate_demo_data.py")
        return False

    if train_dir.exists():
        sample_files = sorted(train_dir.glob("*.npz"))
        assert len(sample_files) > 0
        sample = np.load(sample_files[0])
        assert sample["image"].shape[-1] == 3
        assert sample["keypoints"].shape == (8, 2)
        assert sample["confidences"].shape == (8,)
        assert sample["a_coarse"].shape == (5,)
        assert sample["a_gt"].shape == (5,)
        print(f"[OK] Folder-mode data check passed: {len(sample_files)} train samples")
    else:
        train = np.load(train_npz)
        assert train["images"].ndim == 4 and train["images"].shape[-1] == 3
        assert train["keypoints"].shape[1:] == (8, 2)
        assert train["confidences"].shape[1] == 8
        assert train["a_coarse"].shape[1] == 5
        assert train["a_gt"].shape[1] == 5
        print(f"[OK] File-mode data check passed: {train['images'].shape[0]} train samples")
    return True


def check_torch_stack():
    has_torch = importlib.util.find_spec("torch") is not None
    has_torchvision = importlib.util.find_spec("torchvision") is not None
    print(f"[INFO] torch installed: {has_torch}")
    print(f"[INFO] torchvision installed: {has_torchvision} (optional)")
    return has_torch


def main():
    ok_data = check_demo_data()
    ok_torch = check_torch_stack()
    if ok_data and ok_torch:
        print("[OK] Smoke test passed.")
    else:
        print("[INFO] Smoke test finished with warnings.")


if __name__ == "__main__":
    main()
