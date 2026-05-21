"""
Evaluate a trained RATDP model.

Compares three methods:
  1. Rule-only (Phase A): just a_coarse from geometric rule
  2. RATDP (Phase A+B):   a_refined from truncated diffusion
  3. Oracle:              a_gt (upper bound)

Metrics:
  - Action MAE per dimension and overall
  - Action MSE
  - Success rate (error below threshold)

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint checkpoints/best.pt
    python scripts/evaluate.py --K 3   # override DDIM steps
"""
import os
import sys
import argparse
import subprocess
try:
    import yaml
except Exception:
    print("[ERROR] pyyaml is required. Install dependencies first: pip install -r requirements.txt")
    sys.exit(1)
import numpy as np
from pathlib import Path

try:
    import torch
    from torch.utils.data import DataLoader
except Exception:
    print("[ERROR] torch is required. Install dependencies first: pip install -r requirements.txt")
    sys.exit(1)

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion_policy import TruncatedDiffusionPolicy
from datasets.ratdp_dataset import RATDPDataset
from utils.normalization import ActionNormalizer


def resolve_split_path(data_dir, split):
    dir_path = data_dir / split
    file_path = data_dir / f"{split}.npz"
    if dir_path.exists():
        return str(dir_path)
    if file_path.exists():
        return str(file_path)
    raise FileNotFoundError(f"Could not find split '{split}' in {data_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RATDP")
    parser.add_argument('--config', type=str,
                        default=str(project_root / 'configs' / 'default.yaml'))
    parser.add_argument('--checkpoint', type=str,
                        default=str(project_root / 'checkpoints' / 'best.pt'))
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--K', type=int, default=None,
                        help='Override DDIM inference steps')
    parser.add_argument('--batch_size', type=int, default=64)
    return parser.parse_args()


def evaluate(cfg, args):
    device = torch.device('cuda' if args.device == 'auto' and
                          torch.cuda.is_available() else
                          args.device if args.device != 'auto' else 'cpu')
    print(f"Device: {device}")

    # Load checkpoint (fallback to final.pt if best.pt does not exist)
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        alt_ckpt = str(project_root / 'checkpoints' / 'final.pt')
        if os.path.exists(alt_ckpt):
            print(f"Checkpoint {ckpt_path} not found, fallback to {alt_ckpt}")
            ckpt_path = alt_ckpt
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f"Loaded checkpoint: {ckpt_path} (epoch {ckpt['epoch']})")

    # Load normalizer
    normalizer = ActionNormalizer()
    normalizer.load_state_dict(ckpt['normalizer'])

    # Dataset
    data_dir = project_root / cfg['data']['demo']['save_dir']
    val_dir = data_dir / 'val'
    val_file = data_dir / 'val.npz'
    val_exists = val_file.exists() or (val_dir.exists() and any(val_dir.glob('*.npz')))
    if not val_exists:
        print("Validation data not found, generating demo data first...")
        cmd = [sys.executable, str(project_root / 'scripts' / 'generate_demo_data.py')]
        subprocess.run(cmd, check=True, cwd=str(project_root))

    val_ds = RATDPDataset(resolve_split_path(data_dir, 'val'), action_normalizer=normalizer)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0)

    # Model
    model = TruncatedDiffusionPolicy(cfg).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    K = args.K if args.K is not None else cfg['diffusion']['K_inference']
    print(f"DDIM inference steps K = {K}")

    # Collect predictions
    all_a_coarse = []
    all_a_refined = []
    all_a_gt = []

    print("Running inference on validation set...")
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            a_refined = model.inference_from_batch(batch, K=K)

            all_a_coarse.append(batch['a_coarse'].cpu().numpy())
            all_a_refined.append(a_refined.cpu().numpy())
            all_a_gt.append(batch['a_gt'].cpu().numpy())

    all_a_coarse = np.concatenate(all_a_coarse, axis=0)   # [N, 5]
    all_a_refined = np.concatenate(all_a_refined, axis=0)  # [N, 5]
    all_a_gt = np.concatenate(all_a_gt, axis=0)            # [N, 5]

    N = all_a_gt.shape[0]
    print(f"Evaluated {N} samples")

    # ===================================================================
    #  Denormalize back to raw action space for interpretable metrics
    # ===================================================================
    a_coarse_raw = normalizer.denormalize(all_a_coarse)
    a_refined_raw = normalizer.denormalize(all_a_refined)
    a_gt_raw = normalizer.denormalize(all_a_gt)

    # ===================================================================
    #  Compute metrics
    # ===================================================================
    dim_names = ['Δx', 'Δy', 'ΔRz', 'ΔRx', 'Δz']

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    # --- Rule-only (a_coarse vs a_gt) ---
    err_rule = np.abs(a_coarse_raw - a_gt_raw)
    mse_rule = np.mean((a_coarse_raw - a_gt_raw) ** 2)
    mae_rule = np.mean(err_rule)

    print("\n--- Rule-Only (Phase A) ---")
    for i, name in enumerate(dim_names):
        print(f"  {name:4s}: MAE = {err_rule[:, i].mean():.6f}  "
              f"(std = {err_rule[:, i].std():.6f})")
    print(f"  Overall MAE: {mae_rule:.6f}")
    print(f"  Overall MSE: {mse_rule:.6f}")

    # --- RATDP (a_refined vs a_gt) ---
    err_ratdp = np.abs(a_refined_raw - a_gt_raw)
    mse_ratdp = np.mean((a_refined_raw - a_gt_raw) ** 2)
    mae_ratdp = np.mean(err_ratdp)

    print("\n--- RATDP (Phase A + B) ---")
    for i, name in enumerate(dim_names):
        print(f"  {name:4s}: MAE = {err_ratdp[:, i].mean():.6f}  "
              f"(std = {err_ratdp[:, i].std():.6f})")
    print(f"  Overall MAE: {mae_ratdp:.6f}")
    print(f"  Overall MSE: {mse_ratdp:.6f}")

    # --- Improvement ---
    print("\n--- Improvement ---")
    if mae_rule > 0:
        improvement = (mae_rule - mae_ratdp) / mae_rule * 100
        print(f"  MAE reduction: {improvement:.1f}%")
    print(f"  Rule MAE: {mae_rule:.6f}  →  RATDP MAE: {mae_ratdp:.6f}")

    # --- Success rate (norm of error below threshold) ---
    thresholds = [0.01, 0.02, 0.05, 0.1]
    norm_err_rule = np.linalg.norm(a_coarse_raw - a_gt_raw, axis=1)
    norm_err_ratdp = np.linalg.norm(a_refined_raw - a_gt_raw, axis=1)

    print("\n--- Success Rate (error norm < threshold) ---")
    print(f"  {'Threshold':<12s} {'Rule-Only':<12s} {'RATDP':<12s}")
    for th in thresholds:
        sr_rule = (norm_err_rule < th).mean() * 100
        sr_ratdp = (norm_err_ratdp < th).mean() * 100
        print(f"  {th:<12.3f} {sr_rule:<12.1f}% {sr_ratdp:<12.1f}%")

    # --- DDIM steps ablation (if desired) ---
    print("\n--- Norm error statistics ---")
    print(f"  Rule-only:  mean={norm_err_rule.mean():.6f}  "
          f"median={np.median(norm_err_rule):.6f}  max={norm_err_rule.max():.6f}")
    print(f"  RATDP:      mean={norm_err_ratdp.mean():.6f}  "
          f"median={np.median(norm_err_ratdp):.6f}  max={norm_err_ratdp.max():.6f}")

    print("\n" + "=" * 70)
    print("Evaluation complete.")


def main():
    args = parse_args()
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    evaluate(cfg, args)


if __name__ == "__main__":
    main()
