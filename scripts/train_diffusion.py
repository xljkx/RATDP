"""
Train the RATDP truncated diffusion policy.

Usage:
    python scripts/train_diffusion.py
    python scripts/train_diffusion.py --config configs/default.yaml --device cuda
    python scripts/train_diffusion.py --epochs 100 --batch_size 32

Expects demo data to be pre-generated via:
    python scripts/generate_demo_data.py
"""
import os
import sys
import time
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

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion_policy import TruncatedDiffusionPolicy
from datasets.ratdp_dataset import RATDPDataset
from utils.normalization import ActionNormalizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train RATDP diffusion policy")
    parser.add_argument('--config', type=str,
                        default=str(project_root / 'configs' / 'default.yaml'))
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cpu, cuda, or auto')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--regenerate_data', action='store_true',
                        help='Regenerate synthetic demo data before training')
    return parser.parse_args()


def get_device(device_str):
    if device_str == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_str)


def ensure_demo_data(cfg, regenerate=False):
    """Generate demo data if missing, or force regenerate when requested."""
    data_dir = project_root / cfg['data']['demo']['save_dir']

    def split_exists(split_name):
        split_dir = data_dir / split_name
        split_file = data_dir / f'{split_name}.npz'
        if split_file.exists():
            return True
        if split_dir.exists():
            return any(split_dir.glob('*.npz'))
        return False

    train_exists = split_exists('train')
    val_exists = split_exists('val')
    stats_exists = (data_dir / 'action_stats.npz').exists()
    missing = []
    if not train_exists:
        missing.append(str(data_dir / 'train'))
    if not val_exists:
        missing.append(str(data_dir / 'val'))
    if not stats_exists:
        missing.append(str(data_dir / 'action_stats.npz'))

    if regenerate or missing:
        if missing:
            print(f"Demo data missing: {[str(p) for p in missing]}")
        print("Preparing synthetic demo data...")
        cmd = [sys.executable, str(project_root / 'scripts' / 'generate_demo_data.py')]
        subprocess.run(cmd, check=True, cwd=str(project_root))

    train_exists = split_exists('train')
    val_exists = split_exists('val')
    stats_exists = (data_dir / 'action_stats.npz').exists()
    if not (train_exists and val_exists and stats_exists):
        raise FileNotFoundError(f"Required data files are still missing under {data_dir}")


def resolve_split_path(data_dir, split):
    dir_path = data_dir / split
    file_path = data_dir / f"{split}.npz"
    if dir_path.exists():
        return str(dir_path)
    if file_path.exists():
        return str(file_path)
    raise FileNotFoundError(f"Could not find split '{split}' in {data_dir}")


def validate(model, val_loader, device):
    """Run validation and return average loss + action error metrics."""
    model.eval()
    total_loss = 0.0
    total_residual_norm = 0.0
    total_action_error = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            # Compute loss
            loss, info = model.compute_loss(batch)
            total_loss += loss.item()
            total_residual_norm += info['residual_norm']

            # Also compute inference action error (a_refined vs a_gt)
            a_refined = model.inference_from_batch(batch)
            action_error = (a_refined - batch['a_gt']).norm(dim=1).mean().item()
            total_action_error += action_error

            num_batches += 1

    model.train()

    if num_batches == 0:
        return {'val_loss': 0, 'val_action_error': 0, 'val_residual_norm': 0}

    return {
        'val_loss': total_loss / num_batches,
        'val_action_error': total_action_error / num_batches,
        'val_residual_norm': total_residual_norm / num_batches,
    }


def train(cfg, args):
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Override config with command-line args
    train_cfg = cfg['training']
    if args.epochs is not None:
        train_cfg['num_epochs'] = args.epochs
    if args.batch_size is not None:
        train_cfg['batch_size'] = args.batch_size
    if args.lr is not None:
        train_cfg['lr'] = args.lr

    # Seed
    torch.manual_seed(train_cfg['seed'])
    np.random.seed(train_cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg['seed'])

    # -------------------------------------------------------------------
    #  Data
    # -------------------------------------------------------------------
    data_dir = project_root / cfg['data']['demo']['save_dir']
    ensure_demo_data(cfg, regenerate=args.regenerate_data)

    # Load action normalization stats
    stats_path = data_dir / 'action_stats.npz'
    assert stats_path.exists(), (
        f"Action stats not found at {stats_path}. "
        "Run `python scripts/generate_demo_data.py` first."
    )
    stats = np.load(str(stats_path))
    normalizer = ActionNormalizer(mean=stats['mean'], std=stats['std'])

    # Datasets
    train_path = resolve_split_path(data_dir, 'train')
    val_path = resolve_split_path(data_dir, 'val')
    train_ds = RATDPDataset(train_path, action_normalizer=normalizer)
    val_ds = RATDPDataset(val_path, action_normalizer=normalizer)

    num_workers = max(0, int(train_cfg['num_workers']))
    drop_last = len(train_ds) >= train_cfg['batch_size']

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg['batch_size'],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg['batch_size'],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
    )

    print(f"Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"Val:   {len(val_ds)} samples, {len(val_loader)} batches")

    # -------------------------------------------------------------------
    #  Model
    # -------------------------------------------------------------------
    model = TruncatedDiffusionPolicy(cfg).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    # -------------------------------------------------------------------
    #  Optimizer & Scheduler
    # -------------------------------------------------------------------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg['lr'],
        weight_decay=train_cfg['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg['num_epochs'],
        eta_min=train_cfg['lr'] * 0.01,
    )

    # -------------------------------------------------------------------
    #  Resume from checkpoint
    # -------------------------------------------------------------------
    start_epoch = 0
    best_val_loss = float('inf')
    ckpt_dir = project_root / 'checkpoints'
    ckpt_dir.mkdir(exist_ok=True)

    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        print(f"Resumed at epoch {start_epoch}, best_val_loss={best_val_loss:.6f}")

    # -------------------------------------------------------------------
    #  Training Loop
    # -------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Starting training")
    print("=" * 60)

    log_interval = train_cfg['log_interval']
    val_interval = train_cfg['val_interval']
    save_interval = train_cfg['save_interval']
    grad_clip = train_cfg['grad_clip']

    for epoch in range(start_epoch, train_cfg['num_epochs']):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward
            loss, info = model.compute_loss(batch)

            # Backward
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            epoch_loss += loss.item()

            # Log
            if (step + 1) % log_interval == 0:
                avg_loss = epoch_loss / (step + 1)
                print(f"  Epoch {epoch:3d} | Step {step + 1:4d}/{len(train_loader)} | "
                      f"loss={info['loss']:.6f} | avg_loss={avg_loss:.6f} | "
                      f"res_norm={info['residual_norm']:.4f}")

        # Epoch summary
        epoch_avg_loss = epoch_loss / len(train_loader)
        epoch_time = time.time() - epoch_start
        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:3d} | avg_loss={epoch_avg_loss:.6f} | "
              f"lr={lr:.2e} | time={epoch_time:.1f}s")

        # --- Validation ---
        if (epoch + 1) % val_interval == 0:
            val_metrics = validate(model, val_loader, device)
            print(f"  [VAL] loss={val_metrics['val_loss']:.6f} | "
                  f"action_err={val_metrics['val_action_error']:.6f} | "
                  f"residual_norm={val_metrics['val_residual_norm']:.4f}")

            # Save best model
            if val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
                save_checkpoint(model, optimizer, scheduler, normalizer,
                                epoch, best_val_loss, ckpt_dir / 'best.pt')
                print(f"  ★ New best model saved (val_loss={best_val_loss:.6f})")

        # --- Periodic save ---
        if (epoch + 1) % save_interval == 0:
            save_checkpoint(model, optimizer, scheduler, normalizer,
                            epoch, best_val_loss,
                            ckpt_dir / f'epoch_{epoch:04d}.pt')

    # Save final model
    save_checkpoint(model, optimizer, scheduler, normalizer,
                    train_cfg['num_epochs'] - 1, best_val_loss,
                    ckpt_dir / 'final.pt')
    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to {ckpt_dir}/")


def save_checkpoint(model, optimizer, scheduler, normalizer, epoch,
                    best_val_loss, path):
    """Save training checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
        'normalizer': normalizer.state_dict(),
    }, str(path))


def main():
    args = parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    train(cfg, args)


if __name__ == "__main__":
    main()
