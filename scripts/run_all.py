"""
Cross-platform one-click pipeline for RATDP.

Steps:
  1) Generate demo data
  2) Train diffusion model
  3) Evaluate model
"""
import argparse
import subprocess
import sys
import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run(cmd):
    print(f"\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def has_pkg(name):
    return importlib.util.find_spec(name) is not None


def parse_args():
    parser = argparse.ArgumentParser(description="Run RATDP full pipeline")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--device", type=str, default="auto", help="cpu | cuda | auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--regenerate_data", action="store_true",
                        help="Regenerate demo data before training")
    parser.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / "checkpoints" / "best.pt"))
    return parser.parse_args()


def main():
    args = parse_args()

    missing = []
    if not has_pkg("torch"):
        missing.append("torch")
    if not has_pkg("yaml"):
        missing.append("pyyaml")
    if missing:
        print(f"[ERROR] Missing required packages for full pipeline: {missing}")
        print("Install dependencies first: pip install -r requirements.txt")
        sys.exit(1)

    print("=" * 64)
    print("RATDP Full Pipeline")
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 64)

    # Step 1: Data
    data_cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "generate_demo_data.py")]
    if args.regenerate_data:
        run(data_cmd)
    else:
        # Training script can auto-generate if data is missing.
        print("\n[INFO] Data generation will be skipped unless training detects missing files.")

    # Step 2: Train
    train_cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "train_diffusion.py"),
        "--config", args.config,
        "--device", args.device,
    ]
    if args.epochs is not None:
        train_cmd.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        train_cmd.extend(["--batch_size", str(args.batch_size)])
    if args.lr is not None:
        train_cmd.extend(["--lr", str(args.lr)])
    if args.regenerate_data:
        train_cmd.append("--regenerate_data")
    run(train_cmd)

    # Step 3: Eval
    eval_cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--config", args.config,
        "--device", args.device,
        "--checkpoint", args.checkpoint,
    ]
    run(eval_cmd)

    print("\n" + "=" * 64)
    print("Pipeline complete.")
    print("=" * 64)


if __name__ == "__main__":
    main()
