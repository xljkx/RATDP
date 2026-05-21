# RATDP — Robot-Assisted Truncated Diffusion Policy

A two-stage visual-servo framework for **peg-in-hole assembly** on UR robots:

- **Phase A — Geometric coarse alignment**: A YOLOv11-Pose model detects 4 keypoints on each of the *peg* and *hole*, and a hand-crafted geometric rule produces a coarse 6-DOF velocity command.
- **Phase B — Truncated diffusion refinement**: A truncated DDIM policy (T_trunc = 50) takes the coarse action as an anchor and refines it into the final fine-tuned command using ZED RGB + robot pose + force-torque history.

The geometric coarse-alignment branch is intentionally simple and interpretable; the learned diffusion branch only has to learn the *residual* between the rule and the expert demonstration, which is much easier than learning the full mapping from scratch.

---

## Repository layout

```
RATDP/
├── scripts/
│   ├── json2tst_ratdp.py            # LabelMe JSON → YOLO TXT (dual-class peg/hole)
│   ├── train_ratdp_loss.py          # YOLOv11-Pose + custom parallel-edge geometric loss
│   ├── live_inference.py            # Webcam visualisation of the pose model
│   ├── simulate_coarse_align.py     # ZED + 5-DOF rule-only simulator
│   ├── geo_rule.py                  # GeometricRuleRobust (cross-product Rx, contact-face X/Y)
│   ├── ur_visual_servo.py           # ZED + UR RTDE speedL closed-loop (rule only)
│   ├── data_collector.py            # Joystick teleop + RTDE + ZED episode recorder
│   ├── collect_all_modalities.py    # Extended recorder incl. F/T
│   ├── clean_old_data.py            # Back-fill missing 'force' field in old npz
│   ├── generate_demo_data.py        # Synthetic peg/hole episodes for smoke tests
│   ├── dataset.py                   # RATDPDataset + ActionNormalizer
│   ├── train_ratdp.py               # RATDP_Network + TruncatedDiffusion training
│   ├── train_diffusion.py           # Baseline diffusion training (no rule anchor)
│   ├── deploy_ratdp.py              # RATDP_Deployer (MaxAbs unnorm + temporal deque)
│   ├── run_model.py                 # End-to-end online: YOLO → rule → diffusion → UR
│   ├── evaluate.py                  # Rule-only vs RATDP vs Oracle comparison
│   ├── smoke_test.py                # Quick sanity check
│   ├── run_all.py / .sh / .ps1      # One-click demo pipeline
└── README.md
```

---

## Keypoint convention (critical!)

For **both** the peg and the hole, the 4 keypoints must be ordered:

```
   0 ────── 1     (top edge — direction p1→p2)
   │        │
   │        │
   3 ────── 2     (bottom edge — direction p4→p3, kept parallel to top)
```

The geometric loss in `train_ratdp_loss.py` enforces that the top edge (`p2 − p1`) and bottom edge (`p3 − p4`) stay parallel (cosine similarity → 1). LabelMe point labels for the peg are `p1_s, p2_s, p3_s, p4_s` (or with `_occ` suffix if occluded); for the hole they are `p1_h ... p4_h`.

---

## Pipeline

### 1. Label data and convert

Label your collected images in LabelMe (4 points + 1 rectangle per object, two classes: `peg`, `hole`). Then:

```bash
python scripts/json2tst_ratdp.py
```

Edit `JSON_DIR` / `TXT_DIR` at the top of the file. `_occ` suffix marks occluded keypoints (visibility = 1 instead of 2).

### 2. Train the pose model with parallel-edge loss

```bash
python scripts/train_ratdp_loss.py
```

This subclasses Ultralytics' `v8PoseLoss` and adds a small (`gain = 0.05`) parallelism term per class. Output goes to `Training_Results/ratdp_dual_class_parallel_loss/`.

### 3. Test the pose model live

```bash
python scripts/live_inference.py          # USB webcam
python scripts/simulate_coarse_align.py   # ZED + rule simulator
```

### 4. Collect expert demonstrations

```bash
python scripts/data_collector.py            # joystick + ZED + RTDE
python scripts/collect_all_modalities.py    # adds F/T channel
```

Each episode is saved as `dataset_cleaned/episode_XXXX/{images/, data.npz}`.

### 5. Train the truncated diffusion policy

```bash
python scripts/train_ratdp.py
```

Uses `RATDP_Network` (ResNet image encoder + state MLP + diffusion U-Net head) and `TruncatedDiffusion(T_trunc=50)`. The action target is the *residual* over the geometric anchor, normalised by MaxAbs.

### 6. Deploy online

```bash
python scripts/run_model.py
```

This wires together YOLO pose → `GeometricRuleRobust` (coarse) → `RATDP_Deployer` (residual refinement) → `rtde_control.speedL`.

### 7. Evaluate

```bash
python scripts/evaluate.py
```

Reports per-dimension MAE and success rate for three baselines: Rule-only, RATDP, Oracle.

---

## Hardware / software stack

| Component | Used for |
|-----------|----------|
| Stereolabs ZED 2  | RGB + depth (uses `pyzed.sl`) |
| Universal Robots arm (172.16.0.4)  | `rtde_control.speedL`, `rtde_receive` |
| NVIDIA GPU (CUDA) | YOLOv11-Pose training + diffusion training |
| Ultralytics 8.x | Pose head + custom loss subclass |
| PyTorch ≥ 2.0 | Diffusion policy |
| OpenCV / pygame | Visualisation + joystick |

Python packages: `ultralytics`, `torch`, `torchvision`, `opencv-python`, `numpy`, `pyzed-python-api`, `ur_rtde`, `pygame`, `tqdm`, `tensorboard`, `pyyaml`, `matplotlib`.

---

## Design notes

- **Why dual-class (peg + hole) instead of one 8-keypoint object?** It lets either object be detected independently when the other is partially occluded by the gripper or workpiece, which is the failure mode of the single-object formulation.
- **Why the bottom-edge midpoint for X/Y error in `ur_visual_servo.py`?** The contact face is the most physically meaningful reference and the least affected by gripper occlusion. `simulate_coarse_align.py` uses the centroid for completeness.
- **Why the 2D cross-product for Rx?** It gives a signed angular error directly proportional to `sin(θ)`, avoiding the sign ambiguities of `arctan2(s) − arctan2(h)` near ±π.
- **Why `ur_ry = 0.0` is forced?** Pitch estimation is the most sensitive to keypoint jitter from occlusion. Locking it out yields stable closed-loop behaviour at the cost of one DOF that the human operator handles separately.
- **Why truncate the diffusion to T = 50?** Real-time control needs ~20 Hz; truncated DDIM with the geometric anchor as initialisation gives sub-30 ms inference on a single GPU while preserving multi-modal behaviour.

---

## License

This research code is released as-is for academic use. If you use it in a paper, please cite the corresponding RATDP work.
