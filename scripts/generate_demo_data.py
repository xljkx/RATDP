"""
Generate synthetic demo data for RATDP training and evaluation.

Creates realistic-ish peg-in-hole scenarios:
  - A "shaft" rectangle and a "hole" rectangle on a background
  - 8 keypoints (4 shaft corners + 4 hole corners)
  - Geometric rule computes a_coarse from keypoints
  - a_gt = a_coarse + small learned correction (simulated)
  - Confidence values with realistic noise
  - Robot poses

This is meant to create structurally correct data so the full pipeline
can be tested end-to-end. Replace with real data for actual experiments.
"""
import os
import sys
import numpy as np
from pathlib import Path

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.geometric_rule import GeometricRule


def generate_rectangle_points(cx, cy, w, h, angle_deg):
    """
    Generate 4 corner points of a rotated rectangle.
    Returns: [4, 2] array, ordered: top-left, top-right, bottom-right, bottom-left
    """
    angle = np.radians(angle_deg)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    # Half-size offsets (relative to center)
    corners_local = np.array([
        [-w / 2, -h / 2],  # top-left
        [w / 2, -h / 2],   # top-right
        [w / 2, h / 2],    # bottom-right
        [-w / 2, h / 2],   # bottom-left
    ])

    corners_world = (R @ corners_local.T).T + np.array([cx, cy])
    return corners_world.astype(np.float32)


def draw_filled_quad(img, pts, color):
    """Draw a filled quadrilateral on the image."""
    if HAS_CV2:
        pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(img, [pts_int], color)
        cv2.polylines(img, [pts_int], isClosed=True, color=(0, 0, 0), thickness=2)
        return

    # Numpy fallback: fill as two triangles
    p0, p1, p2, p3 = pts
    _fill_triangle_numpy(img, p0, p1, p2, color)
    _fill_triangle_numpy(img, p0, p2, p3, color)


def _fill_triangle_numpy(img, a, b, c, color):
    h, w = img.shape[:2]
    xmin = max(0, int(np.floor(min(a[0], b[0], c[0]))))
    xmax = min(w - 1, int(np.ceil(max(a[0], b[0], c[0]))))
    ymin = max(0, int(np.floor(min(a[1], b[1], c[1]))))
    ymax = min(h - 1, int(np.ceil(max(a[1], b[1], c[1]))))
    if xmin > xmax or ymin > ymax:
        return

    xs, ys = np.meshgrid(np.arange(xmin, xmax + 1), np.arange(ymin, ymax + 1))
    xf = xs.astype(np.float32) + 0.5
    yf = ys.astype(np.float32) + 0.5

    def edge(p1, p2, x, y):
        return (x - p1[0]) * (p2[1] - p1[1]) - (y - p1[1]) * (p2[0] - p1[0])

    e1 = edge(a, b, xf, yf)
    e2 = edge(b, c, xf, yf)
    e3 = edge(c, a, xf, yf)
    has_neg = (e1 < 0) | (e2 < 0) | (e3 < 0)
    has_pos = (e1 > 0) | (e2 > 0) | (e3 > 0)
    mask = ~(has_neg & has_pos)

    yy = ys[mask]
    xx = xs[mask]
    img[yy, xx, 0] = color[0]
    img[yy, xx, 1] = color[1]
    img[yy, xx, 2] = color[2]


def _draw_cross_numpy(img, cx, cy, color=(0, 0, 255), size=5):
    h, w = img.shape[:2]
    x0 = max(0, cx - size)
    x1 = min(w - 1, cx + size)
    y0 = max(0, cy - size)
    y1 = min(h - 1, cy + size)
    if 0 <= cy < h:
        img[cy, x0:x1 + 1] = color
    if 0 <= cx < w:
        img[y0:y1 + 1, cx] = color


def generate_single_sample(img_h, img_w, rng):
    """
    Generate one synthetic peg-in-hole sample.

    Returns:
        img:          [H, W, 3] uint8
        keypoints:    [8, 2]    float32  (pixel coords)
        confidences:  [8]       float32
        pose:         [6]       float32
        a_gt_raw:     [5]       float32  (raw, un-normalized)
        a_coarse_raw: [5]       float32  (raw, un-normalized)
    """
    # Background: light gray with some texture
    bg_color = rng.integers(180, 220, size=3).tolist()
    img = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    # Add some noise texture
    noise = rng.integers(0, 15, size=(img_h, img_w, 3), dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)

    # --- Hole (target, drawn first, usually darker) ---
    size_ref = float(min(img_h, img_w))
    hole_cx = img_w / 2 + rng.uniform(-0.12 * size_ref, 0.12 * size_ref)
    hole_cy = img_h / 2 + rng.uniform(-0.12 * size_ref, 0.12 * size_ref)
    hole_w = rng.uniform(0.22 * size_ref, 0.32 * size_ref)
    hole_h = rng.uniform(0.30 * size_ref, 0.42 * size_ref)
    hole_angle = rng.uniform(-15, 15)
    hole_color = (int(rng.integers(40, 80)), int(rng.integers(40, 80)), int(rng.integers(40, 80)))

    hole_pts = generate_rectangle_points(hole_cx, hole_cy, hole_w, hole_h, hole_angle)
    draw_filled_quad(img, hole_pts, hole_color)

    # Draw inner hole (slightly smaller, even darker) to simulate depth
    inner_scale = 0.75
    inner_pts = generate_rectangle_points(
        hole_cx, hole_cy, hole_w * inner_scale, hole_h * inner_scale, hole_angle
    )
    inner_color = (max(0, hole_color[0] - 30), max(0, hole_color[1] - 30),
                   max(0, hole_color[2] - 30))
    draw_filled_quad(img, inner_pts, inner_color)

    # --- Shaft (object to insert, drawn on top, lighter/metallic color) ---
    # Shaft is offset from hole — this is the misalignment we need to correct
    dx = rng.uniform(-0.18 * size_ref, 0.18 * size_ref)
    dy = rng.uniform(-0.18 * size_ref, 0.18 * size_ref)
    d_angle = rng.uniform(-10, 10)

    shaft_cx = hole_cx + dx
    shaft_cy = hole_cy + dy
    shaft_w = hole_w * rng.uniform(0.85, 0.95)  # slightly smaller than hole
    shaft_h = hole_h * rng.uniform(0.85, 0.95)
    shaft_angle = hole_angle + d_angle
    shaft_color = (int(rng.integers(140, 190)), int(rng.integers(140, 190)), int(rng.integers(160, 200)))

    shaft_pts = generate_rectangle_points(shaft_cx, shaft_cy, shaft_w, shaft_h, shaft_angle)
    draw_filled_quad(img, shaft_pts, shaft_color)

    # Add a cross-hair mark on shaft center
    sc = (int(shaft_cx), int(shaft_cy))
    if HAS_CV2:
        cv2.drawMarker(img, sc, (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
    else:
        _draw_cross_numpy(img, sc[0], sc[1], color=(0, 0, 255), size=5)

    # --- Keypoints: 4 shaft + 4 hole ---
    keypoints = np.vstack([shaft_pts, hole_pts]).astype(np.float32)  # [8, 2]

    # Add keypoint detection noise (simulating YOLO error)
    kp_noise = rng.normal(0, 1.5, size=keypoints.shape).astype(np.float32)
    keypoints_noisy = keypoints + kp_noise

    # Clamp to image bounds
    keypoints_noisy[:, 0] = np.clip(keypoints_noisy[:, 0], 0, img_w - 1)
    keypoints_noisy[:, 1] = np.clip(keypoints_noisy[:, 1], 0, img_h - 1)

    # Confidences: high for most, occasionally lower
    base_conf = rng.uniform(0.7, 0.95, size=8).astype(np.float32)
    # Randomly lower 1-2 keypoints' confidence
    low_idx = rng.choice(8, size=rng.integers(0, 3), replace=False)
    base_conf[low_idx] = rng.uniform(0.3, 0.6, size=len(low_idx))
    confidences = base_conf

    # --- Compute a_coarse from noisy keypoints using geometric rule ---
    geo_rule = GeometricRule()
    a_coarse_raw = geo_rule.compute_coarse_action(keypoints_noisy)  # [5]

    # --- a_gt: the "ideal" action (what the diffusion should learn to output) ---
    # In real system, a_gt comes from demonstration or ground truth pose difference.
    # Here we simulate: a_gt = a_coarse_from_perfect_keypoints + small_noise
    a_coarse_perfect = geo_rule.compute_coarse_action(keypoints)  # from noiseless keypoints
    # a_gt is the perfect action plus some small random variation
    a_gt_raw = a_coarse_perfect + rng.normal(0, 0.01, size=5).astype(np.float32)

    # --- Pose: simulated robot end-effector pose ---
    # [x, y, z, rx, ry, rz] — some base values plus offsets
    pose = np.array([
        0.4 + rng.uniform(-0.05, 0.05),    # x
        0.0 + rng.uniform(-0.05, 0.05),    # y
        0.3 + rng.uniform(-0.02, 0.02),    # z
        0.0 + rng.uniform(-0.1, 0.1),      # rx
        0.0 + rng.uniform(-0.1, 0.1),      # ry
        0.0 + rng.uniform(-0.1, 0.1),      # rz
    ], dtype=np.float32)

    return img, keypoints_noisy, confidences, pose, a_gt_raw, a_coarse_raw


def _reset_split_dir(split_dir: Path):
    split_dir.mkdir(parents=True, exist_ok=True)
    for f in split_dir.glob("*.npz"):
        f.unlink()


def generate_split_to_folder(split_dir, num_samples, img_h, img_w, seed=42,
                             vis_dir=None, save_vis_count=0):
    """
    Generate dataset in streaming mode: one sample per .npz file.
    This avoids allocating large contiguous arrays in memory.

    Returns:
        stats dict for action normalization over both {a_gt, a_coarse}.
    """
    _reset_split_dir(split_dir)
    rng = np.random.default_rng(seed)

    action_sum = np.zeros(5, dtype=np.float64)
    action_sumsq = np.zeros(5, dtype=np.float64)
    action_count = 0

    for i in range(num_samples):
        img, keypoints, confidences, pose, a_gt, a_coarse = generate_single_sample(img_h, img_w, rng)
        sample_path = split_dir / f"{i:06d}.npz"
        np.savez_compressed(
            str(sample_path),
            image=img,
            keypoints=keypoints,
            confidences=confidences,
            pose=pose,
            a_gt=a_gt,
            a_coarse=a_coarse,
        )

        action_sum += a_gt
        action_sum += a_coarse
        action_sumsq += a_gt * a_gt
        action_sumsq += a_coarse * a_coarse
        action_count += 2

        if vis_dir is not None and HAS_CV2 and i < save_vis_count:
            vis_img = img.copy()
            for k in range(8):
                x, y = int(keypoints[k, 0]), int(keypoints[k, 1])
                color = (0, 255, 0) if k < 4 else (255, 0, 0)
                cv2.circle(vis_img, (x, y), 3, color, -1)
                cv2.putText(vis_img, f"{k}", (x + 4, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            cv2.imwrite(str(vis_dir / f"sample_{i:04d}.png"), vis_img)

        if (i + 1) % 200 == 0 or (i + 1) == num_samples:
            print(f"  Generated {i + 1}/{num_samples} samples")

    mean = (action_sum / max(1, action_count)).astype(np.float32)
    var = (action_sumsq / max(1, action_count)) - np.square(mean, dtype=np.float64)
    std = np.sqrt(np.maximum(var, 1e-12)).astype(np.float32)

    return {"mean": mean, "std": std}


def main():
    """Generate train and val demo datasets."""
    try:
        import yaml
    except Exception:
        yaml = None

    if yaml is not None:
        config_path = project_root / 'configs' / 'default.yaml'
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
    else:
        print("[WARN] pyyaml not found, using built-in default config for demo generation.")
        cfg = {
            'data': {
                'img_height': 128,
                'img_width': 128,
                'demo': {
                    'num_train': 1200,
                    'num_val': 200,
                    'save_dir': 'data/demo',
                    'seed': 42,
                }
            }
        }

    data_cfg = cfg['data']
    demo_cfg = data_cfg['demo']
    img_h = data_cfg['img_height']
    img_w = data_cfg['img_width']
    save_dir = project_root / demo_cfg['save_dir']
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RATDP Demo Data Generator")
    print("=" * 60)

    vis_dir = save_dir / 'vis_samples'
    vis_dir.mkdir(exist_ok=True)
    for f in vis_dir.glob("*.png"):
        f.unlink()

    # --- Generate training data ---
    train_dir = save_dir / 'train'
    print(f"\nGenerating {demo_cfg['num_train']} training samples...")
    stats = generate_split_to_folder(
        train_dir, demo_cfg['num_train'], img_h, img_w, seed=demo_cfg['seed'],
        vis_dir=vis_dir, save_vis_count=10
    )
    print(f"Saved training split to {train_dir}")

    # --- Generate validation data ---
    val_dir = save_dir / 'val'
    print(f"\nGenerating {demo_cfg['num_val']} validation samples...")
    _ = generate_split_to_folder(
        val_dir, demo_cfg['num_val'], img_h, img_w, seed=demo_cfg['seed'] + 1000
    )
    print(f"Saved validation split to {val_dir}")

    # --- Save action statistics (for normalization) ---
    stats_path = save_dir / 'action_stats.npz'
    np.savez(str(stats_path), **stats)
    print(f"\nAction stats saved to {stats_path}")
    print(f"  mean = {stats['mean']}")
    print(f"  std  = {stats['std']}")

    if HAS_CV2:
        print(f"\nSample visualizations saved to {vis_dir}/")
    else:
        print("\nOpenCV not found, skipped PNG visualization export.")
    print("\nDone!")


if __name__ == "__main__":
    main()
