import argparse
import os
import re
import sys
import tempfile
import subprocess
from typing import Optional, Tuple

import numpy as np
import cv2


def load_npy(path: str) -> np.ndarray:
    return np.array(np.load(path), dtype=np.float64)


def undistort_if_needed(gray: np.ndarray, K: np.ndarray, dist: Optional[np.ndarray]) -> np.ndarray:
    if dist is None:
        return gray
    dist = np.array(dist, dtype=np.float64).reshape(-1, 1)
    if dist.size == 0 or np.allclose(dist, 0):
        return gray
    return cv2.undistort(gray, K, dist)


def warn_if_K_mismatch(K: np.ndarray, frame_w: int, frame_h: int) -> None:
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if cx < 0 or cy < 0 or cx > frame_w * 1.5 or cy > frame_h * 1.5:
        print(
            f"[warning] K principal point looks suspicious for this video size: "
            f"cx={cx:.1f}, cy={cy:.1f} vs frame_w={frame_w}, frame_h={frame_h}. "
            f"If results are unstable, verify K matches the video resolution."
        )


_FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

def _extract_floats(s: str) -> np.ndarray:
    vals = [float(x) for x in _FLOAT_RE.findall(s)]
    return np.array(vals, dtype=np.float64)


def parse_finalee_stdout(stdout: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    finalee.py prints like:
      R=
      [[ ... ... ...]
       [ ... ... ...]
       [ ... ... ...]]
      t=
      [[ ...]
       [ ...]
       [ ...]]

    This parser:
      - finds the first "R=" and the next "t="
      - extracts 9 floats for R and 3 floats for t
    """
    r_pos = stdout.find("R=")
    t_pos = stdout.find("t=")

    if r_pos == -1 or t_pos == -1 or t_pos < r_pos:
        raise RuntimeError(
            "Could not find 'R=' and 't=' in finalee output.\n"
            f"--- stdout ---\n{stdout}\n"
        )

    r_block = stdout[r_pos:t_pos]
    t_block = stdout[t_pos:]

    r_vals = _extract_floats(r_block)
    t_vals = _extract_floats(t_block)

    if r_vals.size < 9:
        raise RuntimeError(
            f"Parsed too few numbers for R (got {r_vals.size}).\n"
            f"--- stdout ---\n{stdout}\n"
        )
    if t_vals.size < 3:
        raise RuntimeError(
            f"Parsed too few numbers for t (got {t_vals.size}).\n"
            f"--- stdout ---\n{stdout}\n"
        )

    R = r_vals[:9].reshape(3, 3)
    t = t_vals[:3].reshape(3, 1)
    return R, t


def motion_from_pair_by_calling_finalee(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    K_path: str,
    finalee_path: str,
    tmp_dir: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Writes two grayscale frames to temp PNG files, calls:
      python finalee.py img1.png img2.png K.npy
    Then parses printed R and t (t is already t_motion in finalee).
    """
    img1_path = os.path.join(tmp_dir, "prev.png")
    img2_path = os.path.join(tmp_dir, "cur.png")

    if not cv2.imwrite(img1_path, prev_gray):
        raise RuntimeError("Failed to write prev frame to temp file.")
    if not cv2.imwrite(img2_path, cur_gray):
        raise RuntimeError("Failed to write cur frame to temp file.")

    cmd = [sys.executable, finalee_path, img1_path, img2_path, K_path]
    p = subprocess.run(cmd, capture_output=True, text=True)

    if p.returncode != 0:
        raise RuntimeError(
            f"finalee.py failed with code {p.returncode}\n"
            f"--- stderr ---\n{p.stderr}\n"
            f"--- stdout ---\n{p.stdout}\n"
        )

    R, t_motion = parse_finalee_stdout(p.stdout)

    # Normalize motion direction (scale-free VO step)
    t_motion = t_motion / (np.linalg.norm(t_motion) + 1e-9)

    return R, t_motion


def plot_traj_3d(traj: np.ndarray, title: str = "VO camera trajectory (scale-free)") -> None:
    import matplotlib.pyplot as plt

    traj = np.asarray(traj, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] != 3:
        raise ValueError(f"traj must be (N,3), got {traj.shape}")

    N = traj.shape[0]
    colors = np.linspace(0, 1, N)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], alpha=0.4)
    sc = ax.scatter(traj[:, 0], traj[:, 1], traj[:, 2], c=colors, cmap="viridis", s=15)

    label_step = max(1, N // 10)
    for i in range(0, N, label_step):
        ax.text(traj[i, 0], traj[i, 1], traj[i, 2], str(i), fontsize=8, color="black")

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    cbar = plt.colorbar(sc)
    cbar.set_label("Frame index")
    plt.show()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compute a scale-free monocular VO trajectory from a video by calling finalee.py per frame-pair."
    )
    p.add_argument("video", help="Path to input video (e.g., IMG_7425.mp4)")
    p.add_argument("K", help="Path to intrinsics K.npy (3x3)")
    p.add_argument(
        "--finalee",
        default="finalee.py",
        help="Path to finalee.py (default: finalee.py in same folder)",
    )
    p.add_argument("--dist", default=None, help="Optional distortion coefficients .npy")
    p.add_argument("--undistort", action="store_true", help="Apply undistortion using K/dist (only if they match video).")
    p.add_argument("--every", type=int, default=2, help="Use every Nth frame (default: 2).")
    p.add_argument("--max-frames", type=int, default=0, help="Process at most this many used frames (0 = all).")
    p.add_argument("--skip-first", type=int, default=0, help="Skip first N frames before starting VO (default: 0).")
    p.add_argument("--out", default="traj_vo_scale_free.npy", help="Output .npy path (default: traj_vo_scale_free.npy).")
    p.add_argument("--no-plot", action="store_true", help="Do not show the 3D trajectory plot.")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    if args.every <= 0:
        raise ValueError("--every must be >= 1")
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0")
    if args.skip_first < 0:
        raise ValueError("--skip-first must be >= 0")

    if not os.path.exists(args.finalee):
        raise FileNotFoundError(f"finalee.py not found at: {args.finalee}")

    K = load_npy(args.K)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape} from {args.K}")

    dist = None
    if args.dist is not None:
        if not os.path.exists(args.dist):
            raise FileNotFoundError(f"dist file not found: {args.dist}")
        dist = load_npy(args.dist)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    # Skip first N frames
    for _ in range(args.skip_first):
        ok, _frm = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError("Video ended while skipping initial frames.")

    ok, prev = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Could not read first frame from video (after skipping).")

    prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    h, w = prev_g.shape[:2]
    warn_if_K_mismatch(K, w, h)

    if args.undistort:
        prev_g = undistort_if_needed(prev_g, K, dist)

    # Accumulate pose (scale-free). Start at origin.
    T = np.eye(4, dtype=np.float64)
    traj = [T[:3, 3].copy()]

    frame_idx = 0
    used = 0

    with tempfile.TemporaryDirectory(prefix="vo_finalee_") as tmp_dir:
        while True:
            ok, cur = cap.read()
            if not ok:
                break

            frame_idx += 1
            if frame_idx % args.every != 0:
                continue

            used += 1
            if args.max_frames > 0 and used > args.max_frames:
                break

            cur_g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
            if args.undistort:
                cur_g = undistort_if_needed(cur_g, K, dist)

            try:
                R, t_change = motion_from_pair_by_calling_finalee(
                    prev_gray=prev_g,
                    cur_gray=cur_g,
                    K_path=args.K,
                    finalee_path=args.finalee,
                    tmp_dir=tmp_dir,
                )
            except Exception as e:
                print(f"[skip pair] frame {frame_idx-1}->{frame_idx}: {e}")
                prev_g = cur_g
                continue

            dT = np.eye(4, dtype=np.float64)
            dT[:3, :3] = R
            dT[:3, 3] = t_change.ravel()

            T = T @ dT
            traj.append(T[:3, 3].copy())

            prev_g = cur_g

    cap.release()

    if len(traj) < 2:
        raise RuntimeError("VO trajectory too short. Try a video with more texture/motion.")

    traj = np.asarray(traj, dtype=np.float64)
    np.save(args.out, traj)
    print(f"Saved VO trajectory (scale-free): {args.out}  (N={len(traj)})")

    if not args.no_plot:
        plot_traj_3d(traj)


if __name__ == "__main__":
    main()
