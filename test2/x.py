import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


# -------------------- YOUR FUNCTIONS (unchanged) --------------------
def load_npy(path: str) -> np.ndarray:
    return np.array(np.load(path), dtype=np.float64)


def estimate_R_t_sift(img1_gray: np.ndarray, img2_gray: np.ndarray, K: np.ndarray):
    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.05, edgeThreshold=10)
    kp1, des1 = sift.detectAndCompute(img1_gray, None)
    kp2, des2 = sift.detectAndCompute(img2_gray, None)

    if des1 is None or des2 is None or len(kp1) < 30 or len(kp2) < 30:
        raise RuntimeError("Not enough SIFT features detected in one of the images.")

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=100)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    matches_rev = flann.knnMatch(des2, des1, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.70 * n.distance:
            good.append(m)

    good_rev = set()
    for m, n in matches_rev:
        if m.distance < 0.70 * n.distance:
            good_rev.add((m.trainIdx, m.queryIdx))

    good = [m for m in good if (m.queryIdx, m.trainIdx) in good_rev]

    if len(good) < 30:
        raise RuntimeError(f"Not enough good matches after ratio test: {len(good)}")

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    try:
        E, mask = cv2.findEssentialMat(
            pts1, pts2, K,
            method=cv2.USAC_MAGSAC,
            prob=0.99999,
            threshold=1.0
        )
    except:
        E, mask = cv2.findEssentialMat(
            pts1, pts2, K,
            method=cv2.RANSAC,
            prob=0.99999,
            threshold=0.8
        )

    if E is None or mask is None:
        raise RuntimeError("findEssentialMat failed (E is None).")

    mask = mask.ravel().astype(bool)
    inliers = int(mask.sum())
    if inliers < 20:
        raise RuntimeError(f"Too few inliers after RANSAC: {inliers}")

    pts1_in = pts1[mask]
    pts2_in = pts2[mask]

    num_good, R, t, _ = cv2.recoverPose(E, pts1_in, pts2_in, K)

    R1, R2, t_decomp = cv2.decomposeEssentialMat(E)

    best_score = num_good
    best_R, best_t = R, t

    for R_test in [R1, R2]:
        for t_test in [t_decomp, -t_decomp]:
            P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = K @ np.hstack([R_test, t_test.reshape(3, 1)])

            pts_3d = cv2.triangulatePoints(P1, P2, pts1_in.T, pts2_in.T)
            pts_3d /= pts_3d[3]

            in_front_1 = pts_3d[2] > 0
            pts_3d_cam2 = R_test @ pts_3d[:3] + t_test.reshape(3, 1)
            in_front_2 = pts_3d_cam2[2] > 0
            score = np.sum(in_front_1 & in_front_2)

            if score > best_score:
                best_score = score
                best_R, best_t = R_test, t_test.reshape(3, 1)

    return best_R, best_t, len(good), inliers


# -------------------- HELPERS FOR TUM FILES --------------------
def read_tum_rgb_list(rgb_txt_path: str):
    """
    Reads rgb.txt format:
      # comments...
      timestamp filename
    Returns list of (timestamp_float, filepath_str)
    """
    items = []
    base_dir = os.path.dirname(rgb_txt_path)
    with open(rgb_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ts_s, rel = line.split()[:2]
            ts = float(ts_s)
            # rgb.txt paths are usually like rgb/xxxx.png
            path = os.path.join(base_dir, rel)
            items.append((ts, path))
    items.sort(key=lambda x: x[0])
    return items


def read_tum_groundtruth(gt_txt_path: str):
    """
    Reads groundtruth.txt format:
      timestamp tx ty tz qx qy qz qw
    Returns arrays:
      gt_ts (M,), gt_pos (M,3)
    """
    ts = []
    pos = []
    with open(gt_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            tstamp = float(parts[0])
            tx, ty, tz = map(float, parts[1:4])
            ts.append(tstamp)
            pos.append([tx, ty, tz])
    return np.array(ts, dtype=np.float64), np.array(pos, dtype=np.float64)


def match_gt_to_rgb(rgb_ts: np.ndarray, gt_ts: np.ndarray, gt_pos: np.ndarray, max_dt=0.02):
    """
    For each rgb timestamp, pick nearest groundtruth timestamp.
    max_dt in seconds; if nearest is farther than max_dt -> mark invalid.
    Returns:
      gt_aligned (N,3) with NaNs where missing
      valid_mask (N,)
    """
    gt_aligned = np.full((len(rgb_ts), 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(rgb_ts), dtype=bool)

    j = 0
    for i, t in enumerate(rgb_ts):
        while j + 1 < len(gt_ts) and abs(gt_ts[j + 1] - t) <= abs(gt_ts[j] - t):
            j += 1
        if abs(gt_ts[j] - t) <= max_dt:
            gt_aligned[i] = gt_pos[j]
            valid[i] = True

    return gt_aligned, valid


def kabsch_align(A, B):
    """
    Find R,t minimizing ||(A R + t) - B||, with det(R)=+1.
    A,B: (N,3)
    """
    Ac = A - A.mean(axis=0)
    Bc = B - B.mean(axis=0)

    H = Ac.T @ Bc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = B.mean(axis=0) - A.mean(axis=0) @ R
    return R, t


def plot_traj(ax, traj, title, cmap="plasma", label_step=10, start_marker="o", start_label="start"):
    traj = np.asarray(traj)
    N = traj.shape[0]
    colors = np.linspace(0, 1, N)

    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], alpha=0.35)
    sc = ax.scatter(traj[:, 0], traj[:, 1], traj[:, 2], c=colors, cmap=cmap, s=12)

    # label every 10 frames
    for i in range(0, N, label_step):
        ax.text(traj[i, 0], traj[i, 1], traj[i, 2], str(i), fontsize=7, color="black")

    # start marker
    ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], s=120, marker=start_marker)
    ax.text(traj[0, 0], traj[0, 1], traj[0, 2], start_label, fontsize=9)

    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    return sc


# -------------------- MAIN: IMAGE SEQUENCE VO + GT COMPARE --------------------
def main():
    # ---- PATHS (edit if needed) ----
    DATASET_DIR = "."               # folder containing rgb.txt, groundtruth.txt, rgb/
    RGB_TXT = os.path.join(DATASET_DIR, "rgb.txt")
    GT_TXT  = os.path.join(DATASET_DIR, "groundtruth.txt")
    K_PATH  = os.path.join(DATASET_DIR, "kNew.npy")   # use your K here
    # --------------------------------

    every_n = 1        # use every Nth image line from rgb.txt
    max_pairs = 200      # 0 = all

    K = load_npy(K_PATH)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape}")

    rgb_list = read_tum_rgb_list(RGB_TXT)
    if len(rgb_list) < 2:
        raise RuntimeError("rgb.txt has too few frames.")

    # subsample
    rgb_list = rgb_list[::every_n]

    rgb_ts = np.array([t for t, _ in rgb_list], dtype=np.float64)
    gt_ts, gt_pos = read_tum_groundtruth(GT_TXT)
    gt_aligned, gt_valid = match_gt_to_rgb(rgb_ts, gt_ts, gt_pos, max_dt=0.02)

    # Build VO trajectory (scale-free) using your estimate_R_t_sift
    traj_vo = [np.zeros(3, dtype=np.float64)]
    used_ts = [rgb_ts[0]]
    good_pair_mask = [gt_valid[0]]  # whether GT exists at this frame

    # Accumulate WORLD->CAMERA and use camera center (recommended)
    T_w_c = np.eye(4, dtype=np.float64)

    # read first frame
    t0, p0 = rgb_list[0]
    prev = cv2.imread(p0, cv2.IMREAD_GRAYSCALE)
    if prev is None:
        raise RuntimeError(f"Failed to read first image: {p0}")

    pairs_done = 0
    for i in range(1, len(rgb_list)):
        if max_pairs > 0 and pairs_done >= max_pairs:
            break

        ti, pi = rgb_list[i]
        cur = cv2.imread(pi, cv2.IMREAD_GRAYSCALE)
        if cur is None:
            print(f"[skip] could not read: {pi}")
            prev = cur
            continue

        try:
            R, t, n_matches, n_inliers = estimate_R_t_sift(prev, cur, K)
        except Exception as e:
            print(f"[skip pair] {i-1}->{i}: {e}")
            prev = cur
            continue

        # unit step (scale-free)
        t = t / (np.linalg.norm(t) + 1e-9)

        dT = np.eye(4, dtype=np.float64)
        dT[:3, :3] = R
        dT[:3, 3] = t.ravel()

        # world->cam chaining
        T_w_c = dT @ T_w_c

        # camera center in world coords
        R_wc = T_w_c[:3, :3]
        t_wc = T_w_c[:3, 3]
        C_w = -R_wc.T @ t_wc
        C_w[0] *= -1

        traj_vo.append(C_w.copy())
        used_ts.append(ti)
        good_pair_mask.append(gt_valid[i])

        prev = cur
        pairs_done += 1

    traj_vo = np.asarray(traj_vo, dtype=np.float64)
    used_ts = np.asarray(used_ts, dtype=np.float64)
    good_pair_mask = np.asarray(good_pair_mask, dtype=bool)

    np.save("traj_vo_scale_free.npy", traj_vo)
    print(f"Saved: traj_vo_scale_free.npy (N={len(traj_vo)})")

    # Groundtruth trajectory for the same used timestamps
    # (we already matched GT for all rgb_ts; now select indices that correspond to used frames)
    # Since we built used_ts from rgb_list, we can rematch GT for used_ts:
    gt_used, gt_used_valid = match_gt_to_rgb(used_ts, gt_ts, gt_pos, max_dt=0.02)

    # Keep only frames that have GT (for scaling/alignment/error)
    valid_idx = np.where(gt_used_valid)[0]
    if len(valid_idx) < 10:
        print("Warning: too few GT-matched frames for strong comparison. Plotting anyway.")

    vo_v = traj_vo[valid_idx]
    gt_v = gt_used[valid_idx]

    # ---- Scale VO to meters using median step ratio on valid frames ----
    d_gt = np.linalg.norm(np.diff(gt_v, axis=0), axis=1)
    d_vo = np.linalg.norm(np.diff(vo_v, axis=0), axis=1)

    d_gt = d_gt[d_gt > 1e-9]
    d_vo = d_vo[d_vo > 1e-9]

    if len(d_gt) == 0 or len(d_vo) == 0:
        scale = 1.0
    else:
        scale = float(np.median(d_gt) / np.median(d_vo))

    traj_vo_m = traj_vo * scale
    print("Estimated VO->meters scale:", scale)

    # ---- Align VO to GT (rigid transform) using valid frames ----
    vo_m_v = traj_vo_m[valid_idx]
    R_align, t_align = kabsch_align(vo_m_v, gt_v)
    traj_vo_aligned = traj_vo_m @ R_align + t_align

    # ---- Error (ATE RMSE) on valid frames ----
    err = traj_vo_aligned[valid_idx] - gt_v
    ate_rmse = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    print("ATE RMSE after alignment (m):", ate_rmse)

    # ---- Plot GT and VO (both purple->yellow, dots, labels every 10) ----
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121, projection="3d")
    sc1 = plot_traj(
        ax1, gt_used[valid_idx],
        title="Ground Truth trajectory (colored by index)",
        cmap="plasma",
        label_step=10,
        start_marker="o",
        start_label="GT start"
    )
    plt.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04).set_label("Frame index")

    ax2 = fig.add_subplot(122, projection="3d")
    sc2 = plot_traj(
        ax2, traj_vo_aligned[valid_idx],
        title="VO trajectory aligned to GT (colored by index)",
        cmap="plasma",
        label_step=10,
        start_marker="^",
        start_label="VO start"
    )
    plt.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.04).set_label("Frame index")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
