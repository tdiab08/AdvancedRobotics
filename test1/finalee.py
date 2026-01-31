#!/usr/bin/env python3
"""
finalee.py  (CMD-friendly)

Two-view relative pose (monocular) from TWO images + intrinsics K:
SIFT -> FLANN (KNN) -> Lowe ratio (0.70) -> mutual consistency
-> Essential matrix (USAC_MAGSAC; fallback RANSAC) -> recoverPose
-> decomposeEssentialMat + triangulation cheirality score (pick best of 4)

Notes:
- Translation is up-to-scale. The printed "t_motion" is the camera motion direction
  in camera-1 coordinates: t_motion = -R^T * t.
"""

import sys
import numpy as np
import cv2


def load_npy(path: str) -> np.ndarray:
    return np.array(np.load(path), dtype=np.float64)


def load_image_grayscale(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def load_intrinsics(K_path: str) -> np.ndarray:
    K = load_npy(K_path)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape} from {K_path}")
    return K


def _pick_best_R_t_by_cheirality(E: np.ndarray, pts1_in: np.ndarray, pts2_in: np.ndarray, K: np.ndarray,
                                R_seed: np.ndarray, t_seed: np.ndarray, seed_score: int):
    """
    Replicates the 'test all 4 combinations and pick most points in front'
    """
    R1, R2, t_decomp = cv2.decomposeEssentialMat(E)

    best_score = int(seed_score)
    best_R, best_t = R_seed, t_seed

    # Projection matrices
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])

    for R_test in (R1, R2):
        for t_test in (t_decomp, -t_decomp):
            P2 = K @ np.hstack([R_test, t_test.reshape(3, 1)])

            # Triangulate points
            pts_4d = cv2.triangulatePoints(P1, P2, pts1_in.T, pts2_in.T)
            # Homogeneous -> Euclidean
            pts_4d /= (pts_4d[3:4] + 1e-12)
            pts_3d = pts_4d[:3]

            # In front of cam1
            in_front_1 = pts_3d[2] > 0

            # In front of cam2
            pts_cam2 = (R_test @ pts_3d) + t_test.reshape(3, 1)
            in_front_2 = pts_cam2[2] > 0

            score = int(np.sum(in_front_1 & in_front_2))
            if score > best_score:
                best_score = score
                best_R = R_test
                best_t = t_test.reshape(3, 1)

    return best_R, best_t, best_score


def estimate_R_t_sift(img1_gray: np.ndarray, img2_gray: np.ndarray, K: np.ndarray):
    """
    Settings:
      SIFT_create(nfeatures=2000, contrastThreshold=0.05, edgeThreshold=10)
      FLANN KDTree, checks=100
      Lowe ratio 0.70 + mutual check
      findEssentialMat:
        try USAC_MAGSAC prob=0.99999 threshold=1.0
        except -> RANSAC prob=0.99999 threshold=0.8
      recoverPose with inliers
      decomposeEssentialMat + triangulation cheirality selection

    Returns:
      best_R (3x3), best_t (3x1), n_good_matches, n_inliers
    """
    if np.array_equal(img1_gray, img2_gray):
        R = np.eye(3, dtype=np.float64)
        t_motion = np.zeros((3, 1), dtype=np.float64)
        return R, t_motion, 0, 0
    # 1) Detect + describe
    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.05, edgeThreshold=10)
    kp1, des1 = sift.detectAndCompute(img1_gray, None)
    kp2, des2 = sift.detectAndCompute(img2_gray, None)

    if des1 is None or des2 is None or len(kp1) < 30 or len(kp2) < 30:
        raise RuntimeError("Not enough SIFT features detected in one of the images.")

    # 2) Match with FLANN (KDTree for SIFT)
    index_params = dict(algorithm=1, trees=5)  # 1 = KDTree
    search_params = dict(checks=100)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    matches_rev = flann.knnMatch(des2, des1, k=2)

    # 3) Lowe ratio test (stricter)
    good = []
    for m, n in matches:
        if m.distance < 0.70 * n.distance:
            good.append(m)

    # Mutual matching: reverse direction ratio test
    good_rev = set()
    for m, n in matches_rev:
        if m.distance < 0.70 * n.distance:
            good_rev.add((m.trainIdx, m.queryIdx))

    # Keep only mutual matches
    good = [m for m in good if (m.queryIdx, m.trainIdx) in good_rev]

    if len(good) < 30:
        raise RuntimeError(f"Not enough good matches after ratio test: {len(good)}")

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    # Check point distribution (avoid degenerate configurations)
    pts1_std = np.std(pts1, axis=0)
    if pts1_std[0] < 50 or pts1_std[1] < 50:
        print(f"Warning: Poor point distribution (std: {pts1_std})")

    # 4) Essential matrix estimation (USAC_MAGSAC -> fallback RANSAC)
    try:
        E, mask = cv2.findEssentialMat(
            pts1, pts2, K,
            method=cv2.USAC_MAGSAC,
            prob=0.99999,
            threshold=1.0
        )
    except Exception:
        E, mask = cv2.findEssentialMat(
            pts1, pts2, K,
            method=cv2.RANSAC,
            prob=0.99999,
            threshold=0.8
        )

    if E is None or mask is None:
        raise RuntimeError("findEssentialMat failed (E is None).")

    # Sometimes OpenCV returns multiple candidate Es as 3x(3N)
    if E.ndim == 2 and E.shape[0] == 3 and E.shape[1] > 3:
        E = E[:, :3]

    mask = mask.ravel().astype(bool)
    inliers = int(mask.sum())
    if inliers < 20:
        raise RuntimeError(f"Too few inliers after RANSAC/USAC: {inliers}")

    pts1_in = pts1[mask]
    pts2_in = pts2[mask]

    # 5) Recover pose with all available inliers
    num_good, R, t, _ = cv2.recoverPose(E, pts1_in, pts2_in, K)

    # 6) Verify decomposition: test all 4 combos, pick most points in front
    best_R, best_t, _best_score = _pick_best_R_t_by_cheirality(
        E=E, pts1_in=pts1_in, pts2_in=pts2_in, K=K,
        R_seed=R, t_seed=t, seed_score=num_good
    )

    return best_R, best_t, len(good), inliers


def main():
    if len(sys.argv) != 4:
        print("Usage:")
        print("  python finalee.py <image1> <image2> <K.npy>")
        sys.exit(1)

    image1_path = sys.argv[1]
    image2_path = sys.argv[2]
    K_path = sys.argv[3]

    img1 = load_image_grayscale(image1_path)
    img2 = load_image_grayscale(image2_path)
    if img1.shape != img2.shape:
        raise ValueError("image1 and image2 must have the same resolution.")

    K = load_intrinsics(K_path)

    R, t, n_matches, n_inliers = estimate_R_t_sift(img1, img2, K)
    t_motion = -R.T @ t  # (3x1)

    np.set_printoptions(precision=6, suppress=True)
    print("R=")
    print(R)
    print("t=")
    print(t_motion)

    inlier_ratio = n_inliers / max(n_matches, 1)
    #print(f"\n#matches={n_matches}  #inliers={n_inliers}  inlier_ratio={inlier_ratio:.3f}")
    return R, t_motion


if __name__ == "__main__":
    main()
