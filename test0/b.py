import cv2
import numpy as np

# ---------------- SETTINGS ----------------
img1_path = "im1.jpg"
img2_path = "im2.jpg"
K_path = "K.npy"
dist_path = "dist.npy"

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)

marker_length_m = 0.182  # <-- YOUR marker side length in meters (18.2 cm = 0.182)
preferred_id = None      # e.g., set to 2 if you want to force ID=2; otherwise auto common id
show_visual = True
# ------------------------------------------


def rvec_tvec_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T

def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def rotation_angle_deg(R):
    # angle from rotation matrix
    tr = np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))

def detect_pose(img_bgr, K, dist):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None, None, None, None, img_bgr

    ids = ids.flatten().astype(int)

    # draw detections
    vis = img_bgr.copy()
    cv2.aruco.drawDetectedMarkers(vis, corners, ids.reshape(-1,1))

    # Estimate pose for each detected marker
    rvecs, tvecs, _obj = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length_m, K, dist)

    # Build dict id -> (rvec,tvec)
    pose_by_id = {}
    for i, mid in enumerate(ids):
        pose_by_id[mid] = (rvecs[i].reshape(3,1), tvecs[i].reshape(3,1))

    return corners, ids, pose_by_id, (rvecs, tvecs), vis

def pick_id(ids1, ids2):
    common = sorted(set(ids1).intersection(set(ids2)))
    if len(common) == 0:
        return None
    if preferred_id is not None and preferred_id in common:
        return preferred_id
    return common[0]

def main():
    K = np.load(K_path).astype(np.float64)
    dist = np.load(dist_path).astype(np.float64).reshape(-1,1)

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise ValueError("Could not read img1/img2.")

    c1, ids1, poses1, raw1, vis1 = detect_pose(img1, K, dist)
    c2, ids2, poses2, raw2, vis2 = detect_pose(img2, K, dist)

    if ids1 is None or ids2 is None:
        raise RuntimeError("No ArUco detected in one of the images.")

    mid = pick_id(ids1, ids2)
    if mid is None:
        raise RuntimeError(f"No common marker ID between images. ids1={ids1}, ids2={ids2}")

    rvec1, tvec1 = poses1[mid]
    rvec2, tvec2 = poses2[mid]

    # ArUco gives marker pose w.r.t camera (marker->camera)
    T_m_in_c1 = rvec_tvec_to_T(rvec1, tvec1)
    T_m_in_c2 = rvec_tvec_to_T(rvec2, tvec2)

    # Convert to camera pose in marker coordinates (camera->marker)
    T_c1_in_m = invert_T(T_m_in_c1)
    T_c2_in_m = invert_T(T_m_in_c2)

    # Relative motion camera1 -> camera2 in marker/world frame:
    # Relative motion camera1 -> camera2 in CAMERA1 frame (matching VO convention):
    T_12 = T_m_in_c1 @ invert_T(T_m_in_c2)  # changed the order
    dR = T_12[:3, :3]
    dt = T_12[:3, 3].reshape(3,1)

    print(f"Using marker ID: {mid}")
    print("\nArUco ΔR (camera1->camera2) =\n", dR)
    print("\nArUco Δt (meters) =\n", dt)
    print("\nArUco rotation angle (deg):", rotation_angle_deg(dR))
    print("ArUco translation magnitude (m):", float(np.linalg.norm(dt)))

    # Visualize axes for the chosen marker in each image
    if show_visual:
        axis_len = marker_length_m * 0.75
        # draw axes on vis1/vis2 for the chosen marker
        cv2.drawFrameAxes(vis1, K, dist, rvec1, tvec1, axis_len)
        cv2.drawFrameAxes(vis2, K, dist, rvec2, tvec2, axis_len)

        cv2.imshow("img1 ArUco pose", vis1)
        cv2.imshow("img2 ArUco pose", vis2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # -------- Compare to YOUR algorithm output (paste your R,t here) --------
    # If you paste your estimated R,t, we compute errors.
    R_est = None
    t_est = None

    if R_est is not None and t_est is not None:
        R_est = np.array(R_est, dtype=np.float64)
        t_est = np.array(t_est, dtype=np.float64).reshape(3,1)

        # Rotation difference
        R_err = dR.T @ R_est
        print("\nRotation error angle (deg):", rotation_angle_deg(R_err))

        # Translation direction error (scale-independent)
        dt_u = dt / (np.linalg.norm(dt) + 1e-9)
        te_u = t_est / (np.linalg.norm(t_est) + 1e-9)
        cosang = float(np.clip(dt_u.T @ te_u, -1.0, 1.0))
        print("Translation direction cosine:", cosang)
        print("Translation direction angle (deg):", float(np.degrees(np.arccos(cosang))))

if __name__ == "__main__":
    main()
