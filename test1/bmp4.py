import cv2
import numpy as np

# ---------------- SETTINGS ----------------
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
    import numpy as np
    import cv2
    import matplotlib.pyplot as plt

    # ---------- FILES ----------
    video_path = "IMG_7425.mp4"
    K_path = "K.npy"
    dist_path = "dist.npy"
    # ---------------------------

    show_visual = False          # True to show annotated frames
    every_n = 2                  # use every frame (set 2/3/4 if video is heavy)
    max_frames = 0               # 0 = all frames, else stop after N frames

    K = np.load(K_path).astype(np.float64)
    dist = np.load(dist_path).astype(np.float64).reshape(-1, 1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    # We build a trajectory in the marker/world coordinate system (meters).
    # We choose the first frame where a marker is detected as world reference.
    world_ready = False
    mid_world = None
    T_c_in_world_prev = None

    traj_world = []     # list of camera positions in world: (x,y,z)
    frames_used = 0
    frame_idx = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % every_n != 0:
            continue
        frames_used += 1
        if max_frames > 0 and frames_used > max_frames:
            break

        # Detect marker poses in this frame
        corners, ids, poses, raw, vis = detect_pose(frame, K, dist)

        if ids is None or len(ids) == 0:
            # no marker in this frame -> skip
            continue

        # Pick marker ID to track:
        # - If world not set yet: take the first seen marker
        # - Else: ensure we use the same marker (or a common one if multiple)
        if not world_ready:
            # Choose first detected marker as the world marker
            mid_world = int(ids[0])
            if mid_world not in poses:
                continue

            rvec, tvec = poses[mid_world]
            T_m_in_c = rvec_tvec_to_T(rvec, tvec)   # marker -> camera
            T_c_in_m = invert_T(T_m_in_c)           # camera -> marker (world)

            # Define world = marker of first valid frame
            T_c_in_world_prev = T_c_in_m.copy()
            p = T_c_in_world_prev[:3, 3].copy()
            traj_world.append(p)

            world_ready = True

            if show_visual:
                axis_len = marker_length_m * 0.75
                cv2.drawFrameAxes(vis, K, dist, rvec, tvec, axis_len)
                cv2.imshow("AruCo trajectory (world init)", vis)
                cv2.waitKey(1)
            continue

        # World already defined: try to use the same marker ID
        if mid_world not in poses:
            # If the chosen marker isn't visible, skip frame.
            # (Alternative: choose common marker w/ previous frame, but this keeps it simple & stable)
            continue

        rvec, tvec = poses[mid_world]
        T_m_in_c = rvec_tvec_to_T(rvec, tvec)
        T_c_in_world = invert_T(T_m_in_c)

        p = T_c_in_world[:3, 3].copy()
        traj_world.append(p)
        T_c_in_world_prev = T_c_in_world

        if show_visual:
            axis_len = marker_length_m * 0.75
            cv2.drawFrameAxes(vis, K, dist, rvec, tvec, axis_len)
            cv2.imshow("AruCo trajectory", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if show_visual:
        cv2.destroyAllWindows()

    if len(traj_world) < 2:
        raise RuntimeError("Trajectory too short. Marker was not detected enough times in the video.")

    traj_world = np.array(traj_world)  # shape (N,3)
    np.save("traj_aruco_world.npy", traj_world)
    print(f"Saved metric ArUco trajectory: traj_aruco_world.npy  (N={len(traj_world)})")

    # -------- Plot 3D trajectory --------
    import matplotlib.pyplot as plt
    import numpy as np
    traj_world = np.array(traj_world)
    N = traj_world.shape[0]

    colors = np.linspace(0, 1, N)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Line (trajectory)
    ax.plot(
        traj_world[:, 0],
        traj_world[:, 1],
        traj_world[:, 2],
        alpha=0.4
    )

    # Points (each frame)
    sc = ax.scatter(
        traj_world[:, 0],
        traj_world[:, 1],
        traj_world[:, 2],
        c=colors,
        cmap='viridis',
        s=15
    )

    # Label every Nth frame (optional but recommended)
    label_step = max(1, N // 10)
    for i in range(0, N, label_step):
        ax.text(
            traj_world[i, 0],
            traj_world[i, 1],
            traj_world[i, 2],
            str(i),
            fontsize=8,
            color='black'
        )

    ax.set_title("ArUco camera trajectory (colored by frame index)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    cbar = plt.colorbar(sc)
    cbar.set_label("Frame index")

    plt.show()


if __name__ == "__main__":
    main()
