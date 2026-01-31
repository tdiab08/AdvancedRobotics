import numpy as np
import cv2

# ----- paste your matrices here -----
R_aruco = np.array([
    [ 0.99999175, -0.00078038, -0.00298205],
 [ 0.00079559,  0.99999073,  0.00326551],
 [ 0.00297644, -0.00327083,  0.99998474],
], dtype=np.float64)

t_aruco = np.array([[ -0.00044971],
 [ 0.00185036],
 [ 0.00525658]], dtype=np.float64)

R_vo = np.array([
    [ 0.999988,  0.000069,  0.004854],
 [-0.000004,  0.999909, -0.013491],
 [-0.004854,  0.013491,  0.999897],
], dtype=np.float64)

t_vo = np.array([[ -0.153232],
 [-0.080389],
 [ 0.984915]], dtype=np.float64)
# -----------------------------------

def rot_angle_deg(R):
    tr = np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))

def angle_between(u, v):
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    cosang = float(np.clip((u.T @ v)[0,0], -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang))), cosang

# Rotation error: R_err = R_aruco^T * R_vo
R_err = R_aruco.T @ R_vo
print("Rotation error (deg):", rot_angle_deg(R_err))

# Translation direction error (scale-free)
ang1, cos1 = angle_between(t_aruco, t_vo)
ang2, cos2 = angle_between(t_aruco, -t_vo)  # handle sign ambiguity
best_ang = min(ang1, ang2)
best_cos = max(cos1, cos2)

print("Translation direction error (deg) best-sign:", ang1)
print("Translation direction cosine best-sign:", cos1)

print("Aruco |t| (m):", float(np.linalg.norm(t_aruco)))
print("VO |t| (arb):", float(np.linalg.norm(t_vo)))
