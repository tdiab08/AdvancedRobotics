import numpy as np
import matplotlib.pyplot as plt

aruco = np.load("traj_aruco_world.npy")       # (N,3) meters
vo    = np.load("traj.npy")     # (N,3) arbitrary
#aruco = -aruco  # flip all axes
#vo[:, 0] *= -1   # flip Y only
#vo[:, 2] *= -1   # flip Y only

# Use same length
N = min(len(aruco), len(vo))
aruco = aruco[:N]
vo = vo[:N]

# ---- 1) scale VO to meters (median step ratio) ----
d_ar = np.linalg.norm(np.diff(aruco, axis=0), axis=1)
d_vo = np.linalg.norm(np.diff(vo, axis=0), axis=1)

d_ar = d_ar[d_ar > 1e-9]
d_vo = d_vo[d_vo > 1e-9]

s = np.median(d_ar) / np.median(d_vo)
vo_s = vo * s
print("Scale:", s)

# ---- 2) rigid alignment (rotation + translation) ----
def kabsch_align(A, B):
    # A,B: (N,3). Find R,t minimizing ||(A R + t) - B||
    Ac = A - A.mean(axis=0)
    Bc = B - B.mean(axis=0)

    H = Ac.T @ Bc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # force proper rotation (no reflection)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = B.mean(axis=0) - A.mean(axis=0) @ R
    return R, t

R, t = kabsch_align(vo_s, aruco)
vo_fit = vo_s @ R + t

# ---- 3) plot ----
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

ax.plot(aruco[:,0], aruco[:,1], aruco[:,2], label="ArUco (m)")
ax.plot(vo_fit[:,0], vo_fit[:,1], vo_fit[:,2], label="VO aligned (m)")

# 🔵 mark ArUco start
ax.scatter(
    aruco[0,0], aruco[0,1], aruco[0,2],
    s=120, marker="o", label="ArUco start"
)

# 🔴 mark VO start
ax.scatter(
    vo_fit[0,0], vo_fit[0,1], vo_fit[0,2],
    s=120, marker="^", label="VO start"
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.legend()
plt.show()
