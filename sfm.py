import os, glob, cv2, json, shutil, numpy as np, open3d as o3d
video_path = "bedroom.mp4"
# --------------------------------------------------
# 1. Frame extraction
# --------------------------------------------------
def extract_frames(video_path, out_dir="frames", fps=5, width=960):
    """
    Extract frames using ffmpeg (needs ffmpeg installed in system).
    Rotates upright (transpose=1) for iPhone videos.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    cmd = f'ffmpeg -y -i "{video_path}" -map 0:v:0 -vf "transpose=1,fps={fps},scale={width}:-1" {out_dir}/%06d.png'
    os.system(cmd)
    count = len(glob.glob(os.path.join(out_dir, "*.png")))
    print(f"✅ Extracted {count} frames to '{out_dir}/'")
    return count

# --------------------------------------------------
# 2. Intrinsics (simple pinhole model)
# --------------------------------------------------
def make_K(w, h, f_scale=0.9):
    f = f_scale * max(w, h)
    return np.array([[f,0,w/2],[0,f,h/2],[0,0,1]], dtype=np.float64)

# --------------------------------------------------
# 3. Feature detection and matching
# --------------------------------------------------
orb = cv2.ORB_create(nfeatures=4000)
bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

def detect_features(img_gray):
    kps = orb.detect(img_gray, None)
    kps, desc = orb.compute(img_gray, kps)
    pts = np.array([k.pt for k in kps], dtype=np.float64) if kps else np.empty((0,2))
    return pts, desc

def match_features(d1, d2, ratio=0.75):
    if d1 is None or d2 is None: return np.empty((0,2), int)
    matches = []
    for m,n in bf.knnMatch(d1, d2, k=2):
        if m.distance < ratio * n.distance:
            matches.append((m.queryIdx, m.trainIdx))
    return np.array(matches, int)

# --------------------------------------------------
# 4. Pose estimation & triangulation
# --------------------------------------------------
def essential_pose(p1, p2, K):
    if len(p1) < 8: return None, None, None
    E, _ = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    if E is None: return None, None, None
    _, R, t, mask = cv2.recoverPose(E, p1, p2, K)
    inl = mask.ravel().astype(bool)
    return R, t, inl

def triangulate_points(p1, p2, K, R, t):
    if len(p1) < 8: return np.empty((0,3))
    P1 = K @ np.hstack([np.eye(3), np.zeros((3,1))])
    P2 = K @ np.hstack([R, t])
    X = cv2.triangulatePoints(P1, P2, p1.T, p2.T)
    return (X[:3] / X[3]).T

# --------------------------------------------------
# 5. SfM pipeline
# --------------------------------------------------
def run_sfm(frames_dir="frames", out_dir="output", min_matches=80):
    imgs = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    assert len(imgs) >= 2, "Need at least 2 frames extracted."

    w, h = cv2.imread(imgs[0]).shape[1::-1]
    K = make_K(w, h)

    # --- initialize with first pair ---
    I1, I2 = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY) for f in imgs[:2]]
    p1, d1 = detect_features(I1)
    p2, d2 = detect_features(I2)
    m12 = match_features(d1, d2)
    R, t, inl = essential_pose(p1[m12[:,0]], p2[m12[:,1]], K)
    if R is None: raise RuntimeError("Failed to compute initial pose.")
    pts3d = triangulate_points(p1[m12[:,0]][inl], p2[m12[:,1]][inl], K, R, t)
    poses = [(np.eye(3), np.zeros((3,1))), (R, t)]
    prev_pts, prev_desc = p2, d2

    # --- incremental reconstruction ---
    for i, path in enumerate(imgs[2:], 2):
        cur = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
        pts, desc = detect_features(cur)
        m = match_features(prev_desc, desc)
        if len(m) < min_matches: 
            prev_pts, prev_desc = pts, desc
            continue

        a, b = prev_pts[m[:,0]], pts[m[:,1]]
        E, _ = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
        if E is None: continue
        _, Rrel, trel, inlE = cv2.recoverPose(E, a, b, K)
        inlE = inlE.ravel().astype(bool)
        if inlE.sum() < 8: continue

        Rg = Rrel @ poses[-1][0]
        tg = poses[-1][1] + poses[-1][0] @ trel
        poses.append((Rg, tg))

        Xnew = triangulate_points(a[inlE], b[inlE], K, Rrel, trel)
        pts3d = np.vstack([pts3d, Xnew])

        prev_pts, prev_desc = pts, desc
        if i % 10 == 0:
            print(f"[{i}/{len(imgs)}] poses={len(poses)} points={len(pts3d)}")

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "points.npy"), pts3d)
    print(f"✅ Saved {len(poses)} poses, {len(pts3d)} 3D points.")
    return K, poses, pts3d

# --------------------------------------------------
# 6. Visualization with Open3D
# --------------------------------------------------
def numpy_to_pcd(xyz, stride=2, clip=100):
    P = np.asarray(xyz, np.float32)
    P = P[np.isfinite(P).all(1)]
    P = P[np.abs(P).max(1) < clip]
    P = P[::stride]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P)
    return pcd

def draw_cameras(poses, step=5, scale=0.3):
    cams = []
    for i, (R, t) in enumerate(poses):
        if i % step: continue
        C = (-R.T @ t).ravel()
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(scale)
        axes.translate(C)
        cams.append(axes)
    return cams

def visualize_open3d(pts3d, poses):
    pcd = numpy_to_pcd(pts3d, stride=2, clip=100)
    cams = draw_cameras(poses)
    o3d.visualization.draw_geometries([pcd, *cams])

# --------------------------------------------------
# 7. Main
# --------------------------------------------------
if __name__ == "__main__":
    video = "bedroom.mp4"
    extract_frames(video, "frames", fps=5, width=960)
    K, poses, pts3d = run_sfm("frames", "output", min_matches=80)
    visualize_open3d(pts3d, poses)
