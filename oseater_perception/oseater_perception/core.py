"""Perception maths with no ROS dependency, so it can be unit tested."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- lidar
def crop_and_remove_ground(xyz, sensor_height, ground_margin=0.08, max_range=8.0,
                           half_fov_deg=82.0, max_height=2.3):
    """Keep finite, non-ground points ahead of the robot. Assumes flat ground."""
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    x, y, z = xyz.T
    height = z + sensor_height
    keep = ((np.hypot(x, y) < max_range)
            & (np.abs(np.arctan2(y, x)) < np.radians(half_fov_deg))
            & (height > ground_margin) & (height < max_height))
    return xyz[keep]


def voxel_downsample(xyz, size):
    if len(xyz) == 0:
        return xyz, np.zeros(0, int)
    keys = np.floor(xyz / size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse)
    out = np.stack([np.bincount(inverse, xyz[:, i]) / counts for i in range(3)], axis=1)
    return out, counts


def euclidean_clusters(xyz, radius):
    """Label points so that neighbours closer than `radius` (in 3D) share a label."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, int)
    pairs = cKDTree(xyz).query_pairs(radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def person_candidates(xyz, sensor_height, voxel=0.05, radius=0.25, min_points=20,
                      width=(0.08, 1.2), top=(0.35, 2.2), max_bottom=0.8):
    """Clusters whose size could be a person. Shape alone cannot prove it is one."""
    small, counts = voxel_downsample(xyz, voxel)
    labels = euclidean_clusters(small, radius)
    out = []
    for label in np.unique(labels):
        member = labels == label
        pts = small[member]
        n_raw = int(counts[member].sum())
        if n_raw < min_points:
            continue
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        size = hi - lo
        footprint = max(size[0], size[1])
        h_top, h_bottom = hi[2] + sensor_height, lo[2] + sensor_height
        if not (width[0] <= footprint <= width[1] and top[0] <= h_top <= top[1]
                and h_bottom <= max_bottom):
            continue
        centre = np.average(pts, axis=0, weights=counts[member])
        out.append({'centre': centre, 'box_centre': (lo + hi) / 2, 'size': size,
                    'points': n_raw})
    return out


# ---------------------------------------------------------------- RGB-D
def locate_from_mask(depth, mask, fx, fy, cx, cy, near=0.2, far=15.0, min_pixels=30):
    """3D position (optical frame) of the object under `mask`, or None."""
    v, u = np.nonzero(mask)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > near) & (z < far)
    if ok.sum() < min_pixels:
        return None
    u, v, z = u[ok], v[ok], z[ok]
    z_med = np.median(z)
    body = np.abs(z - z_med) < 0.5          # drop background seen through gaps
    u, v, z = u[body], v[body], z[body]
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    lo, hi = np.percentile(pts, [2, 98], axis=0)
    centre = np.array([(np.median(u) - cx) * z_med / fx,
                       (np.median(v) - cy) * z_med / fy, z_med])
    return centre, hi - lo


# ---------------------------------------------------------------- frames
def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- fusion
def associate(a, b, gate):
    """Greedy nearest-neighbour matching of 2D positions. Returns {index_a: index_b}."""
    pairs = sorted((float(np.linalg.norm(np.subtract(p, q))), i, j)
                   for i, p in enumerate(a) for j, q in enumerate(b))
    result, used = {}, set()
    for dist, i, j in pairs:
        if dist <= gate and i not in result and j not in used:
            result[i] = j
            used.add(j)
    return result


class Track:
    """Constant-velocity Kalman filter for one person: state [x, y, vx, vy]."""

    def __init__(self, track_id, xy, stamp):
        self.id = track_id
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([0.1, 0.1, 1.0, 1.0])
        self.stamp = stamp              # time of the filter state
        self.confirmed_at = stamp       # last time the camera saw this person
        self.updated_at = stamp         # last time any sensor saw this person
        self.hits = 1

    def predict(self, stamp, accel_std=1.5):
        dt = max(0.0, stamp - self.stamp)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * accel_std ** 2
        self.stamp = max(self.stamp, stamp)

    def correct(self, xy, std):
        H = np.eye(2, 4)
        S = H @ self.P @ H.T + np.eye(2) * std ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(xy) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P


class PersonTracker:
    """Rule: the camera creates and confirms people; the lidar can only keep them alive."""

    def __init__(self, gate=0.9, max_age=1.5, max_lidar_only=2.0, min_hits=3):
        self.gate, self.max_age = gate, max_age
        self.max_lidar_only, self.min_hits = max_lidar_only, min_hits
        self.tracks, self.next_id = [], 1

    def camera_update(self, stamp, detections):
        """detections: list of (xy, measurement_std)."""
        for t in self.tracks:
            t.predict(stamp)
        match = associate([d[0] for d in detections], [t.x[:2] for t in self.tracks], self.gate)
        for i, (xy, std) in enumerate(detections):
            if i in match:
                t = self.tracks[match[i]]
                t.correct(xy, std)
                t.hits += 1
                t.confirmed_at = t.updated_at = max(t.updated_at, stamp)
            else:
                self.tracks.append(Track(self.next_id, xy, stamp))
                self.next_id += 1

    def lidar_update(self, stamp, positions, camera_gap=0.5):
        """Use lidar clusters only for people the camera has recently stopped seeing."""
        stale = [t for t in self.tracks
                 if t.hits >= self.min_hits
                 and camera_gap < stamp - t.confirmed_at <= self.max_lidar_only]
        if not stale:
            return
        for t in stale:
            t.predict(stamp)
        match = associate([t.x[:2] for t in stale], positions, self.gate * 0.6)
        for i, j in match.items():
            stale[i].correct(positions[j], 0.15)
            stale[i].updated_at = stamp

    def people(self, now):
        self.tracks = [t for t in self.tracks
                       if now - t.updated_at <= self.max_age
                       and now - t.confirmed_at <= self.max_lidar_only + self.max_age]
        return [t for t in self.tracks if t.hits >= self.min_hits]


def safety_zone(positions, front_x=0.67, half_width=1.0, stop=1.5, slow=3.0):
    """Zone from people in a corridor ahead; distance is measured from the robot's front."""
    zone, nearest = 'CLEAR', None
    for x, y in positions:
        ahead = x - front_x
        if ahead < -0.3 or abs(y) > half_width:
            continue
        d = max(ahead, 0.0)
        nearest = d if nearest is None else min(nearest, d)
    if nearest is not None and nearest < slow:
        zone = 'STOP' if nearest < stop else 'SLOW'
    return zone, nearest
