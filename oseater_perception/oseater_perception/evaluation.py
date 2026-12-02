"""Ground truth and accuracy metrics for the walking-person benchmark. No ROS imports."""
import math
import xml.etree.ElementTree as ET

import numpy as np


class ActorTrajectory:
    """Position of a scripted Gazebo actor at a given simulation time.

    Gazebo interpolates the <waypoint> positions with a cubic Hermite spline whose tangents
    follow the Catmull-Rom rule scaled by (1 - tension), as in gz-math's Spline. With the
    default tension of 0 the path can overshoot the waypoints, so a straight-line model is
    wrong near turns. Checked against recorded lidar returns from Gazebo Sim 8.
    """

    def __init__(self, times, points, tension=0.0, loop=True, delay=0.0):
        self.t = np.asarray(times, float)
        self.p = np.asarray(points, float)
        if len(self.t) < 2 or np.any(np.diff(self.t) <= 0):
            raise ValueError('a trajectory needs two or more waypoints with increasing times')
        self.loop, self.delay = loop, delay
        n, scale = len(self.p), 1.0 - tension
        closed = np.allclose(self.p[0], self.p[-1])
        tangents = np.zeros_like(self.p)
        for i in range(n):
            if i == 0:
                before = self.p[n - 2] if closed else self.p[0]
                tangents[i] = 0.5 * scale * (self.p[1] - before)
            elif i == n - 1:
                tangents[i] = tangents[0] if closed else 0.5 * scale * (self.p[i] - self.p[i - 1])
            else:
                tangents[i] = 0.5 * scale * (self.p[i + 1] - self.p[i - 1])
        self.tangents = tangents

    @property
    def period(self):
        return float(self.t[-1])

    def position(self, sim_time):
        """Actor position (x, y, z) in the world frame."""
        t = sim_time - self.delay
        if t <= self.t[0]:
            return self.p[0].copy()
        t = t % self.t[-1] if self.loop else min(t, self.t[-1])
        i = int(np.clip(np.searchsorted(self.t, t, side='right') - 1, 0, len(self.t) - 2))
        s = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        h00, h01 = 2 * s ** 3 - 3 * s ** 2 + 1, -2 * s ** 3 + 3 * s ** 2
        h10, h11 = s ** 3 - 2 * s ** 2 + s, s ** 3 - s ** 2
        return (h00 * self.p[i] + h01 * self.p[i + 1]
                + h10 * self.tangents[i] + h11 * self.tangents[i + 1])


def load_actor_trajectory(world_file, actor_name=None):
    """Read the first scripted trajectory of an actor from an SDF world file."""
    root = ET.parse(world_file).getroot()
    actors = [a for a in root.iter('actor') if actor_name in (None, a.get('name'))]
    if not actors:
        raise ValueError(f'no actor{" named " + actor_name if actor_name else ""} in {world_file}')
    actor = actors[0]
    script = actor.find('script')
    trajectory = None if script is None else script.find('trajectory')
    if trajectory is None:
        raise ValueError(f'actor {actor.get("name")} has no scripted trajectory')
    waypoints = sorted((float(w.findtext('time')), [float(v) for v in w.findtext('pose').split()][:3])
                       for w in trajectory.findall('waypoint'))
    loop = script.findtext('loop', 'true').strip().lower() in ('true', '1')
    return actor.get('name'), ActorTrajectory(
        [w[0] for w in waypoints], [w[1] for w in waypoints],
        tension=float(trajectory.get('tension', '0')), loop=loop,
        delay=float(script.findtext('delay_start', '0')))


class CameraModel:
    """Pinhole camera, for deciding whether a point should be visible in the image."""

    def __init__(self, rotation, translation, k, width, height):
        self.R = np.asarray(rotation, float)       # base -> optical
        self.t = np.asarray(translation, float)
        self.fx, self.fy, self.cx, self.cy = k[0], k[4], k[2], k[5]
        self.width, self.height = width, height

    def sees(self, point, margin=0.03, max_range=8.0):
        x, y, z = self.R @ np.asarray(point, float) + self.t
        if z < 0.2 or math.sqrt(x * x + y * y + z * z) > max_range:
            return False
        u = self.fx * x / z + self.cx
        return margin * self.width <= u <= (1 - margin) * self.width


def in_lidar_view(point_xy, lidar_xy, half_fov_deg, max_range):
    dx, dy = point_xy[0] - lidar_xy[0], point_xy[1] - lidar_xy[1]
    return (math.hypot(dx, dy) < max_range
            and abs(math.degrees(math.atan2(dy, dx))) < half_fov_deg)


def error_stats(errors):
    e = np.asarray(errors, float)
    if e.size == 0:
        return {'n': 0}
    return {'n': int(e.size), 'median_m': float(np.median(e)), 'mean_m': float(e.mean()),
            'p95_m': float(np.percentile(e, 95)), 'rmse_m': float(np.sqrt(np.mean(e ** 2))),
            'max_m': float(e.max())}


def _nearest(truth_xy, points):
    if not points:
        return None, math.inf
    d = [math.dist(truth_xy, p) for p in points]
    i = int(np.argmin(d))
    return i, d[i]


def score_detections(frames, gate):
    """Per-frame detections against one person.

    frames: list of (person_expected, truth_xy, [xy, ...]). A detection within `gate` of the
    person is a hit. When the person is not expected (outside the field of view) a hit is
    ignored rather than counted as false.
    """
    hits = misses = false = 0
    errors = []
    for expected, truth, points in frames:
        i, d = _nearest(truth, points)
        hit = i is not None and d <= gate
        false += len(points) - (1 if hit else 0)
        if expected:
            if hit:
                hits += 1
                errors.append(d)
            else:
                misses += 1
    expected_frames = hits + misses
    return {'frames': len(frames), 'frames_with_person': expected_frames,
            'found': hits, 'recall': hits / expected_frames if expected_frames else None,
            'false_detections': false,
            'precision': hits / (hits + false) if hits + false else None,
            'false_per_frame': false / len(frames) if frames else None,
            'error': error_stats(errors)}


def score_tracks(samples, gate):
    """Multi-object tracking scores (CLEAR MOT) for one ground-truth person.

    samples: list of (person_expected, truth_xy, [(track_id, xy), ...]).
    MOTA = 1 - (misses + false tracks + ID switches) / ground-truth instances.
    MOTP here is the mean position error of matched tracks, in metres.
    """
    gt = hits = misses = false = switches = 0
    errors, ids = [], set()
    last_id = None
    for expected, truth, tracks in samples:
        i, d = _nearest(truth, [p for _, p in tracks])
        hit = i is not None and d <= gate
        false += len(tracks) - (1 if hit else 0)
        if not expected:
            continue
        gt += 1
        if hit:
            hits += 1
            errors.append(d)
            track_id = tracks[i][0]
            if last_id is not None and track_id != last_id:
                switches += 1
            last_id = track_id
            ids.add(track_id)
        else:
            misses += 1
    return {'samples': len(samples), 'person_visible': gt, 'tracked': hits,
            'recall': hits / gt if gt else None, 'missed': misses, 'false_tracks': false,
            'id_switches': switches, 'track_ids': sorted(ids),
            'mota': 1 - (misses + false + switches) / gt if gt else None,
            'motp_m': float(np.mean(errors)) if errors else None,
            'error': error_stats(errors)}


ZONES = ('CLEAR', 'SLOW', 'STOP')


def score_zones(pairs, sample_period):
    """pairs: list of (expected_zone, reported_zone)."""
    confusion = {e: {} for e in ZONES}
    for expected, reported in pairs:
        row = confusion.setdefault(expected, {})
        row[reported] = row.get(reported, 0) + 1
    correct = sum(1 for e, r in pairs if e == r)
    missed_stop = sum(1 for e, r in pairs if e == 'STOP' and r != 'STOP')
    false_stop = sum(1 for e, r in pairs if e != 'STOP' and r == 'STOP')
    stop_expected = sum(1 for e, _ in pairs if e == 'STOP')
    return {'samples': len(pairs), 'correct': correct,
            'accuracy': correct / len(pairs) if pairs else None,
            'stop_expected_s': stop_expected * sample_period,
            'missed_stop_s': missed_stop * sample_period,
            'false_stop_s': false_stop * sample_period,
            'confusion': confusion}
