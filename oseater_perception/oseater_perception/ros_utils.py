import numpy as np
from geometry_msgs.msg import Point
from rclpy.qos import QoSProfile, ReliabilityPolicy
from vision_msgs.msg import Detection3D, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from .core import quat_to_matrix


def input_qos(reliable):
    """Newest-only queue. Reliable avoids silently losing large images and clouds."""
    policy = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
    return QoSProfile(depth=1, reliability=policy)


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def cloud_to_xyz(msg):
    offsets = {f.name: f.offset for f in msg.fields}
    dtype = np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                      'offsets': [offsets[n] for n in 'xyz'], 'itemsize': msg.point_step})
    arr = np.frombuffer(bytes(msg.data), dtype=dtype)
    return np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float64)


def image_to_array(msg):
    """sensor_msgs/Image to numpy without cv_bridge (avoids NumPy version clashes)."""
    kinds = {'rgb8': (np.uint8, 3), 'bgr8': (np.uint8, 3),
             '32FC1': (np.float32, 1), '16UC1': (np.uint16, 1)}
    if msg.encoding not in kinds:
        raise ValueError(f'unsupported image encoding {msg.encoding}')
    dtype, channels = kinds[msg.encoding]
    row = msg.step // np.dtype(dtype).itemsize
    arr = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, row)
    arr = arr[:, :msg.width * channels]
    if channels == 3:
        arr = arr.reshape(msg.height, msg.width, 3)
    if msg.encoding == '16UC1':                      # real depth cameras: millimetres
        arr = arr.astype(np.float32) / 1000.0
        arr[arr == 0] = np.nan
    return arr


def transform_points(tf, points):
    q, t = tf.transform.rotation, tf.transform.translation
    return np.asarray(points) @ quat_to_matrix(q.x, q.y, q.z, q.w).T + [t.x, t.y, t.z]


def make_detection(header, class_id, score, centre, size, det_id=''):
    det = Detection3D()
    det.header = header
    if hasattr(det, 'id'):
        det.id = det_id
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = class_id
    hyp.hypothesis.score = float(score)
    for pose in (hyp.pose.pose, det.bbox.center):
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in centre)
        pose.orientation.w = 1.0
    det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = (float(v) for v in size)
    det.results.append(hyp)
    return det


def detection_position(det):
    p = det.bbox.center.position
    return [p.x, p.y, p.z]


def delete_all(header):
    m = Marker(header=header, action=Marker.DELETEALL)
    return MarkerArray(markers=[m])


def marker(header, ns, marker_id, kind, position, scale, rgba, text='', points=()):
    m = Marker(header=header, ns=ns, id=marker_id, type=kind, action=Marker.ADD, text=text)
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in position)
    m.pose.orientation.w = 1.0
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
    m.color.r, m.color.g, m.color.b, m.color.a = (float(v) for v in rgba)
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
    m.lifetime.nanosec = 600_000_000
    return m
