"""Fuse camera and lidar detections, track people and report a safety zone.

Runs on message time: outputs are published for every camera frame and stamped with it.
The node needs no clock, so it is started without sim time. In Gazebo /clock arrives about
a thousand times per simulated second, and handling it costs a Python node a large share
of a CPU thread.
"""
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Header, String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from .core import PersonTracker, associate, safety_zone
from .ros_utils import (delete_all, detection_position, make_detection, marker,
                        stamp_to_sec, transform_points)

ZONE_COLOURS = {'CLEAR': (0.2, 1.0, 0.2, 1.0), 'SLOW': (1.0, 0.8, 0.0, 1.0),
                'STOP': (1.0, 0.1, 0.1, 1.0)}


class PersonFusion(Node):
    def __init__(self):
        super().__init__('person_fusion')
        p = lambda name, value: self.declare_parameter(name, value).value
        self.base = p('base_frame', 'base_link')
        self.gate = p('fusion_gate', 0.7)
        self.max_dt = p('max_time_difference', 0.15)
        self.front_x = p('robot_front_x', 0.67)
        self.half_width = p('corridor_half_width', 1.0)
        self.stop_d = p('stop_distance', 1.5)
        self.slow_d = p('slow_distance', 3.0)
        self.ground_z = p('ground_z', -0.213)   # ground height in base_link
        self.camera_timeout = p('camera_timeout', 1.0)   # wall seconds without a camera frame
        self.tracker = PersonTracker()
        self.lidar_history = deque(maxlen=40)
        self.last_camera_wall = None
        self.last_stamp = None

        self.tf_buffer = Buffer()
        if p('use_dynamic_tf', False):
            self.tf_listener = TransformListener(self.tf_buffer, self)
        else:
            # The sensors are fixed to base_link, so /tf_static is enough. Skipping /tf avoids
            # parsing every wheel and odometry transform.
            static = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(TFMessage, '/tf_static', self.on_tf_static, static)
        self.create_subscription(Detection3DArray, '/perception/lidar/candidates',
                                 self.on_lidar, 10)
        self.create_subscription(Detection3DArray, '/perception/camera/detections',
                                 self.on_camera, 10)
        self.pub = self.create_publisher(Detection3DArray, '/perception/people', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/perception/people_markers', 10)
        self.zone_pub = self.create_publisher(String, '/perception/zone', 10)
        self.create_timer(0.25, self.watchdog)

    def on_tf_static(self, msg):
        for transform in msg.transforms:
            self.tf_buffer.set_transform_static(transform, 'tf_static')

    def to_base(self, msg):
        """Detection positions in the base frame (sensor mounts are fixed)."""
        if not msg.detections:
            return []
        try:
            tf = self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time(),
                                                 timeout=Duration(seconds=0.0))
        except TransformException as exc:
            self.get_logger().warn(f'waiting for TF: {exc}', throttle_duration_sec=5.0)
            return None
        return list(transform_points(tf, [detection_position(d) for d in msg.detections]))

    def on_lidar(self, msg):
        points = self.to_base(msg)
        if points is None:
            return
        stamp = stamp_to_sec(msg.header.stamp)
        xy = [pt[:2] for pt in points]
        self.lidar_history.append((stamp, xy))
        self.tracker.lidar_update(stamp, xy)

    def on_camera(self, msg):
        points = self.to_base(msg)
        if points is None:
            return
        stamp = stamp_to_sec(msg.header.stamp)
        self.last_camera_wall = time.monotonic()
        camera_xy = [pt[:2] for pt in points]
        lidar_xy = []
        if self.lidar_history:
            nearest = min(self.lidar_history, key=lambda item: abs(item[0] - stamp))
            if abs(nearest[0] - stamp) <= self.max_dt:
                lidar_xy = nearest[1]
        match = associate(camera_xy, lidar_xy, self.gate)
        # lidar range is more precise than camera depth on a segmented person
        detections = [(lidar_xy[match[i]], 0.10) if i in match else (xy, 0.25)
                      for i, xy in enumerate(camera_xy)]
        self.tracker.camera_update(stamp, detections)
        self.last_stamp = msg.header.stamp
        self.publish_people(msg.header.stamp, stamp)

    def watchdog(self):
        """Never let CLEAR stand when the camera pipeline has gone quiet."""
        if (self.last_camera_wall is None
                or time.monotonic() - self.last_camera_wall > self.camera_timeout):
            header = Header(stamp=self.last_stamp or Time().to_msg(), frame_id=self.base)
            markers = delete_all(header)
            markers.markers += self.zone_markers(header, 'UNKNOWN', None)
            self.marker_pub.publish(markers)
            self.zone_pub.publish(String(data='UNKNOWN'))

    def zone_markers(self, header, zone, nearest):
        text = zone if nearest is None else f'{zone} {nearest:.2f} m'
        out = [marker(header, 'zone', 0, Marker.TEXT_VIEW_FACING, (0.0, 0.0, 2.3),
                      (0.0, 0.0, 0.38), ZONE_COLOURS.get(zone, (0.7, 0.7, 0.7, 1.0)), text)]
        # the two warning areas on the ground; the one a person is in lights up
        for i, (length, rgb) in enumerate(((self.slow_d, (1.0, 0.8, 0.0)),
                                           (self.stop_d, (1.0, 0.1, 0.1)))):
            lit = zone == 'STOP' or (zone == 'SLOW' and i == 0)
            out.append(marker(
                header, 'area', i, Marker.CUBE,
                (self.front_x + length / 2, 0.0, self.ground_z + 0.01 + 0.005 * i),
                (length, 2 * self.half_width, 0.01), (*rgb, 0.30 if lit else 0.08)))
        return out

    def publish_people(self, stamp, t_now):
        header = Header(stamp=stamp, frame_id=self.base)
        people = self.tracker.people(t_now)
        out = Detection3DArray(header=header)
        markers = delete_all(header)
        positions = []
        for t in people:
            xy = t.x[:2] + t.x[2:] * min(max(t_now - t.stamp, 0.0), 0.5)
            positions.append(xy)
            distance = float(np.hypot(*xy))
            speed = float(np.hypot(*t.x[2:]))       # relative to the robot
            source = 'camera' if t_now - t.confirmed_at < 0.5 else 'lidar only'
            centre = (xy[0], xy[1], self.ground_z + 0.7)
            out.detections.append(make_detection(
                header, 'person', 1.0, centre, (0.6, 0.6, 1.4), str(t.id)))
            markers.markers += [
                marker(header, 'body', t.id, Marker.CYLINDER, centre, (0.6, 0.6, 1.4),
                       (0.1, 0.9, 0.2, 0.35) if source == 'camera' else (0.2, 0.5, 1.0, 0.35)),
                marker(header, 'label', t.id, Marker.TEXT_VIEW_FACING,
                       (xy[0], xy[1], self.ground_z + 1.45), (0.0, 0.0, 0.16),
                       (1.0, 1.0, 1.0, 1.0),
                       f'Person {t.id} | {distance:.1f} m | {speed:.1f} m/s | {source}')]
            if speed > 0.15:
                start = (xy[0], xy[1], self.ground_z + 0.05)
                end = (xy[0] + t.x[2], xy[1] + t.x[3], start[2])
                markers.markers.append(marker(
                    header, 'velocity', t.id, Marker.ARROW, (0, 0, 0), (0.06, 0.14, 0.15),
                    (1.0, 0.4, 0.0, 1.0), points=(start, end)))

        zone, nearest = safety_zone(positions, self.front_x, self.half_width,
                                    self.stop_d, self.slow_d)
        markers.markers += self.zone_markers(header, zone, nearest)
        self.pub.publish(out)
        self.marker_pub.publish(markers)
        self.zone_pub.publish(String(data=zone))


def main():
    rclpy.init()
    try:
        rclpy.spin(PersonFusion())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
