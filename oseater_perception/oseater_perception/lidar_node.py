"""3D lidar: ground removal, clustering, size filter -> person-sized candidates."""
import array

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from .core import crop_and_remove_ground, person_candidates
from .ros_utils import cloud_to_xyz, delete_all, input_qos, make_detection, marker


class LidarDetector(Node):
    def __init__(self):
        super().__init__('lidar_detector')
        p = lambda name, value: self.declare_parameter(name, value).value
        # lidar optical centre above the ground (0.376 m in the simulation)
        self.sensor_height = p('sensor_height', 0.376)
        self.max_range = p('max_range', 8.0)
        self.half_fov = p('half_fov_deg', 82.0)
        self.radius = p('cluster_radius', 0.25)
        self.min_points = p('min_points', 20)
        self.pub = self.create_publisher(Detection3DArray, '/perception/lidar/candidates', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/perception/lidar/markers', 10)
        self.cloud_pub = self.create_publisher(
            PointCloud2, '/perception/lidar/obstacle_points', qos_profile_sensor_data)
        # set false for a driver that publishes best effort
        self.create_subscription(PointCloud2, '/lidar_points', self.on_cloud,
                                 input_qos(p('reliable_input', True)))

    def on_cloud(self, msg):
        xyz = crop_and_remove_ground(cloud_to_xyz(msg), self.sensor_height,
                                     max_range=self.max_range, half_fov_deg=self.half_fov)
        found = person_candidates(xyz, self.sensor_height, radius=self.radius,
                                  min_points=self.min_points)
        out = Detection3DArray(header=msg.header)
        markers = delete_all(msg.header)
        for i, c in enumerate(found):
            out.detections.append(make_detection(
                msg.header, 'candidate', 1.0, c['centre'], c['size']))
            markers.markers.append(marker(
                msg.header, 'candidate', i, Marker.CUBE, c['box_centre'],
                c['size'].clip(0.05), (1.0, 0.8, 0.0, 0.25)))
        self.pub.publish(out)
        self.marker_pub.publish(markers)

        cloud = PointCloud2(header=msg.header, height=1, width=len(xyz), is_dense=True,
                            point_step=12, row_step=12 * len(xyz))
        cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                        for i, n in enumerate('xyz')]
        # array.array skips rclpy's slow byte-by-byte check of plain bytes
        cloud.data = array.array('B', xyz.astype('<f4').tobytes())
        self.cloud_pub.publish(cloud)


def main():
    rclpy.init()
    try:
        rclpy.spin(LidarDetector())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
