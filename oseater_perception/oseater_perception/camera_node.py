"""RGB-D camera: YOLO segmentation finds people, depth under the mask gives 3D position."""
import array
import os

import cv2
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection3DArray

from .core import locate_from_mask
from .ros_utils import image_to_array, input_qos, make_detection

PERSON_CLASS = 0   # COCO


class CameraDetector(Node):
    def __init__(self):
        super().__init__('camera_detector')
        p = lambda name, value: self.declare_parameter(name, value).value
        model = os.path.expanduser(p('model', '~/.cache/oseater_perception/yolov8n-seg.pt'))
        self.conf = p('confidence', 0.5)
        self.imgsz = p('image_size', 480)
        device = p('device', 'auto')

        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise SystemExit(
                f'camera_detector needs ultralytics and torch ({exc}). '
                'See the oseater_perception README.')
        if device == 'auto':
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.device = device
        os.makedirs(os.path.dirname(model) or '.', exist_ok=True)
        self.model = YOLO(model)      # downloads the weights on first use
        self.get_logger().info(f'YOLO model {model} on {device}')

        self.info = None
        self.pub = self.create_publisher(Detection3DArray, '/perception/camera/detections', 10)
        # reliable publisher: works with both reliable and best-effort viewers
        self.image_pub = self.create_publisher(Image, '/perception/camera/image', 2)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        # newest frame only, so latency stays low when inference is slower than the camera;
        # set reliable_input false for a driver that publishes best effort
        newest = input_qos(p('reliable_input', True))
        subs = [Subscriber(self, Image, '/camera/image', qos_profile=newest),
                Subscriber(self, Image, '/camera/depth_image', qos_profile=newest)]
        self.sync = ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.05)
        self.sync.registerCallback(self.on_images)

    def on_info(self, msg):
        self.info = msg

    def on_images(self, rgb_msg, depth_msg):
        if self.info is None:
            return
        rgb = image_to_array(rgb_msg)
        if rgb_msg.encoding == 'bgr8':
            rgb = rgb[:, :, ::-1]
        depth = image_to_array(depth_msg)
        if depth.shape != rgb.shape[:2]:
            self.get_logger().error('depth must be aligned to the colour image',
                                    throttle_duration_sec=5.0)
            return
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        result = self.model.predict(bgr, classes=[PERSON_CLASS], conf=self.conf,
                                    imgsz=self.imgsz, device=self.device,
                                    retina_masks=True, verbose=False)[0]

        k = self.info.k
        out = Detection3DArray(header=depth_msg.header)
        canvas = bgr.copy()
        masks = [] if result.masks is None else result.masks.data.cpu().numpy()
        for box, score, mask in zip(result.boxes.xyxy.cpu().numpy(),
                                    result.boxes.conf.cpu().numpy(), masks):
            h, w = mask.shape
            x1, y1, x2, y2 = box.astype(int)
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            # work inside the box only: the mask is empty outside it
            inside = (mask[y1:y2, x1:x2] > 0.5).astype(np.uint8)
            # shrink the mask so edge pixels do not pick up background depth
            core_mask = np.zeros((h, w), np.uint8)
            core_mask[y1:y2, x1:x2] = cv2.erode(inside, np.ones((5, 5), np.uint8))
            found = locate_from_mask(depth, core_mask, k[0], k[4], k[2], k[5])
            patch = canvas[y1:y2, x1:x2]
            patch[inside > 0] = (0.6 * patch[inside > 0] + np.array([0, 100, 0])).astype(np.uint8)
            label = f'person {score:.2f}'
            if found is not None:
                centre, size = found
                label += f'  {centre[2]:.1f} m'
                out.detections.append(make_detection(
                    depth_msg.header, 'person', score, centre, size.clip(0.05)))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(canvas, label, (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 90, 0), 2, cv2.LINE_AA)
        self.pub.publish(out)           # also when empty: it shows the camera is alive

        img = Image(header=rgb_msg.header, height=canvas.shape[0], width=canvas.shape[1],
                    encoding='bgr8', step=canvas.shape[1] * 3)
        # array.array skips rclpy's slow byte-by-byte check of plain bytes
        img.data = array.array('B', canvas.tobytes())
        self.image_pub.publish(img)


def main():
    rclpy.init()
    try:
        rclpy.spin(CameraDetector())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
