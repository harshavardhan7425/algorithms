
#!/usr/bin/env python3

import rclpy
import sys
import cv2
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import PointStamped
from tf2_geometry_msgs import do_transform_point
from tf2_ros import TransformException

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore', 'ore_package']

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

base_frame = 'base_link'


def detect_ores(image):

    center_ore_list = []
    ore_type_list = []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_orange = np.array([5, 90, 60])
    upper_orange = np.array([20, 255, 255])
    mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

    contours, hierarchy = cv2.findContours(
        mask_orange,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)

            cx = x + w // 2
            cy = y + h // 2

            center_ore_list.append((cx, cy))
            ore_type_list.append(ore_types[2])

    lower_blue = np.array([95, 50, 30])
    upper_blue = np.array([120, 255, 180])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    contours, hierarchy = cv2.findContours(
        mask_blue,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)

            cx = x + w // 2
            cy = y + h // 2

            center_ore_list.append((cx, cy))
            ore_type_list.append(ore_types[0])

    lower_green = np.array([65, 50, 30])
    upper_green = np.array([95, 255, 180])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    contours, hierarchy = cv2.findContours(
        mask_green,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)

            cx = x + w // 2
            cy = y + h // 2

            center_ore_list.append((cx, cy))
            ore_type_list.append(ore_types[1])

    lower_pink = np.array([150, 200, 200])
    upper_pink = np.array([160, 255, 255])
    mask_pink = cv2.inRange(hsv, lower_pink, upper_pink)

    contours, hierarchy = cv2.findContours(
        mask_pink,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)

            cx = x + w // 2
            cy = y + h // 2

            center_ore_list.append((cx, cy))
            ore_type_list.append(ore_types[3])

    return center_ore_list, ore_type_list


class ore_tf(Node):

    def __init__(self):

        super().__init__('ore_tf_publisher')

        self.color_cam_sub = self.create_subscription(
            Image, color_topic, self.colorimagecb, 10
        )

        self.depth_cam_sub = self.create_subscription(
            Image, depth_topic, self.depthimagecb, 10
        )

        self.cam_info_sub = self.create_subscription(
            CameraInfo, camera_info_topic, self.caminfocb, 10
        )

        image_processing_rate = 0.2
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)
        self.timer = self.create_timer(
            image_processing_rate, self.process_image
        )

        self.cv_image = None
        self.depth_image = None
        self.cam_info = None
        self.depth_frame = None

        self.ore_positions = {
            ore_types[0]: [None, None],
            ore_types[1]: [None, None],
            ore_types[2]: [None, None],
            ore_types[3]: [None, None]
        }

    def depthimagecb(self, data):

        depth = self.bridge.imgmsg_to_cv2(
            data, desired_encoding='passthrough'
        )

        self.depth_frame = data.header.frame_id

        if data.encoding == '16UC1':
            depth = depth.astype(np.float32) / 1000.0
        elif data.encoding == '32FC1':
            depth = depth.astype(np.float32)

        self.depth_image = depth

    def colorimagecb(self, data):

        self.cv_image = self.bridge.imgmsg_to_cv2(
            data, desired_encoding='bgr8'
        )

    def caminfocb(self, data):

        self.cam_info = data

        self.fx = data.k[0]
        self.cx = data.k[2]
        self.fy = data.k[4]
        self.cy = data.k[5]

        self.frame_id = data.header.frame_id
        self.stamp = data.header.stamp

    def process_image(self):

        if (self.cam_info is None or
                self.cv_image is None or
                self.depth_image is None):
            return

        self.found = []

        ore_list, type_list = detect_ores(self.cv_image)

        for i in range(len(type_list)):

            ore_type = type_list[i]
            cX, cY = ore_list[i]

            patch = self.depth_image[
                max(0, cY-4):min(self.depth_image.shape[0], cY+5),
                max(0, cX-4):min(self.depth_image.shape[1], cX+5)
            ]

            valid = patch[
                np.isfinite(patch) & (patch > 0.0)
            ]

            if valid.size == 0:
                continue

            z = float(np.median(valid))

            if not np.isfinite(z) or z <= 0.0:
                continue

            if not np.all(np.isfinite([
                self.fx, self.fy, self.cx, self.cy
            ])):
                continue

            if self.fx <= 0.0 or self.fy <= 0.0:
                continue

            x = (cX - self.cx) * z / self.fx
            y = (cY - self.cy) * z / self.fy

            try:
                tf = self.tf_buffer.lookup_transform(
                    base_frame,
                    self.frame_id,
                    rclpy.time.Time()
                )

            except TransformException:
                return

            point = PointStamped()
            point.header.stamp = self.stamp
            point.header.frame_id = self.frame_id

            point.point.x = x
            point.point.y = y
            point.point.z = z

            p = do_transform_point(point, tf)

            if not all(np.isfinite(v) for v in [
                p.point.x, p.point.y, p.point.z
            ]):
                continue

            ore_id = 2 if ore_type in self.found else 1
            self.found.append(ore_type)

            self.ore_positions[ore_type][ore_id - 1] = (cX, cY)

            t = TransformStamped()
            t.header.frame_id = 'base_link'
            t.child_frame_id = (
                f'{ore_type}_{ore_id}'
                if ore_type != 'ore_package'
                else f'{ore_type}'
            )

            t.header.stamp = self.get_clock().now().to_msg()

            t.transform.translation.x = float(p.point.x)
            t.transform.translation.y = float(p.point.y)
            t.transform.translation.z = float(p.point.z)

            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
            t.transform.rotation.w = 1.0

            self.br.sendTransform(t)


def main():

    rclpy.init(args=sys.argv)

    node = rclpy.create_node('ore_tf_process')
    node.get_logger().info('Node created: Ore tf process')

    ore_tf_class = ore_tf()

    rclpy.spin(ore_tf_class)

    ore_tf_class.destroy_node()
    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()
