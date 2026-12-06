#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 1041 ]
# Author List:		[ Harsha Vardhan ]
# Filename:		    task3A_perception.py
# Functions:        [ detect_ores, depthimagecb, colorimagecb, caminfocb, process_image]
# Nodes:		    Add your publishing and subscribing node
#                   Example:
#			        Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw]


################### IMPORT MODULES #######################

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


##################### TASK CONSTANTS #######################

# Two ores of each type are spawned - six in all - told apart by an id of 1 or 2.
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore', 'ore_package']

# The RealSense topics. The depth image is ALIGNED to the colour image.
color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

# The parent frame every ore transform is published against.
base_frame = 'base_link'


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Description:    Function to detect the ores present in a colour image frame and
                    return the pixel location and the type of each one found.

    Args:
        image                   (Image):    Input colour image frame received from the camera topic

    Returns:
        center_ore_list         (list):     Center pixel (cX, cY) of every ore detected in the frame
        ore_type_list           (list):     Type of each ore detected, taken from 'ore_types'
    '''

    ############ Function VARIABLES ############

    # ->  You can remove these variables if needed. These are just for suggestions to let you get started

    center_ore_list = []
    ore_type_list = []

    ############ ADD YOUR CODE HERE ############

    hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # For vanadinite
    lower_orange = np.array([7, 225, 225])
    upper_orange = np.array([15, 255, 255])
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

    # For azurite
    lower_blue = np.array([97, 190, 150])
    upper_blue = np.array([112, 255, 255])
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

    # For malachite
    lower_green = np.array([65, 180, 180])
    upper_green = np.array([85, 255, 255])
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

    # For ore_package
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


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to detect the ores in the cell and
                    broadcast a transform for each one.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_tf
        '''

        super().__init__('ore_tf_publisher')                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        image_processing_rate = 0.2                                                     # rate of time to process image (seconds)
        self.bridge = CvBridge()                                                        # initialise CvBridge object for image conversion
        self.tf_buffer = tf2_ros.buffer.Buffer()                                        # buffer time used for listening transforms
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)                                    # object as transform broadcaster to send transform wrt some frame_id
        self.timer = self.create_timer(image_processing_rate, self.process_image)       # creating a timer based function which gets called on every 0.2 seconds (as defined by 'image_processing_rate' variable)

        self.cv_image = None                                                            # colour raw image variable (from colorimagecb())
        self.depth_image = None                                                         # depth image variable (from depthimagecb())
        self.cam_info = None                                                            # camera intrinsics variable (from caminfocb())


        self.depth_frame = None

        self.ore_positions = {
            ore_types[0] : [None, None],
            ore_types[1] : [None, None],
            ore_types[2] : [None, None],
            ore_types[3] : [None, None]
        }


    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth camera topic.
                        Use this function to receive the depth image and convert it to a CV2 image.

        Args:
            data (Image):    Input depth image frame received from the aligned depth camera topic

        Returns:
        '''


        depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        self.depth_frame = data.header.frame_id
        self.depth_valid = np.isfinite(depth) & (depth > 0.0)


        if data.encoding == '16UC1':
            depth = depth/1000
        elif data.encoding == '16UC1':
            pass


        self.depth_image = depth    




    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic.
                        Use this function to receive the raw image and convert it to a CV2 image.

        Args:
            data (Image):    Input coloured raw image frame received from the image_raw camera topic

        Returns:
        '''

        self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding = 'bgr8')


    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic.
                        Use this function to receive the camera's intrinsic parameters.

        Args:
            data (CameraInfo):    Camera calibration published by the camera

        Returns:
        '''

        self.cam_info = data
        self.fx = data.k[0]
        self.cx = data.k[2]
        self.fy = data.k[4]
        self.cy = data.k[5]
        self.frame_id = data.header.frame_id
        self.stamp = data.header.stamp



    def process_image(self):
        '''
        Description:    Timer function used to detect the ores and publish a transform for
                        each one on its estimated position.

        Args:
        Returns:
        '''


        if self.cam_info is None or self.cv_image is None or self.depth_image is None:
            return

        self.found = []       # Stores ores detected in this iteration of function

        ore_list, type_list = detect_ores(self.cv_image)

        for i in range(len(type_list)):

            # data extraction from detect ores
            ore_type = type_list[i]
            cX, cY = ore_list[i]


            patch = self.depth_image[cY-4:cY+5, cX-4:cX+5]
            valid = np.median(patch[np.isfinite(patch) & (patch > 0.0)])

            if valid.size == 0:
                continue

            z = float(np.median(valid))


            x = (cX - self.cx) * z / self.fx
            y = (cY - self.cy) * z / self.fy

            try:
                tf = self.tf_buffer.lookup_transform(
                    base_frame,
                    self.frame_id,
                    rclpy.time.Time()
                )

            except TransformException as ex:
                return

            # point creation
            point = PointStamped()
            point.header.stamp = self.stamp
            point.header.frame_id = self.frame_id

            point.point.x = x
            point.point.y = y
            point.point.z = z

            p = do_transform_point(point, tf)

            ore_id = 2 if ore_type in self.found else 1 #id initializer
            self.found.append(ore_type)

            self.ore_positions[ore_type][ore_id - 1] = (cX, cY)

            #Message creation and publishing

            t = TransformStamped()
            t.header.frame_id = 'base_link'
            t.child_frame_id = f'{ore_type}_{ore_id}' if ore_type != 'ore_package' else f'{ore_type}'
            t.header.stamp = self.get_clock().now().to_msg()

            t.transform.translation.x = float(p.point.x)
            t.transform.translation.y = float(p.point.y)
            t.transform.translation.z = float(p.point.z)

            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
            t.transform.rotation.w = 1.0

            self.br.sendTransform(t)
        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the ore_tf
                    class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ore_tf_process')                      # creating ROS node

    node.get_logger().info('Node created: Ore tf process')          # logging information

    ore_tf_class = ore_tf()                                         # creating a new object for class 'ore_tf'

    rclpy.spin(ore_tf_class)                                        # spining on the object to make it alive in ROS 2 DDS

    ore_tf_class.destroy_node()                                     # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()