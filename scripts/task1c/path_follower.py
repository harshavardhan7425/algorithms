#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1C of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 1041 ]
# Author List:		[ Harsha Vardhan, Yaswanth Satwik, Shankar Manik, Naga Anirudh]
# Filename:		    path_follower.py
# Functions:        [ pathcb, odomcb, scancb, process_navigation ]
# Nodes:		    Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom, /scan ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
import numpy as np

# imports for writing QoS profile
from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from rclpy.qos import HistoryPolicy
from rclpy.qos import DurabilityPolicy

#For transformation from laser to base_footprint
from tf_transformations import euler_from_quaternion
import tf2_ros
from geometry_msgs.msg import PointStamped
from tf2_geometry_msgs import do_transform_point

##################### TASK CONSTANTS #######################

# The route is published here ONCE, before your node starts, and held for late
# subscribers. An ordinary subscription waits forever for a message already sent.
path_topic = '/ebot_path'

odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic = '/cmd_vel'

# What /cmd_vel accepts. The base clips anything beyond these, and clipping one of the
# two changes their ratio - which is the arc the base actually drives.
max_linear_mps = 0.5
max_angular_rps = 1.0

QoS_path_sub = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL
)


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the eBot along the route
                    published on /ebot_path, through its waypoints, in order.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        # ->  NOTE: The subscription to 'path_topic' below uses the default settings and will
        #           NEVER receive the route - see the INSTRUCTIONS in 'pathcb' and fix it there.
        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, QoS_path_sub)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)                      # the eBot drives on what you publish here

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.timer = self.create_timer(control_rate, self.process_navigation)           # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.route = []                                                                 # the route to drive (from pathcb())
        self.odom_position = None                                                       # where the base is (from odomcb())
        self.odom_yaw = None
        self.scan_angles = []                                                           # what the lidar sees (from scancb())
        self.scan_distances = []

        ############ ADD YOUR CODE HERE ############

        # INSTRUCTIONS & HELP :

        #	->  Add any variable your controller needs to keep between cycles.
        #       ->  HINT: How far along the route you have got, for a start.

        self.current_waypoint_index = 0

        self.nav_mode = 0                                                               # 0 for pure pursuir and 1 VFH

        # Global variable created to access transform
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        ############################################


    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Use this function to receive the waypoints the eBot has to drive.

        Args:
            data (Path):    The route, as a sequence of poses

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        if data == None or self.route != []:                                            # self.route can only be modified once when data is not None
            return

        self.pose_count = 10                                                           # stores number of poses published by /ebot_path

        for i in range(self.pose_count):                                                             
            self.route.append(data.poses[i].pose.position)                              # stored information as an array
        return

        ############################################


    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Use this function to receive where the base currently is.

        Args:
            data (Odometry):    Pose and velocity of the base

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.odom_position = data.pose.pose.position                                    # stores x, y, z co-ordinated
        self.odom_yaw = euler_from_quaternion([                                         # since pitch and roll have no significance, only yaw is stored for further processing
                            data.pose.pose.orientation.x,
                            data.pose.pose.orientation.y,
                            data.pose.pose.orientation.z,
                            data.pose.pose.orientation.w
                        ])[2]

        ############################################


    def scancb(self, data):
        '''
        Description:    Callback function for the lidar topic.
                        Use this function to receive what the lidar currently sees.

        Args:
            data (LaserScan):    One lidar sweep

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # https://docs.ros2.org/latest/api/sensor_msgs/msg/LaserScan.html

        # Initialisation
        scan_angles = []
        scan_distances = []

        # Processing signals from LIDAR data
        for i, value in enumerate(data.ranges):

            distance = (
                value
                if math.isfinite(value)
                and data.range_min <= value <= data.range_max
                else None
            )

            if distance is not None:
                scan_angles.append(
                    data.angle_min + i * data.angle_increment
                )
                scan_distances.append(distance)

        # Extracting x and y co-ordinated for every data point
        scan_x = [scan_distances[i]*math.cos(scan_angles[i]) for i in range(len(scan_angles))]
        scan_y = [scan_distances[i]*math.sin(scan_angles[i]) for i in range(len(scan_angles))]

        transformed_angles = []
        transformed_distances = []

        # Transformation from 'laser' frame to 'base_footprint' frame
        try:
            transform = self.tf_buffer.lookup_transform(
                'base_footprint',
                'laser',
                rclpy.time.Time()
            )
        except tf2_ros.TransformException as ex:
            self.get_logger().warn(
                f"Could not transform laser to base_footprint: {ex}"
            )
            return

        for i in range(len(scan_x)):

            point_lidar = PointStamped()

            point_lidar.header.frame_id = 'laser'
            point_lidar.header.stamp = data.header.stamp

            point_lidar.point.x = scan_x[i]
            point_lidar.point.y = scan_y[i]
            point_lidar.point.z = 0.0

            point_base = do_transform_point(
                point_lidar,
                transform
            )

            x_base = point_base.point.x
            y_base = point_base.point.y

            transformed_distance = math.hypot(
                x_base,
                y_base
            )

            transformed_angle = math.atan2(
                y_base,
                x_base
            )

            transformed_distances.append(transformed_distance)
            transformed_angles.append(transformed_angle)

        self.scan_angles = transformed_angles
        self.scan_distances = transformed_distances

        # 2 navigation modes are used, 'Pure Pursuit' and 'VFH' with below ranges of obstacle distances
        if min(self.scan_distances) < 0.6:
            self.nav_mode = 1
        elif min(self.scan_distances) > 0.9:                # 0.6 to 0.9 is left as buffer to eliminate rapid switching problem
            self.nav_mode = 0

        ############################################


    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the route.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Early return if received data is incomplete
        if self.route == [] or self.odom_position == None or self.odom_yaw == None or self.scan_angles == [] or self.scan_distances == []:
            return

        msg = Twist()

        # Continously publishes 0 velocity once last waypoint is reached
        if self.current_waypoint_index == self.pose_count - 1:
            msg.linear.x = 0.0
            msg.angular.z = 0.0
            self.cmd_pub.publish(msg)
            return

        
        x = self.odom_position.x
        y = self.odom_position.y
        yaw = self.odom_yaw

        tx = self.route[self.current_waypoint_index + 1].x
        ty = self.route[self.current_waypoint_index + 1].y

        #Error calculations
        distance = math.hypot(tx - x, ty - y)
        heading = math.atan2(ty - y, tx - x) - yaw
        heading = (heading + math.pi) % (2 * math.pi) - math.pi

        # Tolerance is considered as 0.2m
        if distance <= 0.2:
            self.current_waypoint_index = self.current_waypoint_index + 1
            if self.current_waypoint_index == self.pose_count - 1:
                return

        if self.nav_mode == 1:

            # VFH navigation variables indication
            alpha = 5 * math.pi/180
            threshold = 0.25
            s_max = 0.45
            active_window = 1
            robot_width = 0.49

            clearance_angle = 2*math.asin((robot_width + s_max)/2)                  # This is declared on condition that at min it must pass through window at a distance of active_window
            clearance_sectors = math.ceil(clearance_angle/alpha)                    # These many sectors are needed for bot's chassis to pass

            sector_angles = []                                                      # Array containing mean angle of sector
            sector_density = []                                                     # Array containing density are respective sector(Normalised between 0 and 1)

            for i in range(math.floor(min(self.scan_angles)/alpha), math.ceil(max(self.scan_angles)/alpha)):
                sector_angles.append(i*alpha)
                indices = [
                    i for i, angle in enumerate(self.scan_angles)
                    if (i-0.5)*alpha <= angle <= (i+0.5)*alpha
                ]
                if indices:
                    density = np.mean([
                        1 if self.scan_distances[j] > active_window else 0
                        for j in indices
                    ])
                else:
                    density = 0.0

                sector_density.append(density)

            gap_density = []                                                        # Array containing average density around every sector (range is average is clearance_sectors)

            for i in range(len(sector_density)):

                start = max(0, i - clearance_sectors)
                end = min(len(sector_density), i + clearance_sectors + 1)

                density = np.mean(sector_density[start:end])

                gap_density.append(density)

            # Detection of sector groups free of obstacles
            free_indices = [
                i for i, density in enumerate(gap_density)
                if density < threshold
            ]

            if free_indices:

                # Best index is selected such that, first it considers all indicies with gap_density lesser than threshold and then considers the one which is 
                # nearst to goal. If there is nothing less than threshold that it goes back
                best_index = min(
                    free_indices,
                    key=lambda i: abs(
                        math.atan2(
                            math.sin(sector_angles[i] - heading),
                            math.cos(sector_angles[i] - heading)
                        )
                    )
                )

                selected_angle = sector_angles[best_index]
                heading = selected_angle

            else:                  
                # No free sector available implies go backwards
                heading = math.pi    

        # PID Coefficients
        Kp_linear = 0.75
        Kp_angular = 1.5

        if self.current_waypoint_index == 8:
            msg.linear.x = Kp_linear * distance         # Slowing down at last waypoint
        else:
            msg.linear.x = max_linear_mps               # No slowing down at intermediate waypoints
        msg.angular.z = Kp_angular * heading

        msg.linear.x = msg.linear.x * math.cos(heading) * math.cos(heading)     # Double scaling down linear velocity at turns/corners. 

        # Cross verification to check whether outputs
        linear_scale = 0
        angular_scale = 0
        scale = 1

        if abs(msg.linear.x) >= abs(max_linear_mps):
            linear_scale = abs(max_linear_mps / msg.linear.x)
        if abs(msg.angular.z) >= abs(max_angular_rps):
            angular_scale = abs(max_angular_rps / msg.angular.z)

        if linear_scale != 0 or angular_scale != 0:
            scale = max(linear_scale, angular_scale)

        msg.linear.x = msg.linear.x/scale
        msg.angular.z = msg.angular.z/scale   

        self.cmd_pub.publish(msg)

        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_nav class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ebot_nav_process')                    # creating ROS node

    node.get_logger().info('Node created: eBot navigation process') # logging information

    ebot_nav_class = ebot_nav()                                     # creating a new object for class 'ebot_nav'

    rclpy.spin(ebot_nav_class)                                      # spining on the object to make it alive in ROS 2 DDS

    ebot_nav_class.destroy_node()                                   # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()
