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
# Author List:		[ Harsha Vardhan, Shankar Manik, Naga Anirudh]
# Filename:		    task2B_planning.py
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
        self.pose_count = 0
        self.goal_position_reached = False
        self.goal_phase = 'approach'  # approach -> settle -> rotate -> done


        self.odom_frame = 'odom'
        self.path_frame = 'map'

        # Final docking parameters (metres, seconds, radians)
        self.goal_tolerance = 0.10
        self.goal_recovery_tolerance = 0.30
        self.stop_speed_tolerance = 0.025
        self.stop_angular_tolerance = 0.025
        self.braking_distance = 0.75  # Reference distance for tuning; braking uses deceleration
        self.braking_deceleration = 0.18
        self.final_yaw_tolerance = math.radians(5)

        # Mandatory initial alignment for each newly received path
        self.start_yaw_aligned = False
        self.start_alignment_cycles = 0
        self.start_alignment_required_cycles = 5
        self.start_yaw_tolerance = math.radians(5)
        self.start_angular_speed_tolerance = 0.05
        self.last_path = None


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

        if data == None:                                            # self.route can only be modified once when data is not None
            return

        # Repeated publication of an identical path must not restart alignment.
        # A genuinely changed path always resets the state machine.
        path = (data.header.frame_id, tuple(
            (round(p.pose.position.x, 4), round(p.pose.position.y, 4),
             round(p.pose.orientation.x, 4), round(p.pose.orientation.y, 4),
             round(p.pose.orientation.z, 4), round(p.pose.orientation.w, 4))
            for p in data.poses))
        if path == self.last_path:
            return
        self.last_path = path


        # Initialisations
        self.pose_count = len(data.poses)                                               # stores number of poses published by /ebot_path
        self.current_waypoint_index = 0
        self.goal_position_reached = False
        self.goal_phase = 'approach'
        self.settle_cycles = 0
        self.path_frame = data.header.frame_id
        self.route = []
        self.start_yaw_aligned = False
        self.start_alignment_cycles = 0
        self.final_position_reached = False

        for i in range(self.pose_count):
            self.route.append(data.poses[i].pose.position)                              # stored information as an array

        if not self.route:
            self.cmd_pub.publish(Twist())
            return

        q = data.poses[0].pose.orientation
        self.start_yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

        q = data.poses[-1].pose.orientation
        self.final_yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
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

        self.odom_frame = data.header.frame_id
        self.linear_velocity = math.hypot(data.twist.twist.linear.x, data.twist.twist.linear.y)
        self.angular_velocity = abs(data.twist.twist.angular.z)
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
        except tf2_ros.TransformException:
            self.scan_angles = []
            self.scan_distances = []
            self.cmd_pub.publish(Twist())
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

        if not self.scan_distances:
            self.cmd_pub.publish(Twist())
            return

        ############################################


    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the route.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Early return if received data is incomplete
        if not self.route or self.odom_position is None or self.odom_yaw is None:
            return

        msg = Twist()

        # Odom to map frame conversion
        x = self.odom_position.x
        y = self.odom_position.y
        yaw = self.odom_yaw
        if self.odom_frame and self.odom_frame != self.path_frame:
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.path_frame, self.odom_frame, rclpy.time.Time()
                )
            except tf2_ros.TransformException as exc:
                self.cmd_pub.publish(msg)
                return
            q = tf.transform.rotation
            theta = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
            c, sn = math.cos(theta), math.sin(theta)
            x, y = (tf.transform.translation.x + c * x - sn * y,
                    tf.transform.translation.y + sn * x + c * y)
            yaw = (yaw + theta + math.pi) % (2 * math.pi) - math.pi

        # Initial waypoint orientation. Path follower only starts when initial path is aligned. This is a safety mechanism
        if not self.start_yaw_aligned:
            yaw_error = (self.start_yaw - yaw + math.pi) % (2 * math.pi) - math.pi

            msg.linear.x = 0.0
            msg.linear.y = 0.0

            if abs(yaw_error) <= self.start_yaw_tolerance:
                msg.angular.z = 0.0
                if self.angular_velocity <= self.start_angular_speed_tolerance:
                    self.start_alignment_cycles += 1
                else:
                    self.start_alignment_cycles = 0

                if self.start_alignment_cycles >= self.start_alignment_required_cycles:
                    self.start_yaw_aligned = True
            else:
                self.start_alignment_cycles = 0
                msg.angular.z = max(-max_angular_rps,
                                    min(max_angular_rps, 0.35 * yaw_error))

            self.cmd_pub.publish(msg)
            return

        goal = self.route[-1]
        goal_distance = math.hypot(goal.x - x, goal.y - y)

        # Waypoint Updater
        # For my implementation, I am not reducing number of waypoints published in the route, but I am decreasing number of waypoints that path_follower will exactly follow
        while self.current_waypoint_index < self.pose_count - 2:
            i = self.current_waypoint_index
            previous = self.route[i]
            waypoint = self.route[i + 1]
            dx = waypoint.x - previous.x
            dy = waypoint.y - previous.y
            segment_sq = dx * dx + dy * dy
            reached = math.hypot(waypoint.x - x, waypoint.y - y) <= 0.20                # Waypoint reaching tolerance
            passed = (segment_sq > 1e-8 and
                      ((x - previous.x) * dx + (y - previous.y) * dy) >= segment_sq)
            if not (reached or passed):
                break
            self.current_waypoint_index += 1

        # If the final two waypoints are almost coincident, skip the
        # penultimate one once we have progressed to that end of the path.
        if self.pose_count >= 3 and self.current_waypoint_index >= self.pose_count - 3:
            penultimate = self.route[-2]
            last_gap = math.hypot(goal.x - penultimate.x, goal.y - penultimate.y)
            if last_gap <= 0.35:
                self.current_waypoint_index = self.pose_count - 2

        final_segment = goal_distance <= 0.75

        # Final waypoint: approach, settle completely, then rotate in place.
        # Never begin yaw alignment merely because the position tolerance was entered.
        if final_segment and self.goal_phase == 'approach' and goal_distance <= self.goal_tolerance:
            self.goal_phase = 'settle'
            self.settle_cycles = 0

        if self.goal_phase == 'settle':
            # If braking drifted beyond the goal, correct the position before rotating.
            if goal_distance > self.goal_recovery_tolerance:
                self.goal_phase = 'approach'
                self.settle_cycles = 0
            else:
                if (goal_distance <= self.goal_recovery_tolerance
                        and self.linear_velocity < self.stop_speed_tolerance
                        and self.angular_velocity < self.stop_angular_tolerance):
                    self.settle_cycles += 1
                else:
                    self.settle_cycles = 0
                if self.settle_cycles >= 5:  # 5 control cycles = 0.25 s
                    self.goal_phase = 'rotate'
                self.cmd_pub.publish(msg)  # zero linear and angular velocity
                return

        if self.goal_phase in ('rotate', 'done'):
            # A substantial drift invalidates docking; correct before turning further.
            if goal_distance > self.goal_recovery_tolerance:
                self.goal_phase = 'approach'
                self.settle_cycles = 0
            else:
                if self.goal_phase == 'done':
                    self.cmd_pub.publish(msg)
                    return
                yaw_error = (self.final_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
                if abs(yaw_error) <= self.final_yaw_tolerance:
                    if self.angular_velocity < self.stop_angular_tolerance:
                        self.goal_phase = 'done'
                        self.goal_position_reached = True
                else:
                    self.goal_phase = 'rotate'
                    msg.angular.z = max(-max_angular_rps,
                                        min(max_angular_rps, 1.00 * yaw_error))
                self.cmd_pub.publish(msg)
                return

        if not self.scan_angles or not self.scan_distances:
            self.cmd_pub.publish(msg)
            return

        target_index = min(self.current_waypoint_index + 1, self.pose_count - 1)
        tx = self.route[target_index].x
        ty = self.route[target_index].y

        # Error calculations
        heading = math.atan2(ty - y, tx - x) - yaw
        heading = (heading + math.pi) % (2 * math.pi) - math.pi



        # PID Coefficients
        Kp_linear = 0.65            # Only for goal
        Kp_angular = 0.50

        if final_segment:
            # Brake before reaching the final waypoint. The square-root limit
            # corresponds to v^2 <= 2*a*remaining_braking_distance.
            remaining = max(0.0, goal_distance)
            brake_speed = math.sqrt(2.0 * self.braking_deceleration * remaining)
            msg.linear.x = min(
                max_linear_mps,
                Kp_linear * goal_distance,
                brake_speed
            )
        else:
            msg.linear.x = max_linear_mps  # No slowing down at intermediate waypoints
        msg.angular.z = Kp_angular * heading

        # Double scaling down linear velocity at turns/corners. 
        if abs(heading) >= math.radians(75):
            msg.linear.x = 0.0
        else:
            msg.linear.x *= max(0.0, math.cos(heading))

        # Cross verification to check whether outputs
        scale = max(
            1.0,
            abs(msg.linear.x) / max_linear_mps,
            abs(msg.angular.z) / max_angular_rps
        )

        msg.linear.x = msg.linear.x / scale
        msg.angular.z = msg.angular.z / scale


        # If any obstacle stays ahead, linear velocity starts scaling down. This implementation is different from both pure pursuit and VFH
        if msg.linear.x > 0.0:
            forward_distances = [
                distance for angle, distance in zip(self.scan_angles, self.scan_distances)
                if abs(angle) <= math.radians(30)
            ]
            if forward_distances:
                nearest_forward = min(forward_distances)
                stop_distance = 0.2
                slow_distance = 1.0
                speed_factor = max(
                    0.0,
                    min(1.0, (nearest_forward - stop_distance) /
                        (slow_distance - stop_distance))
                )
                msg.linear.x *= speed_factor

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

    # logging information

    ebot_nav_class = ebot_nav()                                     # creating a new object for class 'ebot_nav'

    rclpy.spin(ebot_nav_class)                                      # spining on the object to make it alive in ROS 2 DDS

    ebot_nav_class.destroy_node()                                   # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()