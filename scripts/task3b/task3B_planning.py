#!/usr/bin/env python3

# Team ID:          [ 1041 ]
# Author List:		[ Harsha Vardhan, Naga Anirudh]
# Filename:		    task3B_planning.py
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
        self.goal_position_reached = False

        self.goal_phase = 'approach'  # approach -> settle -> rotate -> done
        self.odom_frame = 'odom'
        self.path_frame = 'map'

        # Below parameters tune bot to reach final waypoint exactly and it also controls retardation
        self.goal_tolerance = 0.10
        self.goal_recovery_tolerance = 0.30
        self.stop_speed_tolerance = 0.075
        self.stop_angular_tolerance = 0.075
        self.braking_distance = 0.75  # Reference distance for tuning; braking uses deceleration
        self.braking_deceleration = 0.18
        self.final_yaw_tolerance = math.radians(5)

        # Bot only starts once initial orientation is set. i.e. bot matches starting waypoint and starting yaw
        self.start_yaw_aligned = False
        self.start_alignment_cycles = 0
        self.start_alignment_required_cycles = 2
        self.start_yaw_tolerance = math.radians(7.5)
        self.start_angular_speed_tolerance = 0.075
        self.prev_path = None

        self.nav_mode = 0                                                               # 0 for pure pursuir and 1 VFH

        # Global variable created to access transform
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        self.final_approach_active = False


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
        if path == self.prev_path:
            return
        self.prev_path = path

        # Initializations
        self.pose_count = len(data.poses)                                               # stores number of poses published by /ebot_path
        self.current_waypoint_index = 0
        self.goal_position_reached = False
        self.goal_phase = 'approach'
        self.settle_cycles = 0
        self.path_frame = data.header.frame_id or 'map'
        self.route = []
        self.start_yaw_aligned = False
        self.start_alignment_cycles = 0
        self.final_position_reached = False
        self.final_approach_active = False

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

        # 2 navigation modes are used, 'Pure Pursuit' and 'VFH' with below ranges of obstacle distances
        if not self.start_yaw_aligned or self.final_approach_active:
            self.nav_mode = 0

        elif min(self.scan_distances) < 1.5:
            self.nav_mode = 1

        elif min(self.scan_distances) > 2.0:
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
        if not self.route or self.odom_position is None or self.odom_yaw is None:
            self.cmd_pub.publish(Twist())
            return

        msg = Twist()

        # Transform form odom to map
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

        # Initial waypoint orientation: mandatory on EVERY new path.
        # Translation stays at zero until the requested yaw is reached and the robot's measured angular velocity has settled.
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
                                    min(max_angular_rps, 5.00 * yaw_error))

            self.cmd_pub.publish(msg)
            return

        goal = self.route[-1]
        goal_distance = math.hypot(goal.x - x, goal.y - y)

        # Once near the final goal, permanently disable VFH for this path
        if goal_distance <= 0.85:
            self.final_approach_active = True

        # stopping starts only when it starts near to last waypoint
        while self.current_waypoint_index < self.pose_count - 2:
            i = self.current_waypoint_index
            previous = self.route[i]
            waypoint = self.route[i + 1]
            dx = waypoint.x - previous.x
            dy = waypoint.y - previous.y
            segment_sq = dx * dx + dy * dy
            reached = math.hypot(waypoint.x - x, waypoint.y - y) <= 0.5
            passed = (segment_sq > 0.2 and
                      ((x - previous.x) * dx + (y - previous.y) * dy) >= segment_sq)
            if not (reached or passed):
                break
            self.current_waypoint_index += 1

        # If the final two waypoints are almost coincident, skip the
        # penultimate one once we have progressed to that end of the path.
        # if self.pose_count >= 3 and self.current_waypoint_index >= self.pose_count - 3:
        #     penultimate = self.route[-2]
        #     last_gap = math.hypot(goal.x - penultimate.x, goal.y - penultimate.y)
        #     if last_gap <= 0.35:
        #         self.current_waypoint_index = self.pose_count - 2

        final_segment = True #self.current_waypoint_index >= max(0, self.pose_count - 2)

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
                if self.settle_cycles >= 3:  # 5 control cycles = 0.25 s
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
                                        min(max_angular_rps, 5.00 * yaw_error))
                self.cmd_pub.publish(msg)
                return

        if not self.scan_angles or not self.scan_distances:
            self.cmd_pub.publish(msg)
            return

        if self.final_approach_active:
            tx = goal.x
            ty = goal.y
        else:
            target_index = min(self.current_waypoint_index + 1, self.pose_count - 1)
            tx = self.route[target_index].x
            ty = self.route[target_index].y

        # Error calculations
        distance = math.hypot(tx - x, ty - y)
        heading = math.atan2(ty - y, tx - x) - yaw
        heading = (heading + math.pi) % (2 * math.pi) - math.pi


        if (self.nav_mode == 1 and self.start_yaw_aligned and not self.final_approach_active):

            # VFH navigation variables indication
            alpha = 5 * math.pi/180
            threshold = 0.35
            s_max = 0.1
            active_window = 1.0
            robot_width = 0.49

            clearance_angle = 2 * math.asin(min(1.0, (robot_width + s_max)/(2 * active_window)))  # This is declared on condition that at min it must pass through window at a distance of active_window
            clearance_sectors = math.ceil(clearance_angle/alpha)                    # These many sectors are needed for bot's chassis to pass

            sector_angles = []                                                      # Array containing mean angle of sector
            sector_density = []                                                     # Array containing density are respective sector(Normalised between 0 and 1)

            for i in range(math.floor(min(self.scan_angles)/alpha), math.ceil(max(self.scan_angles)/alpha)):
                sector_angles.append(i*alpha)
                indices = [
                    j for j, angle in enumerate(self.scan_angles)
                    if (i-0.5)*alpha <= angle < (i+0.5)*alpha
                ]
                if indices:
                    density = np.mean([
                        1 if self.scan_distances[j] <= active_window else 0
                        for j in indices
                    ])
                else:
                    density = 1.0  # Missing scan data is not evidence of free space

                sector_density.append(density)

            gap_density = []                                                        # Array containing average density around every sector (range is average is clearance_sectors)

            for i in range(len(sector_density)):

                start = max(0, i - clearance_sectors)
                end = min(len(sector_density), i + clearance_sectors + 1)

                density = np.mean(sector_density[start:end])

                gap_density.append(density)

            if not sector_angles:
                self.cmd_pub.publish(Twist())
                return

            # Detection of sector groups free of obstacles
            free_indices = [
                i for i, density in enumerate(gap_density)
                if density < threshold
            ]

            
            # VFH steering with hysteresis to prevent oscillations

            def wrap_angle(angle):
                return (angle + math.pi) % (2 * math.pi) - math.pi

            # Initialize VFH memory
            if not hasattr(self, 'vfh_active'):
                self.vfh_active = False
                self.vfh_clear_cycles = 0
                self.vfh_world_heading = None

            # Reset stale steering memory after leaving VFH mode
            current_time = self.get_clock().now().nanoseconds * 1e-9
            previous_time = getattr(self, 'vfh_last_time', None)

            if (previous_time is not None and
                    (current_time < previous_time or
                     current_time - previous_time > 0.5)):
                self.vfh_active = False
                self.vfh_clear_cycles = 0
                self.vfh_world_heading = None

            self.vfh_last_time = current_time

            # No free sectors: fall back to Pure Pursuit heading
            if not free_indices:
                self.vfh_active = False
                self.vfh_clear_cycles = 0
                self.vfh_world_heading = None

            else:
                free_angles = [sector_angles[i] for i in free_indices]
                desired_heading = heading

                # Check if waypoint direction itself is free
                goal_free = any(
                    abs(wrap_angle(angle - desired_heading)) <= alpha / 2
                    for angle in free_angles
                )

                # Enter VFH when waypoint direction is blocked
                if not self.vfh_active and not goal_free:
                    self.vfh_active = True
                    self.vfh_clear_cycles = 0
                    self.vfh_world_heading = None

                if self.vfh_active:

                    # Require a wider clear corridor before returning
                    # to Pure Pursuit (3 sectors = 15 degrees each side)
                    buffer_sectors = 3

                    goal_clear_with_buffer = all(
                        any(
                            abs(wrap_angle(
                                angle - (desired_heading + j * alpha)
                            )) <= alpha / 2
                            for angle in free_angles
                        )
                        for j in range(-buffer_sectors, buffer_sectors + 1)
                    )

                    if goal_clear_with_buffer:
                        self.vfh_clear_cycles += 1
                    else:
                        self.vfh_clear_cycles = 0

                    # Return to Pure Pursuit only after 12 stable cycles
                    if self.vfh_clear_cycles >= 12:
                        self.vfh_active = False
                        self.vfh_clear_cycles = 0
                        self.vfh_world_heading = None
                        heading = desired_heading

                    else:
                        if goal_free:
                            # The waypoint direction is free: follow its exact heading,
                            # even while VFH hysteresis is still active.
                            heading = desired_heading
                            self.vfh_world_heading = wrap_angle(yaw + heading)

                        else:
                            if self.vfh_world_heading is None:
                                # First VFH selection: nearest free direction
                                selected_angle = min(
                                    free_angles,
                                    key=lambda angle:
                                        abs(wrap_angle(angle - desired_heading))
                                )

                            else:
                                # Previous selected angle relative to robot
                                previous_angle = wrap_angle(
                                    self.vfh_world_heading - yaw
                                )

                                # Prefer waypoint while resisting sudden
                                # changes to the previous steering direction
                                selected_angle = min(
                                    free_angles,
                                    key=lambda angle: (
                                        abs(wrap_angle(angle - desired_heading))
                                        + 1.0 * abs(wrap_angle(
                                            angle - previous_angle
                                        ))
                                    )
                                )

                            heading = selected_angle

                            # Store direction in global frame
                            self.vfh_world_heading = wrap_angle(
                                yaw + selected_angle
                            )


        # PID Coefficients
        Kp_linear = 0.60
        Kp_angular = 0.60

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

        
        msg.linear.x *= max(0.0, math.cos(heading))

        # Cross verification to check whether outputs stay in range
        scale = max(
            1.0,
            abs(msg.linear.x) / max_linear_mps,
            abs(msg.angular.z) / max_angular_rps
        )

        msg.linear.x = msg.linear.x / scale
        msg.angular.z = msg.angular.z / scale

        # VFH only: reduce forward speed when an obstacle is straight ahead.
        # Keep the existing heading and angular control unchanged.
        if self.nav_mode == 1 and msg.linear.x > 0.0:
            forward_distances = [
                distance
                for angle, distance in zip(self.scan_angles, self.scan_distances)
                if abs(angle) <= math.radians(30)
                and (
                    not self.final_approach_active
                    or distance <= goal_distance + 0.30
                )
            ]
            if forward_distances:
                nearest_forward = min(forward_distances)
                stop_distance = 0.4
                slow_distance = 0.65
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