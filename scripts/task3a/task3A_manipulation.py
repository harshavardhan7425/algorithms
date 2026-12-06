#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 1041 ]
# Author List:		[ Harsha Vardhan, Chetan Naga Anirudh ]
# Filename:		    task3A_manipulation.py
# Functions:        [ tcpposecb, jointstatecb, armstatuscb, switchcontroller, process_waypoints, update_magnet, activate_magnet, forcecb ]
# Nodes:		    Publishing Topics - [ delta_twist_cmds, delta_joint_cmds]
#                   Subscribing Topics - [ tcp_pose_raw, /joint_states, /arm_status]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import numpy as np
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException
from tf2_ros import Buffer, TransformListener
from std_srvs.srv import SetBool
from std_srvs.srv import Trigger




##################### TASK CONSTANTS #######################

# Tool positions in base_link, in metres, in the order they must be reached. The tool
# stops at each one and holds it for at least two seconds. Copy the signs as they are:
# base_link is the UR7e's own frame, not the Gazebo world's.


azurite_container = (-0.00616, 0.767, 0.1)
malachite_container = (-0.322, 0.723, 0.1)
vanadinite_container = (-0.590, 0.672, 0.1)
ore_crusher = (-0.850, 0.00, 0.35)

# The two command interfaces. Only ONE is active at a time; messages to the other are
# accepted and ignored.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The only frame a twist may be stamped with; any other is refused, not converted. Note
# 'base' is base_link turned through 180 degrees, not another name for it.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order.
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

ore_types = ['azurite_ore_1', 'azurite_ore_2', 'malachite_ore_1', 'malachite_ore_2', 'vanadinite_ore_1', 'vanadinite_ore_2']

ore_package = 'ore_package'

# What the servo accepts. A command above one of these is dropped WHOLE, not clamped.
cap_linear_mps = 0.25    # magnitude of a twist's linear part
cap_angular_rps = 0.60    # magnitude of its angular part
cap_joint_rps = 0.595     # per joint

# Dead-man switch: the arm stops this long after the last message it received.
command_timeout_s = 0.15


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the UR7e's tool through the
                    given waypoints using the arm's velocity command interfaces.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)    # end-effector velocity, in base_link
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)        # per-joint velocity

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.switch_cli = self.create_client(                                           # client used to pick which command topic is live
            SwitchController, f'{servo_ns}/switch_controller')
        self.timer = self.create_timer(control_rate, self.process_waypoints)            # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.status_timer = self.create_timer(control_rate, self.create_waypoints) 


        self.tcp_pose = None                                                            # tool pose variable (from tcpposecb())
        self.joint_angles = None                                                        # joint feedback variable (from jointstatecb())
        self.arm_status = None                                                          # arm state code variable (from armstatuscb())
        self.activate = 0
        self.force =0.0

        ############ ADD YOUR CODE HERE ############
                    
        self.current_waypoint_index = 0                                                 # stores index of current waypoint
        self.unfolded = 0                                                               # Boolen value that goes 1 when arm is in unfolded state

        self.switch_future = None                                                       # class variable storing future in switch_controller
        self.switching = False                                                          # Goes true when switching in progress
        self.switch_controller(joint_controller)                                        # initializes controller to joint_controller

        self.CurrentOreIndex = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )

        self.detected = []
        self.magnet_client = self.create_client(
            SetBool, '/magnet'
        )

        self.detected = []
        self.magnet_client = self.create_client(
            SetBool, '/magnet'
        )
        self.magnet_future = None
        self.last_magnet_command = None      
        self.desired_magnet_state = False    

        self.force_sub = self.create_subscription(
            Float32, 
            '/ur7e/end_effector/force_magnitude', 
            self.force_cb, 
            10
        )

        self.reached = False


        self.magnet_timer = self.create_timer(
            0.1,
            self.update_magnet
        )

        self.buffer = 0
        self.hold_complete = False

        self.waypoints = []


        self.arm_service = self.create_service(
            Trigger,
            '/arm_task',
            self.arm_callback
        )

        self.pick_done = False
        self.pick_requested = False
        self.waypoint_added = False
        self.crush_start = -10

        self.start_time = None

        ############################################


    def arm_callback(self, request, response):
        '''
        Description:    When ore_package is received and service is triggered, this callback will be activated and processes the request

        Args:
            request:    Parameter directly given by Trigger
            response:   Parameter storing service response

        Returns:
            response:   This return is used to co-ordinate navigation of leg-2
        '''

        self.get_logger().info("Request received")

        self.pick_requested = True

        success = self.pick_done

        if success:
            self.pick_requested = False

        response.success = success
        response.message = "Arm operation finished"

        return response


    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.
                        Use this function to receive where the tool currently is.

        Args:
            data (PoseStamped):    Pose of the tool, reported in base_link

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.tcp_pose = data.pose                                                       # class variable storing pose

        ############################################




    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.
                        Use this function to receive the current angle of each joint.

        Args:
            data (JointState):    Joint feedback published by the arm

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # INSTRUCTIONS & HELP :

        self.joint_angles = [data.position[data.name.index(j)] for j in joint_names]    # class variable storing current joint angles

        ############################################

    def force_cb(self, msg):
        '''
                Description:    Callback function for the magnet force topic.
                                Use this function to receive the force received at the magnets tip
        
                Args:
                    msg (int):    Amount of force in Newtons
        
                Returns:
                '''
        ###########################################

        self.force = msg.data

        ############################################

    def activate_magnet(self, activate):
        '''
                Description:    Helper function for update_magnet
        
                Args:
                    activate (bool):    True if magnet is to be energised
        
                Returns:
                '''
        ##########################################

        if self.magnet_future is not None:
            if not self.magnet_future.done():
                return False
            
        req = SetBool.Request()
        req.data = activate

        if not self.magnet_client.wait_for_service(timeout_sec=20.0):
            return False
        
        self.magnet_future = self.magnet_client.call_async(req)

        return True

        #########################################

    def update_magnet(self):
        '''
                Description:    Timer based function which continously evaluates magnet state and energises or de-energises the magnet through
                                giving input to activate_magnet
        
                Args:
        
                Returns:
                '''
        ########################################

        if self.magnet_future is not None:
            if not self.magnet_future.done():
                return
            
            try:
                response = self.magnet_future.result()
                if not response.success:
                    self.get_logger().error("Magnet command failed")
            except Exception as ex:
                self.get_logger().error(f"Magnet service error: {ex}")
            finally:
                self.magnet_future = None

        if self.last_magnet_command == self.activate:
            return

        if self.activate_magnet(bool(self.activate)):
            self.last_magnet_command = bool(self.activate)

    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.
                        Use this function to receive the arm's current state code.

        Args:
            data (Int32):    One state code describing what the arm is doing

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.arm_status = data.data                                                     # class variable for arm_status, this is used while developing

        ############################################


    def switch_controller(self, controller):
        '''
        Description:    Function to make one of the arm's two command interfaces the active
                        one, so that commands published to it are acted on.

        Args:
            controller  (str):      Name of the controller to activate, either
                                    'twist_controller' or 'joint_controller'

        Returns:
            success     (bool):     Whether the controller was activated
        '''

        ############ ADD YOUR CODE HERE ############

        if self.switching:                                                              # returns false when switching is in progress and true when switching is done
            return False

        req = SwitchController.Request()

        req.activate_controllers = [controller]

        deactivated = (
            twist_controller
            if controller == joint_controller
            else joint_controller
        )

        req.deactivate_controllers = [deactivated]
        req.strictness = SwitchController.Request.STRICT

        if not self.switch_cli.wait_for_service(timeout_sec=20.0):
            return False

        self.switching = True

        self.switch_future = self.switch_cli.call_async(req)

        return True

        ############################################
        
        

    def create_waypoints(self):
        '''
                Description:    Function that analyses ore waveforms and container locations, and give their corresponding waypoints
        
                Args:
        
                Returns:

                '''
        # This function just calculated initial waypoints and does not change them later

        for i in ore_types:
            if i in self.detected:
                continue
            try:
                #Tries approacing transform for every possible ore, returns nothing and continues if transform caught an exception or error
                transform = self.tf_buffer.lookup_transform(
                    'base_link',
                    i,
                    rclpy.time.Time()
                )
                self.detected.append(i)

                Ore_Waypoint = (
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z
                )

                self.waypoints.append(Ore_Waypoint)

                if i == 'azurite_ore_1' or i == 'azurite_ore_2':
                    self.waypoints.append(azurite_container)
                elif i == 'malachite_ore_1' or i == 'malachite_ore_2':
                    self.waypoints.append(malachite_container)
                elif i == 'vanadinite_ore_1' or i == 'vanadinite_ore_2':
                    self.waypoints.append(vanadinite_container)

            except TransformException as ex:
                continue

    def process_waypoints(self):
        '''
        Description:    Timer function used to drive the tool through the waypoints.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############ 

        if (not self.waypoint_added and self.pick_requested and self.current_waypoint_index % 2 == 0 and (self.unfolded == 0 or self.current_waypoint_index >= len(self.waypoints))):
            try:
                transform = self.tf_buffer.lookup_transform(
                    'base_link',
                    ore_package,
                    rclpy.time.Time()
                )

                Ore_Waypoint = (
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z
                )

            except TransformException as ex:
                return
            self.waypoints.insert(self.current_waypoint_index, Ore_Waypoint)
            self.waypoints.insert(self.current_waypoint_index+1, ore_crusher)
            self.crush_start = self.current_waypoint_index
            self.waypoint_added = True

        if self.current_waypoint_index == self.crush_start + 1:
            self.pick_done = True
            

        if self.switching:

            if self.switch_future.done():

                response = self.switch_future.result()

                self.switching = False
                self.switch_future = None

            else:
                return

        if (self.tcp_pose == None) or (self.joint_angles == None) or (self.arm_status == None):
            return                                                                              # returns early is data read is incomplete

        # Message Initialisations

        twist_msg = TwistStamped()                                                              # msg creations
        joint_msg = JointJog()

        twist_msg.header.stamp = self.get_clock().now().to_msg()                                # msg stamp initializations
        joint_msg.header.stamp = self.get_clock().now().to_msg()

        twist_msg.header.frame_id = base_frame

        joint_msg.joint_names = joint_names                                 
        joint_msg.velocities = [0.0] * len(joint_names)


        current = np.array([                                                                    # stores current pose from tcp pose
            self.tcp_pose.position.x,
            self.tcp_pose.position.y,
            self.tcp_pose.position.z
        ])

        if self.current_waypoint_index >= len(self.waypoints):                                       # if all self.waypoints are reached, this still publishes 0 movement for every tick
            twist_msg.twist.linear.x = 0.0
            twist_msg.twist.linear.y = 0.0
            twist_msg.twist.linear.z = 0.0
            self.activate = 0

            joint_msg.velocities = [0.0] * len(joint_names)

            self.twist_pub.publish(twist_msg)         
            self.joint_pub.publish(joint_msg)

            return

        if self.buffer:
            elapsed_time = (
                self.get_clock().now() - self.start_time
            ).nanoseconds / 1e9
            if current[2] <= 0.20 and elapsed_time >= 0.2:
                twist_msg.twist.linear.x = 0.0
                twist_msg.twist.linear.y = 0.0
                twist_msg.twist.linear.z = cap_linear_mps
                self.twist_pub.publish(twist_msg)
                return
            elif current[2] <= 0.0:
                twist_msg.twist.linear.x = 0.0
                twist_msg.twist.linear.y = 0.0
                twist_msg.twist.linear.z = 0.0
                self.twist_pub.publish(twist_msg)
                return
            else:
                self.buffer = 0.0
                self.hold_complete = True
                self.current_waypoint_index += 1
                return

        # Error Calculations

        target = np.array(self.waypoints[self.current_waypoint_index])                               # Extracts location of target waypoint

        error = target - current                                                                # Toolpoint error calculation

        self.reached = np.linalg.norm(error) < 0.02                                             # Tolerance is 2 mm

        if self.reached:
            error = np.zeros(3)         

        # Movement calculations
        
        Kp = 2.0
        velocity = Kp * error
        velocity_magnitude = math.hypot(*velocity)
        if velocity_magnitude >= cap_linear_mps:                                                # ALgorithm as per approach loop
            velocity = velocity * (cap_linear_mps/velocity_magnitude)

        twist_msg.twist.linear.x = velocity[0]
        twist_msg.twist.linear.y = velocity[1]
        twist_msg.twist.linear.z = velocity[2]

        # Waypoint planning - between any 2 self.waypoints there is a unfolded state
        # Conditions in my unfolded state - Shoulder pan angle is one which directly corresponding to target way point shoulder pan angle. This removes singularity problem
        # elbow angle is set to -1.60. this is giving more room for elbow joint to move.

        angle = np.arctan2(target[1], target[0])                                                    

        target_joint = np.array([
            angle, -1.20, -1.60, -1.90, 1.65, 1.65
        ])

        #error_joint = target_joint - np.array(self.joint_angles)
        error_joint = (
            target_joint - np.array(self.joint_angles) + np.pi
        ) % (2 * np.pi) - np.pi

        joint_tolerance = 0.5
        joint_reached = np.all(np.abs(error_joint) < joint_tolerance)

        Kp_joint = 3.00
        joint_velocity = Kp_joint * error_joint

        if joint_reached:
            joint_velocity = np.zeros(6)

        else:
            max_velocity = np.max(np.abs(joint_velocity))

            if max_velocity > cap_joint_rps:
                joint_velocity *= cap_joint_rps / max_velocity

        joint_msg.velocities = joint_velocity.tolist()

        # Tool's orientation control
       
        q = self.tcp_pose.orientation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()

        a = R[:, 2]                              # tool's own z axis, expressed in base_link
        b = np.array([0.0, 0.0, -1.0])           # desired direction: tool pointing straight down

        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        c = np.cross(a, b)
        c_norm = np.linalg.norm(c)
        angle_err = math.atan2(c_norm, dot)

        Kp_ang = 2.00

        if angle_err < 0.02:                     # Tolerance of 0.02 rad
            omega = np.zeros(3)
        elif c_norm < 1e-6:
            # a is exactly opposite b: cross product is zero, so pick any axis perpendicular to a
            perp = np.cross(a, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(a, np.array([0.0, 1.0, 0.0]))
            perp /= np.linalg.norm(perp)
            omega = Kp_ang * perp * angle_err
        else:
            e = c / c_norm * angle_err
            omega = Kp_ang * e

        omega_mag = np.linalg.norm(omega)
        if omega_mag >= cap_angular_rps:
            omega = omega * (cap_angular_rps / omega_mag)

        twist_msg.twist.angular.x = float(omega[0])
        twist_msg.twist.angular.y = float(omega[1])
        twist_msg.twist.angular.z = float(omega[2])

        # Controller Switching

        if (self.unfolded == 0) and joint_reached:
            self.unfolded = 1
            self.switch_controller(twist_controller)

        if (self.unfolded == 1) and self.hold_complete:
            self.unfolded = 0
            self.switch_controller(joint_controller) 
            self.hold_complete = False

        # Used a temporary logic, by turning magnet on for the end of even waypoints and off for odd waypoints

        if self.reached or self.buffer:

            twist_msg.twist.linear.x = 0.0
            twist_msg.twist.linear.y = 0.0
            twist_msg.twist.linear.z = -0.04            # Arm moves dowm slowly until magnet attaches to it

            if self.current_waypoint_index % 2 == 0:
                self.activate = 1                       # Boolean variable for magnet activation

                if self.force > 1.4:
                    if current[2] > 0.35:                # Safety limit for ensuring ore doesn't collide with arm_base, but currently commenting since it has no use case for now
                        self.hold_complete = True
                        self.current_waypoint_index += 1
                        self.buffer = 0
                    else:
                        self.buffer = 1                 # Remembers magnet detection
                        self.start_time = self.get_clock().now()    # Buffer time given for ore to stick to magnet

            else:
                self.activate = 0                       # Boolean variable to de-energise magnet

                if self.force == 0:
                    self.hold_complete = True
                    self.current_waypoint_index += 1       

        # Publising messages to corresponding topics

        self.twist_pub.publish(twist_msg)
        self.joint_pub.publish(joint_msg)

        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_self.waypoints class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('arm_waypoints_process')               # creating ROS node

    node.get_logger().info('Node created: Arm waypoints process')   # logging information

    arm_waypoints_class = arm_waypoints()                           # creating a new object for class 'arm_self.waypoints'

    rclpy.spin(arm_waypoints_class)                                 # spining on the object to make it alive in ROS 2 DDS

    arm_waypoints_class.destroy_node()                              # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()