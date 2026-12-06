#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 2B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 1041 ]
# Author List:		[ Harsha Vardhan, Naga Anirudh, Shankar Manik ]
# Filename:		    task3B_navigation.py
# Functions:        [ mapcb, odomcb, plan_path, publish_path, request_ore_package, ore_response_callback, process_planning ]
# Nodes:		    Publishing Topics  - [ /ebot_path ]
#                   Subscribing Topics - [ /map, /odom ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_srvs.srv import Trigger
import numpy as np
from tf2_ros import Buffer, TransformListener, TransformException
from scipy.ndimage import distance_transform_edt
import heapq
from std_srvs.srv import Trigger


##################### TASK CONSTANTS #######################

# The map is published ONCE, as the world loads, and held for late subscribers.
map_topic = '/map'

# Your follower reads the path from here, with the same held-message QoS.
path_topic = '/ebot_path'

odom_topic = '/odom'
spawn_service = '/spawn_ore_package'

# Every pose in the path, and the path itself, is in this frame.
map_frame = 'map'

# The three points of the lap: (x, y) in metres and yaw in radians, in the map frame.
# At the ore drop pose and the arm pose either yaw, 0.0 or 3.14, is valid.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)
arm_pose = (0.0, 1.9, 0.0)

# The lap, as (cell_start, end) of each step, in the order they are driven.
steps = [
    (home_pose, ore_drop_pose),     # step 1: then request the ore package
    (ore_drop_pose, arm_pose),      # step 2
    (arm_pose, home_pose),          # step 3
]

##################### CLASS DEFINITION #######################

class ebot_planner(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to read the map, plan a path for each
                    step of the lap, publish it on /ebot_path, and request the ore package
                    at the end of step 1.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_planner
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # A held message: kept by the publisher and handed to anyone who subscribes later.
        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############

        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

        ############ Topic PUBLISHERS ############

        self.path_pub = self.create_publisher(Path, path_topic, latched)                # your follower drives what you publish here

        ############ Service CLIENTS ############

        self.spawn_client = self.create_client(Trigger, spawn_service)                  # drops the ore package onto the eBot

        #self.package_pickup_client = self.create_client(Trigger, '/pickup_package')

        ############ Constructor VARIABLES/OBJECTS ############

        plan_rate = 0.1                                                                 # rate of time to run one planning cycle (seconds)
        self.timer = self.create_timer(plan_rate, self.process_planning)                # creating a timer based function which gets called on every 0.1 seconds (as defined by 'plan_rate' variable)

        self.grid = None                                                                # the map (from mapcb())
        self.odom = None                                                                # where the base is (from odomcb())
        self.step = 0                                                                   # which step of the lap is next (index into 'steps')
        self.stand_still = None

        ############ ADD YOUR CODE HERE ############

        # INSTRUCTIONS & HELP :

        #	->  Add any variable your planner needs to keep between cycles.
        #       ->  HINT: Whether the current step's path has been published, and whether
        #                 the ore package has been requested, for a cell_start.

        self.stop = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.ore_future = None
        self.path_published = False

        self.ore_spawned = False

        self.arm_client = self.create_client(
            Trigger,
            '/arm_task'
        )

        self.waiting_for_arm = False
        self.arm_failed = True

        ############################################

    
    def arm_response(self, future):
        '''
        Description:    Analyses future and gives getlogger if fails and initiates arm_failed local variable

        Args:
            future : for comparision with previous future

        Returns:
        '''

        try:
            response = future.result()

            if response.success:
                self.get_logger().info("Arm task completed")

                self.arm_failed = False

            else:
                self.arm_failed = True

        except Exception as e:
            self.arm_failed = True

        self.waiting_for_arm = False


    def call_arm(self):
        '''
        Description:    initiates future

        Args:

        Returns:
        '''
        request = Trigger.Request()

        future = self.arm_client.call_async(request)
        future.add_done_callback(self.arm_response)


    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic.
                        Use this function to receive the occupancy grid of the arena.

        Args:
            data (OccupancyGrid):    The arena, one value per cell

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############
        # INSTRUCTIONS & HELP :

        #	->  Store the grid. Read the message definition first
        #       -> https://docs.ros2.org/latest/api/nav_msgs/msg/OccupancyGrid.html

        self.width = data.info.width
        self.height = data.info.height
        self.resolution = data.info.resolution
        self.origin = data.info.origin

        self.grid = np.zeros((self.height, self.width), dtype=np.int8)

        for row in range(self.height):
            for col in range(self.width):
                value = data.data[row * self.width + col]
                self.grid[row][col] = value

        ### Final x = origin.x + col * resolution
        ### Final y = origin.y + row * resolution


        #   ->  The cells come as ONE flat list, row by row, starting at the map's origin-
        #           value = data.data[row * width + col]
        #       ->  HINT: data.info.width, data.info.height, data.info.resolution and
        #                 data.info.origin.position say how the grid sits in the map frame.

        #   ->  Every cell is free (0) or occupied (100). There are no unknown cells.

        #   ->  Log the size and the resolution once, so you can check them against RViz.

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
        # INSTRUTIONS & HELP :

        #	->  Store the position, the heading and the velocity of the base.

        self.odom = data

        self.o_x = self.odom.pose.pose.position.x
        self.o_y = self.odom.pose.pose.position.y
        q = data.pose.pose.orientation

        self.yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y**2 + q.z**2)
        )
        self.stand_still = self.odom.twist.twist

        self.x = self.o_x
        self.y = self.o_y

        # Linear velocity
        self.vx = data.twist.twist.linear.x
        self.vy = data.twist.twist.linear.y

        # Angular velocity
        self.wz = data.twist.twist.angular.z

        ############################################



    def plan_path(self, start, end):
        '''
        Description:
            Dijkstra shortest-path planning with 8-direction
            movement and obstacle inflation.

        Args:
            start (tuple): (x, y, yaw) in map frame
            end   (tuple): (x, y, yaw) in map frame

        Returns:
            list: [[x, y], ...] in map frame
        '''

        self.get_logger().info("Dijkstra Path Planning Started")

        robot_radius = 0.40
        inflation_radius = 0.075

        rows, cols = self.height, self.width

        grid = np.asarray(self.grid).reshape(rows, cols)

        # Convert world coordinates to grid coordinates
        start_row = math.floor(
            (start[1] - self.origin.position.y) / self.resolution
        )
        start_col = math.floor(
            (start[0] - self.origin.position.x) / self.resolution
        )

        end_row = math.floor(
            (end[1] - self.origin.position.y) / self.resolution
        )
        end_col = math.floor(
            (end[0] - self.origin.position.x) / self.resolution
        )

        start_cell = (start_row, start_col)
        goal_cell = (end_row, end_col)

        # Check boundaries
        if not (0 <= start_row < rows and 0 <= start_col < cols):
            return []

        if not (0 <= end_row < rows and 0 <= end_col < cols):
            return []

        # Identify obstacles (including unknown cells)
        obstacles = (grid != 0)

        # Calculate distance to nearest obstacle in metres
        distance = distance_transform_edt(
            ~obstacles,
            sampling=self.resolution
        )

        # Inflate obstacles
        clearance = robot_radius + inflation_radius

        free_grid = distance > clearance

        # Check accessibility
        # If an endpoint is inflated, connect it to the original free space
        # using the shortest 4-connected corridor through non-obstacle cells.
        # Inflation elsewhere remains unchanged.
        from collections import deque

        normal_free_grid = free_grid.copy()

        for cell, name in ((start_cell, "Start"), (goal_cell, "Goal")):
            if normal_free_grid[cell]:
                continue

            self.get_logger().info(f"{name} Cell Inflated")

            if obstacles[cell]:
                self.get_logger().warn(f"{name} Cell is inside an obstacle")
                return []

            queue = deque([cell])
            visited = {cell}
            corridor_parent = {}
            connection = None

            while queue:
                current = queue.popleft()

                # Stop on the first cell that was free BEFORE any relaxation.
                if normal_free_grid[current]:
                    connection = current
                    break

                row, col = current
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    neighbor = (row + dr, col + dc)
                    nr, nc = neighbor

                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    if obstacles[neighbor] or neighbor in visited:
                        continue

                    visited.add(neighbor)
                    corridor_parent[neighbor] = current
                    queue.append(neighbor)

            if connection is None:
                self.get_logger().warn(f"{name} cannot connect to free space")
                return []

            # Open only the connecting cells, never actual obstacles.
            current = connection
            relaxed_cells = 0
            while current != cell:
                if not free_grid[current]:
                    relaxed_cells += 1
                free_grid[current] = True
                current = corridor_parent[current]

            if not free_grid[cell]:
                relaxed_cells += 1
            free_grid[cell] = True


        # Directions with correct movement costs
        directions = [
            (-1, -1, math.sqrt(2)),
            (-1,  0, 1.0),
            (-1,  1, math.sqrt(2)),
            ( 0, -1, 1.0),
            ( 0,  1, 1.0),
            ( 1, -1, math.sqrt(2)),
            ( 1,  0, 1.0),
            ( 1,  1, math.sqrt(2))
        ]

        # Dijkstra initialization
        costmap = np.full(
            (rows, cols),
            np.inf,
            dtype=np.float64
        )

        costmap[start_cell] = 0.0

        # Store parent of each visited cell
        parent = {}

        # Priority queue: (cost, row, col)
        queue = [(0.0, start_row, start_col)]

        iterations = 0

        # Dijkstra search
        while queue:

            current_cost, current_r, current_c = heapq.heappop(queue)

            # Ignore outdated queue entries
            if current_cost > costmap[current_r, current_c]:
                continue

            iterations += 1

            if (current_r, current_c) == goal_cell:
                break

            for dr, dc, movement_cost in directions:

                r = current_r + dr
                c = current_c + dc

                # Check boundaries
                if not (0 <= r < rows and 0 <= c < cols):
                    continue

                # Skip obstacles
                if not free_grid[r, c]:
                    continue

                # Prevent diagonal corner cutting
                if dr != 0 and dc != 0:
                    if (
                        not free_grid[current_r + dr, current_c]
                        or not free_grid[current_r, current_c + dc]
                    ):
                        continue

                # Calculate new cumulative cost
                new_cost = current_cost + movement_cost

                # Update only when a shorter path is found
                if new_cost < costmap[r, c]:

                    costmap[r, c] = new_cost

                    parent[(r, c)] = (current_r, current_c)

                    heapq.heappush(
                        queue,
                        (new_cost, r, c)
                    )


        # Check whether goal is reachable
        if not np.isfinite(costmap[goal_cell]):
            self.get_logger().info("No Path Found")
            return []

        # Reconstruct shortest path
        current_cell = goal_cell
        path = [current_cell]

        while current_cell != start_cell:

            current_cell = parent[current_cell]

            path.append(current_cell)

        path.reverse()

        # Convert grid cells to map coordinates
        path = [
            [
                self.origin.position.x + (c + 0.5) * self.resolution,
                self.origin.position.y + (r + 0.5) * self.resolution
            ]
            for r, c in path
        ]

        # Preserve exact start and goal coordinates
        path[0] = [start[0], start[1]]
        path[-1] = [end[0], end[1]]



        return path
            

    def publish_path(self, points, start_yaw, final_yaw):
        '''
        Description:    Publishes 'points' on /ebot_path as a nav_msgs/Path.

        Args:
            points (list):    [(x, y), ...] as returned by plan_path()
            start (tuple):    (x, y, yaw) where the step begins
            end (tuple):      (x, y, yaw) where the step ends

        Returns:
        '''

        path_final = Path()
        path_final.header.stamp = self.get_clock().now().to_msg()
        path_final.header.frame_id = map_frame

        for index, (x, y) in enumerate(points):

            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp = path_final.header.stamp

            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)

            if index == 0:
                yaw = start_yaw  # Initial orientation requested by the step
            elif index == len(points) - 1:
                # Last waypoint yaw
                yaw = final_yaw  # Final orientation requested by the step
            else:
                dx = points[index + 1][0] - x
                dy = points[index + 1][1] - y
                yaw = math.atan2(dy, dx)

            pose.pose.orientation.z = math.sin(yaw / 2)
            pose.pose.orientation.w = math.cos(yaw / 2)

            path_final.poses.append(pose)

        self.path_pub.publish(path_final)

        return path_final        

        ############################################


    def request_ore_package(self):
        '''
        Description: 
            Calls /spawn_ore_package once the eBot stands still on the ore drop pose.
        '''

        if self.ore_spawned:
            return

        if self.ore_future is not None:
            return

        if not self.spawn_client.service_is_ready():
            return

        self.get_logger().info("Request Ore")

        req = Trigger.Request()

        self.ore_future = self.spawn_client.call_async(req)

        self.ore_future.add_done_callback(self.ore_response_callback)


    def ore_response_callback(self, future):
        '''
        Description:
        Callback function to handle the asynchronous ore spawning service response.
        Logs the success status and message, updates the ore_spawned flag
        upon successful spawning and resets ore_future.
        '''

        try:
            response = future.result()

            self.get_logger().info(f"Success: {response.success}")
            self.get_logger().info(f"Message: {response.message}")

            if response.success:
                self.ore_spawned = True

        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")

        finally:
            self.ore_future = None
            
            # INSTRUCTIONS & HELP :

            #	->  Check the service is there first-
            #           self.spawn_client.service_is_ready()

            #   ->  Call it without blocking the node-
            #           future = self.spawn_client.call_async(Trigger.Request())
            #           future.add_done_callback(...)
            #       ->  NOTE: Never wait for the result inside a callback or a timer. The reply
            #                 is delivered by the same executor you would be blocking.

            #   ->  Log the reply's 'success' and 'message'. A call made while the eBot is still
            #       moving, or away from the ore drop pose, returns success: false.

            ############################################


    def process_planning(self):
        '''
        Description:    Timer function used to plan, publish and request, step by step.

        Args:
        Returns:
        '''


        if self.grid is None or self.odom is None or self.step >= len(steps):
            return
        
        if self.step == 1:
            if not self.ore_spawned:
                self.request_ore_package()
                return

        if self.step == 2:
            if self.arm_failed:
                self.call_arm()
                return

        # Correct cell_start and end poses
        cell_start, end = steps[self.step]

        # Plan only once per step
        if not self.path_published:

            points = self.plan_path(cell_start, end)

            if not points:
                self.get_logger().warn("Path planning failed")
                return

            self.publish_path(points, cell_start[2], end[2])
            self.path_published = True

            return

        # Distance to destination
        # Convert odometry pose to map frame first.
        odom_frame = self.odom.header.frame_id
        if not odom_frame:
            return

        if odom_frame == map_frame:
            map_x, map_y, map_yaw = self.x, self.y, self.yaw
        else:
            try:
                transform = self.tf_buffer.lookup_transform(
                    map_frame, odom_frame, rclpy.time.Time()
                )
            except TransformException:
                return

            q = transform.transform.rotation
            transform_yaw = math.atan2(
                2 * (q.w * q.z + q.x * q.y),
                1 - 2 * (q.y ** 2 + q.z ** 2)
            )
            # Planar transform: map <- odom.
            map_x = (transform.transform.translation.x
                     + math.cos(transform_yaw) * self.x
                     - math.sin(transform_yaw) * self.y)
            map_y = (transform.transform.translation.y
                     + math.sin(transform_yaw) * self.x
                     + math.cos(transform_yaw) * self.y)
            map_yaw = self.yaw + transform_yaw

        distance = math.hypot(map_x - end[0], map_y - end[1])

        # Normalized heading error
        angle = abs(math.atan2(
            math.sin(map_yaw - end[2]),
            math.cos(map_yaw - end[2])
        ))

        # Check velocity
        stopped = (
            abs(self.vx) < 0.075 and
            abs(self.vy) < 0.075 and
            abs(self.wz) < 0.075
        )

        # Wait until robot reaches the destination
        if not (distance < 0.3 and angle < 0.15 and stopped):
            return
        
        self.step += 1
        self.path_published = False

        if self.step >= len(steps):
            self.stop = 1



##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_planner class to perform its task
    '''

    rclpy.init(args=sys.argv)                                           # initialisation

    node = rclpy.create_node('ebot_planner_process')                    # creating ROS node

    node.get_logger().info('Node created: eBot planner process')        # logging information

    ebot_planner_class = ebot_planner()                                 # creating a new object for class 'ebot_planner'

    rclpy.spin(ebot_planner_class)                                      # spining on the object to make it alive in ROS 2 DDS

    ebot_planner_class.destroy_node()                                   # destroy node after spin ends

    rclpy.shutdown()                                                    # shutdown process


if __name__ == '__main__':

    main()