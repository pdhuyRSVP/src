#!/usr/bin/env python3

"""Standalone SAC policy inference node."""

import time
import math
from pathlib import Path

import numpy as np
import torch

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as PathMsg
from sensor_msgs.msg import LaserScan

from std_msgs.msg import (
    Bool,
    Float64,
    Float64MultiArray
)

from tf2_ros import (
    Buffer,
    TransformListener,
    TransformException
)

from rl_mpc_training.training.export_sac_actor import (
    load_exported_actor
)

from rl_mpc_training.agents.sac_networks import (
    OBS_DIM,
    ACTION_DIM
)

from rl_mpc_training.utils.path_geometry import (
    compute_path_geometry
)

from rl_mpc_training.utils.lidar_features import (
    compute_lidar_features
)

from rl_mpc_training.utils.motion_features import (
    compute_motion_features
)

from rl_mpc_training.utils.observation_builder import (
    build_observation
)

from rl_mpc_training.utils.sac_training_action_adapter import (
    command_to_mpc_action
)

from rl_mpc_training.utils.action_mapping import (
    map_action_to_mpc
)


class SACPolicyNode(Node):

    def __init__(self):

        super().__init__('sac_policy_node')

        # ====================================================
        # 1. ROS parameters
        # ====================================================

        self.declare_parameter(
            'policy_path',
            ''
        )

        self.declare_parameter(
            'policy_frequency',
            2.0
        )

        self.declare_parameter(
            'apply_policy',
            False
        )

        self.declare_parameter(
            'path_topic',
            '/plan_smoothed'
        )

        self.declare_parameter(
            'odom_topic',
            '/odometry/filtered'
        )

        self.declare_parameter(
            'scan_topic',
            '/scan_filtered'
        )

        self.declare_parameter(
            'global_frame',
            'map'
        )

        self.declare_parameter(
            'robot_frame',
            'base_footprint'
        )

        self.policy_path = Path(
            self.get_parameter('policy_path').value
        ).expanduser()

        self.policy_frequency = float(
            self.get_parameter('policy_frequency').value
        )

        self.apply_policy = bool(
            self.get_parameter('apply_policy').value
        )

        self.path_topic = str(
            self.get_parameter('path_topic').value
        )

        self.odom_topic = str(
            self.get_parameter('odom_topic').value
        )

        self.scan_topic = str(
            self.get_parameter('scan_topic').value
        )

        self.global_frame = str(
            self.get_parameter('global_frame').value
        )

        self.robot_frame = str(
            self.get_parameter('robot_frame').value
        )

        if self.apply_policy:
            raise RuntimeError(
                'Active policy is not implemented yet. '
                'Use apply_policy:=false'
            )

        if not self.policy_path.is_file():
            raise FileNotFoundError(
                f'Policy not found: {self.policy_path}'
            )

        if (
            not np.isfinite(self.policy_frequency)
            or self.policy_frequency <= 0.0
        ):
            raise ValueError(
                'Policy frequency must be positive'
            )

        # ====================================================
        # 2. Load frozen SAC Actor
        # ====================================================

        torch.set_num_threads(1)

        self.actor, self.metadata = load_exported_actor(
            self.policy_path
        )

        self.actor.eval()
        self.actor.requires_grad_(False)

        self.get_logger().info(
            f'Policy loaded: {self.policy_path}'
        )

        self.get_logger().info(
            f'Policy metadata: {self.metadata}'
        )

        # ====================================================
        # 3. Verify Actor inference
        # ====================================================

        test_observation = np.zeros(
            OBS_DIM,
            dtype=np.float32
        )

        test_observation[-1] = 0.5

        start_time = time.perf_counter()

        test_command = self.actor.act(
            test_observation,
            deterministic=True
        )

        inference_time = (
            time.perf_counter() - start_time
        )

        if test_command.shape != (ACTION_DIM,):
            raise RuntimeError(
                'Invalid Actor output dimension'
            )

        if not np.isfinite(test_command).all():
            raise RuntimeError(
                'Actor output contains non-finite values'
            )

        if np.any(np.abs(test_command) > 1.0):
            raise RuntimeError(
                'Actor output outside [-1, 1]'
            )

        self.get_logger().info(
            f'Test command: {test_command.tolist()}'
        )

        self.get_logger().info(
            f'Initial inference time: '
            f'{inference_time * 1000.0:.3f} ms'
        )

        # ====================================================
        # Online observation storage
        # ====================================================

        self.path = None
        self.odom = None
        self.scan = None
        self.reference = None

        self.adaptive_params = None
        self.params_receive_ns = None

        self.goal = None
        self.goal_stamp_ns = None
        self.mission_active = False

        self.last_status = None
        self.policy_step = 0

        # ====================================================
        # TF
        # ====================================================

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        # ====================================================
        # Subscribers
        # ====================================================

        self.path_sub = self.create_subscription(
            PathMsg,
            self.path_topic,
            self.path_callback,
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odom_callback,
            qos_profile_sensor_data
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.reference_sub = self.create_subscription(
            PoseStamped,
            '/mpc/reference_pose',
            self.reference_callback,
            10
        )

        self.params_sub = self.create_subscription(
            Float64MultiArray,
            '/mpc/runtime_params',
            self.params_callback,
            10
        )

        self.goal_sub = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_callback,
            10
        )

        self.mission_complete_sub = self.create_subscription(
            Bool,
            '/navigation_mpc/mission_complete',
            self.mission_complete_callback,
            10
        )

        # ====================================================
        # Shadow mode diagnostic publishers
        # ====================================================

        self.observation_pub = self.create_publisher(
            Float64MultiArray,
            '/sac/observation',
            10
        )

        self.raw_observation_pub = self.create_publisher(
            Float64MultiArray,
            '/sac/observation_raw',
            10
        )

        self.command_pub = self.create_publisher(
            Float64MultiArray,
            '/sac/command',
            10
        )

        self.adapted_action_pub = self.create_publisher(
            Float64MultiArray,
            '/sac/adapted_action',
            10
        )

        self.proposed_params_pub = self.create_publisher(
            Float64MultiArray,
            '/sac/proposed_params',
            10
        )

        self.inference_time_pub = self.create_publisher(
            Float64,
            '/sac/inference_time',
            10
        )

        # ====================================================
        # 4. Policy timer
        # ====================================================

        self.policy_period = (
            1.0 / self.policy_frequency
        )

        self.policy_timer = self.create_timer(
            self.policy_period,
            self.policy_loop
        )

        self.get_logger().info(
            f'SAC Policy Node started at '
            f'{self.policy_frequency:.1f} Hz'
        )

        self.get_logger().info(
            'Shadow mode enabled - '
            'MPC parameter publishing disabled'
        )

    # ========================================================
    # Subscription callbacks
    # ========================================================

    def path_callback(self, msg):

        if not self.mission_active:
            return

        if len(msg.poses) < 2:
            self.path = None
            return

        self.path = msg


    def odom_callback(self, msg):

        self.odom = msg


    def scan_callback(self, msg):

        self.scan = msg


    def reference_callback(self, msg):

        self.reference = msg


    def params_callback(self, msg):

        values = np.asarray(
            msg.data,
            dtype=np.float64
        )

        if values.shape != (5,):
            return

        if not np.isfinite(values).all():
            return

        if np.any(values <= 0.0):
            return

        self.adaptive_params = values

        self.params_receive_ns = (
            self.get_clock().now().nanoseconds
        )


    def goal_callback(self, msg):

        self.goal = msg

        self.goal_stamp_ns = self.stamp_ns(
            msg.header.stamp
        )

        if self.goal_stamp_ns <= 0:

            self.goal_stamp_ns = (
                self.get_clock().now().nanoseconds
            )

        # Invalidate data belonging to the previous goal
        self.path = None
        self.reference = None

        self.mission_active = True
        self.policy_step = 0
        self.last_status = None

        self.get_logger().info(
            f'New goal: '
            f'x={msg.pose.position.x:.3f}, '
            f'y={msg.pose.position.y:.3f}'
        )


    def mission_complete_callback(self, msg):

        if msg.data:

            self.mission_active = False
            self.path = None
            self.reference = None

            self.get_logger().info(
                'Mission completed - SAC inference paused'
            )

    # ========================================================
    # Utility functions
    # ========================================================

    @staticmethod
    def stamp_ns(stamp):

        return (
            int(stamp.sec) * 1_000_000_000
            + int(stamp.nanosec)
        )


    @staticmethod
    def quaternion_to_yaw(q):

        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )


    @staticmethod
    def publish_array(publisher, values):

        msg = Float64MultiArray()

        msg.data = [
            float(value)
            for value in values
        ]

        publisher.publish(msg)


    def report_status(self, status):

        if status != self.last_status:

            self.get_logger().info(status)

            self.last_status = status

    # ========================================================
    # Build online SAC observation
    # ========================================================

    def build_online_observation(self):

        # ====================================================
        # 1. Check required data
        # ====================================================

        if not self.mission_active:
            raise ValueError('Waiting for goal')

        if self.path is None:
            raise ValueError('Waiting for global path')

        if self.reference is None:
            raise ValueError('Waiting for MPC reference')

        if self.odom is None:
            raise ValueError('Waiting for odometry')

        if self.scan is None:
            raise ValueError('Waiting for LiDAR')

        if self.adaptive_params is None:
            raise ValueError('Waiting for MPC parameters')

        path = self.path
        reference = self.reference
        odom = self.odom
        scan = self.scan

        params = self.adaptive_params.copy()

        # ====================================================
        # 2. Check coordinate frames
        # ====================================================

        if (
            path.header.frame_id != self.global_frame
            or reference.header.frame_id != self.global_frame
            or self.goal.header.frame_id != self.global_frame
            or odom.child_frame_id != self.robot_frame
        ):
            raise ValueError('Unexpected coordinate frame')

        # ====================================================
        # 3. Check path endpoint
        # ====================================================

        goal_position = self.goal.pose.position
        path_end = path.poses[-1].pose.position

        endpoint_error = math.hypot(
            path_end.x - goal_position.x,
            path_end.y - goal_position.y
        )

        if endpoint_error > 0.35:
            raise ValueError('Path does not match current goal')

        # ====================================================
        # 4. Check timestamps
        # ====================================================

        now_ns = self.get_clock().now().nanoseconds

        path_ns = self.stamp_ns(path.header.stamp)

        reference_ns = self.stamp_ns(
            reference.header.stamp
        )

        odom_ns = self.stamp_ns(odom.header.stamp)

        scan_ns = self.stamp_ns(scan.header.stamp)

        if min(
            path_ns,
            reference_ns,
            odom_ns,
            scan_ns
        ) <= 0:

            raise ValueError('Invalid message timestamp')

        if path_ns < self.goal_stamp_ns:
            raise ValueError('Path older than current goal')

        if reference_ns < path_ns:
            raise ValueError('Reference older than path')

        # ====================================================
        # 5. Check sensor freshness and synchronization
        # ====================================================

        sensor_timestamps = [
            reference_ns,
            odom_ns,
            scan_ns
        ]

        ages = [
            (now_ns - stamp) / 1e9
            for stamp in sensor_timestamps
        ]

        if any(
            age < -0.1 or age > 0.5
            for age in ages
        ):
            raise ValueError('Stale or future sensor data')

        skew_sec = (
            max(sensor_timestamps)
            - min(sensor_timestamps)
        ) / 1e9

        if skew_sec > 0.3:
            raise ValueError('Sensor timestamp skew too large')

        params_age = (
            now_ns - self.params_receive_ns
        ) / 1e9

        if params_age < 0.0 or params_age > 1.0:
            raise ValueError('Stale MPC parameter feedback')

        # ====================================================
        # 6. Robot pose from TF
        # ====================================================

        try:

            transform = self.tf_buffer.lookup_transform(
                self.global_frame,
                self.robot_frame,
                Time()
            )

        except TransformException as exc:

            raise ValueError('Robot TF unavailable') from exc

        tf_ns = self.stamp_ns(
            transform.header.stamp
        )

        tf_age = (now_ns - tf_ns) / 1e9

        if tf_ns <= 0 or abs(tf_age) > 1.5:
            raise ValueError('TF timestamp outside tolerance')

        p = transform.transform.translation
        q = transform.transform.rotation

        robot_pose = [
            float(p.x),
            float(p.y),
            self.quaternion_to_yaw(q)
        ]

        # ====================================================
        # 7. MPC reference pose
        # ====================================================

        rp = reference.pose.position
        rq = reference.pose.orientation

        reference_pose = [
            float(rp.x),
            float(rp.y),
            self.quaternion_to_yaw(rq)
        ]

        # ====================================================
        # 8. Global path
        # ====================================================

        path_xy = np.asarray(
            [
                [
                    pose.pose.position.x,
                    pose.pose.position.y
                ]
                for pose in path.poses
            ],
            dtype=np.float64
        )

        # ====================================================
        # 9. Geometry features
        # ====================================================

        geometry = compute_path_geometry(
            robot_pose,
            reference_pose,
            path_xy,
            lookahead_m=1.0
        )

        # ====================================================
        # 10. LiDAR features
        # ====================================================

        lidar = compute_lidar_features(scan)

        # ====================================================
        # 11. Motion features
        # ====================================================

        motion = compute_motion_features(
            float(odom.twist.twist.linear.x),
            float(odom.twist.twist.angular.z),
            params
        )

        # ====================================================
        # 12. Build 30D observation
        # ====================================================

        result = build_observation(
            geometry,
            lidar,
            motion,
            lidar_max_m=float(scan.range_max)
        )

        return result

    # ========================================================
    # Online SAC policy execution - Shadow Mode
    # ========================================================

    def policy_loop(self):

        if not self.mission_active:

            self.report_status(
                'Waiting for navigation goal'
            )

            return

        # ====================================================
        # 1. Build observation
        # ====================================================

        try:

            result = self.build_online_observation()

            observation = result['normalized']
            raw_observation = result['raw']

            # =================================================
            # 2. Validate normalized observation
            # =================================================

            if observation.shape != (OBS_DIM,):
                raise ValueError('Invalid observation dimension')

            if not np.isfinite(observation).all():
                raise ValueError('Non-finite observation')

            if np.any(np.abs(observation) > 1.0):
                raise ValueError('Observation outside [-1, 1]')

            # =================================================
            # 3. Deterministic SAC inference
            # =================================================

            start_inference = time.perf_counter()

            command = self.actor.act(
                observation,
                deterministic=True
            )

            inference_time = (
                time.perf_counter() - start_inference
            )

            # =================================================
            # 4. Action adapter
            # =================================================

            adapted_action = command_to_mpc_action(
                observation,
                command
            )

            # =================================================
            # 5. Action mapping
            # =================================================

            proposed_params = map_action_to_mpc(
                adapted_action
            )

        except (ValueError, RuntimeError) as exc:

            self.report_status(
                f'Policy waiting: {exc}'
            )

            return

        # ====================================================
        # 6. Publish diagnostic data
        # ====================================================

        self.publish_array(
            self.observation_pub,
            observation
        )

        self.publish_array(
            self.raw_observation_pub,
            raw_observation
        )

        self.publish_array(
            self.command_pub,
            command
        )

        self.publish_array(
            self.adapted_action_pub,
            adapted_action
        )

        self.publish_array(
            self.proposed_params_pub,
            proposed_params
        )

        time_msg = Float64()

        time_msg.data = float(inference_time)

        self.inference_time_pub.publish(time_msg)

        # ====================================================
        # 7. Shadow mode status
        # ====================================================

        self.policy_step += 1

        self.report_status(
            'Shadow inference running'
        )

        if self.policy_step % 10 == 0:

            self.get_logger().info(
                f'[SHADOW] '
                f'step={self.policy_step}, '
                f'Qxy={proposed_params[0]:.3f}, '
                f'Qyaw={proposed_params[1]:.3f}, '
                f'Sv={proposed_params[2]:.3f}, '
                f'Sw={proposed_params[3]:.3f}, '
                f'v_ref={proposed_params[4]:.3f}, '
                f'inference={inference_time * 1000.0:.3f} ms'
            )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = SACPolicyNode()

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if node is not None:

            node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()