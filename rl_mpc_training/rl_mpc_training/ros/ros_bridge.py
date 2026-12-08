#!/usr/bin/env python3

import time
import rclpy
import threading
import math

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float64, Float64MultiArray
from std_srvs.srv import Trigger, SetBool

from tf2_ros import (
    Buffer,
    TransformListener,
    TransformException
)

from rl_mpc_training.utils.action_mapping import (
    MPC_PARAM_MIN,
    MPC_PARAM_MAX
)

class RosBridge(Node):

    def __init__(self):

        super().__init__('rl_mpc_ros_bridge')

        # ====================================================
        # Parameters
        # ====================================================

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

        self.declare_parameter(
            'status_probe_enabled',
            False
        )

        self.status_probe_enabled = bool(
            self.get_parameter('status_probe_enabled').value)

        path_topic = self.get_parameter(
            'path_topic').value

        odom_topic = self.get_parameter(
            'odom_topic').value

        scan_topic = self.get_parameter(
            'scan_topic').value

        self.global_frame = self.get_parameter(
            'global_frame').value

        self.robot_frame = self.get_parameter(
            'robot_frame').value

        # ====================================================
        # Data storage
        # ====================================================

        self.path = None

        self.accepted_path = None

        self.accepted_path_count = 0

        self.accepted_path_invalidated = False

        self.tracking_path = None

        self.tracking_path_count = 0

        self.tracking_path_stamp_ns = 0

        self.tracking_reference = None

        self.tracking_reference_count = 0

        self.tracking_reference_path_stamp_ns = 0

        self.tracking_reference_sample_ns = 0

        self.odom = None

        self.odom_count = 0

        self.scan = None

        self.scan_count = 0

        self.reference = None

        self.reference_count = 0

        self.solver_success = None

        self.solver_success_count = 0

        self.solver_time = None

        self.adaptive_params = None

        self._adaptive_ack_condition = threading.Condition()

        self._adaptive_ack_seq = 0

        self._adaptive_publish_lock = threading.Lock()

        self._observation_lock = threading.Lock()

        # ====================================================
        # Subscribers
        # ====================================================

        self.path_sub = self.create_subscription(
            Path,
            path_topic,
            self.path_callback,
            10
        )

        self.accepted_path_sub = self.create_subscription(
            Path,
            '/rl_mpc/accepted_plan',
            self.accepted_path_callback,
            10
        )

        self.tracking_path_sub = self.create_subscription(
            Path,
            '/mpc/tracking_path',
            self.tracking_path_callback,
            10
        )

        self.tracking_reference_sub = self.create_subscription(
            Path,
            '/mpc/tracking_reference',
            self.tracking_reference_callback,
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            odom_topic,
            self.odom_callback,
            qos_profile_sensor_data
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            scan_topic,
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.reference_sub = self.create_subscription(
            PoseStamped,
            '/mpc/reference_pose',
            self.reference_callback,
            10
        )

        self.solver_success_sub = self.create_subscription(
            Bool,
            '/mpc/solver_success',
            self.solver_success_callback,
            10
        )

        self.solver_time_sub = self.create_subscription(
            Float64,
            '/mpc/solver_time',
            self.solver_time_callback,
            10
        )

        self.adaptive_params_sub = self.create_subscription(
            Float64MultiArray,
            '/mpc/current_adaptive_params',
            self.adaptive_params_callback,
            10
        )

        # ====================================================
        # RL Training - Episode Manager service clients
        # ====================================================

        self.reset_control_client = self.create_client(
            Trigger,
            '/rl_mpc/reset_control_pipeline'
        )

        self.reset_status_client = self.create_client(
            Trigger,
            '/rl_mpc/reset_status'
        )

        self.reset_localization_client = self.create_client(
            Trigger,
            '/rl_mpc/reset_localization'
        )

        self.start_episode_client = self.create_client(
            Trigger,
            '/rl_mpc/start_episode'
        )

        self.episode_status_client = self.create_client(
            Trigger,
            '/rl_mpc/episode_status'
        )

        # MPC safety HOLD
        self.mpc_hold_client = self.create_client(
            SetBool,
            '/mpc/set_training_hold'
        )

        # ====================================================
        # Required services for Gymnasium
        # ====================================================

        self.required_clients = {
            'reset_control': self.reset_control_client,
            'reset_status': self.reset_status_client,
            'reset_localization': self.reset_localization_client,
            'start_episode': self.start_episode_client,
            'episode_status': self.episode_status_client,
            'mpc_hold': self.mpc_hold_client,
        }

        # ====================================================
        # RL Training - Episode status request tracking
        # ====================================================

        self.episode_status_future = None

        self.episode_status_started = 0.0

        self.episode_status_timeout_sec = 5.0

        self.last_episode_status = None

        self.last_episode_phase = None

        self._service_request_lock = threading.Lock()

        # ====================================================
        # RL Training - Adaptive MPC publisher
        # ====================================================

        self.adaptive_param_pub = self.create_publisher(
            Float64MultiArray,
            '/mpc/adaptive_params',
            10
        )

        # ====================================================
        # TF
        # ====================================================

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        # ====================================================
        # Diagnostic timer
        # ====================================================

        self.timer = self.create_timer(
            2.0,
            self.report_status
        )

        self.get_logger().info(
            'RL-MPC ROS Bridge Started'
        )

        self.get_logger().info(
            f'Path topic: {path_topic}'
        )

        self.get_logger().info(
            f'Odometry topic: {odom_topic}'
        )

        self.get_logger().info(
            f'LiDAR topic: {scan_topic}'
        )

    # ========================================================
    # Callbacks
    # ========================================================

    def path_callback(self, msg):

        self.path = msg

    def accepted_path_callback(self, msg):

        with self._observation_lock:

            self.accepted_path_count += 1

            if len(msg.poses) == 0:

                self.accepted_path = None
                self.accepted_path_invalidated = True

            else:

                self.accepted_path = msg
                self.accepted_path_invalidated = False

    @staticmethod
    def _tracking_stamp_ns(stamp):

        return (
            int(stamp.sec) * 1_000_000_000
            + int(stamp.nanosec)
        )

    def tracking_path_callback(self, msg):

        stamp_ns = self._tracking_stamp_ns(
            msg.header.stamp
        )

        # Validate timestamp and coordinate frame
        if (
            stamp_ns <= 0
            or msg.header.frame_id != self.global_frame
        ):
            return

        if len(msg.poses) == 1:
            return

        with self._observation_lock:

            # Reject older path messages
            if stamp_ns < self.tracking_path_stamp_ns:
                return

            # Reject duplicate nonempty paths
            if (
                len(msg.poses) > 0
                and stamp_ns == self.tracking_path_stamp_ns
            ):
                return

            self.tracking_path_count += 1

            self.tracking_path_stamp_ns = stamp_ns

            # ------------------------------------------------
            # MPC cleared its tracking path
            # ------------------------------------------------

            if len(msg.poses) == 0:

                self.tracking_path = None

                if (
                    self.tracking_reference_path_stamp_ns
                    <= stamp_ns
                ):

                    self.tracking_reference = None

                    self.tracking_reference_path_stamp_ns = 0

                    self.tracking_reference_sample_ns = 0

                return

            # ------------------------------------------------
            # MPC committed a tracking path
            # ------------------------------------------------

            self.tracking_path = msg

            # Discard references associated with an older path.
            # Preserve a newer reference if it arrived before
            # its corresponding tracking path.
            if (
                self.tracking_reference_path_stamp_ns
                < stamp_ns
            ):

                self.tracking_reference = None

                self.tracking_reference_path_stamp_ns = 0

                self.tracking_reference_sample_ns = 0

    def tracking_reference_callback(self, msg):

        # A tracking reference contains exactly one PoseStamped.
        if len(msg.poses) != 1:
            return

        if msg.header.frame_id != self.global_frame:
            return

        path_stamp_ns = self._tracking_stamp_ns(
            msg.header.stamp
        )

        reference = msg.poses[0]

        sample_ns = self._tracking_stamp_ns(
            reference.header.stamp
        )

        # Validate reference frame and timestamps
        if (
            reference.header.frame_id != self.global_frame
            or path_stamp_ns <= 0
            or sample_ns <= 0
            or sample_ns < path_stamp_ns
        ):
            return

        with self._observation_lock:

            # Reject references associated with an older
            # tracking path.
            if (
                path_stamp_ns
                < self.tracking_path_stamp_ns
            ):
                return

            # Reject references for a path that MPC cleared.
            if (
                self.tracking_path is None
                and path_stamp_ns
                    == self.tracking_path_stamp_ns
            ):
                return

            # Reject references older than the cached reference.
            if (
                path_stamp_ns
                < self.tracking_reference_path_stamp_ns
            ):
                return

            if (
                path_stamp_ns
                    == self.tracking_reference_path_stamp_ns
                and sample_ns
                    <= self.tracking_reference_sample_ns
            ):
                return

            # Store the reference and its path identity
            self.tracking_reference = reference

            self.tracking_reference_path_stamp_ns = (
                path_stamp_ns
            )

            self.tracking_reference_sample_ns = sample_ns

            self.tracking_reference_count += 1

    def odom_callback(self, msg):

        with self._observation_lock:

            self.odom = msg
            self.odom_count += 1

    def scan_callback(self, msg):

        with self._observation_lock:

            self.scan = msg
            self.scan_count += 1

    def reference_callback(self, msg):

        with self._observation_lock:

            self.reference = msg
            self.reference_count += 1

    # ========================================================
    # RL Observation - Consistent snapshot
    # ========================================================

    def get_observation_snapshot(self):

        # ----------------------------------------------------
        # 1. Snapshot sensor and path data
        # ----------------------------------------------------

        with self._observation_lock:

            # Check whether the tracking reference belongs
            # to the current MPC tracking path.
            tracking_pair_valid = (
                self.tracking_path is not None
                and self.tracking_reference is not None
                and len(self.tracking_path.poses) >= 2
                and self.tracking_path_stamp_ns > 0
                and self.tracking_reference_path_stamp_ns
                    == self.tracking_path_stamp_ns
            )

            snapshot = {

                'odom': self.odom,
                'odom_count': self.odom_count,

                'scan': self.scan,
                'scan_count': self.scan_count,

                # Original MPC reference
                'reference': self.reference,
                'reference_count': self.reference_count,

                # Accepted path from Goal Manager
                'accepted_path': self.accepted_path,

                'accepted_path_count':
                    self.accepted_path_count,

                'accepted_path_invalidated':
                    self.accepted_path_invalidated,

                # Actual tracking path from MPC
                'tracking_path': self.tracking_path,

                'tracking_path_count':
                    self.tracking_path_count,

                'tracking_path_stamp_ns':
                    self.tracking_path_stamp_ns,

                # Reference synchronized with tracking path
                'tracking_reference': (
                    self.tracking_reference
                    if tracking_pair_valid
                    else None
                ),

                'tracking_reference_count':
                    self.tracking_reference_count,

                'tracking_reference_path_stamp_ns':
                    self.tracking_reference_path_stamp_ns,

                'tracking_reference_sample_ns':
                    self.tracking_reference_sample_ns,

                'tracking_pair_valid':
                    tracking_pair_valid,
            }

        # ----------------------------------------------------
        # 2. Snapshot confirmed MPC parameters
        # ----------------------------------------------------

        with self._adaptive_ack_condition:

            snapshot['adaptive_params'] = (
                None
                if self.adaptive_params is None
                else list(self.adaptive_params)
            )

            snapshot['adaptive_ack_seq'] = (
                self._adaptive_ack_seq
            )

        return snapshot

    def solver_success_callback(self, msg):

        self.solver_success = bool(msg.data)

        if self.solver_success:
            self.solver_success_count += 1

    def solver_time_callback(self, msg):

        self.solver_time = float(msg.data)

    def adaptive_params_callback(self, msg):

        if len(msg.data) != 5:

            self.get_logger().warn(
                'Expected 5 adaptive MPC parameters'
            )

            return

        values = [float(x) for x in msg.data]

        if not all(math.isfinite(x) for x in values):

            self.get_logger().warn(
                'Received non-finite adaptive MPC parameters'
            )

            return

        with self._adaptive_ack_condition:

            self.adaptive_params = values

            self._adaptive_ack_seq += 1

            self._adaptive_ack_condition.notify_all()

    # ========================================================
    # RL Training - Parse Episode Manager service response
    # ========================================================

    @staticmethod
    def parse_service_message(message):

        fields = {}

        for part in str(message).split(';'):

            if '=' not in part:
                continue

            key, value = part.strip().split('=', 1)

            fields[key.strip()] = value.strip()

        return fields

    # ========================================================
    # RL Training - Service request with timeout
    # ========================================================

    def call_service_wait(self, client, request, service_name, timeout_sec=10.0):
        """
        Send a ROS2 service request and wait for its response.

        IMPORTANT:
        This method must be called outside ROS callbacks.
        A separate ROS executor must be spinning.
        """

        if timeout_sec <= 0.0:
            raise ValueError('timeout_sec must be positive')

        if not client.service_is_ready():
            raise RuntimeError(
                f'{service_name}: service unavailable'
            )

        if not self._service_request_lock.acquire(blocking=False):
            raise RuntimeError(
                'Another bridge service request is pending'
            )

        try:

            future = client.call_async(request)

            completed = threading.Event()

            future.add_done_callback(
                lambda _: completed.set()
            )

            if not completed.wait(timeout=timeout_sec):

                try:
                    client.remove_pending_request(future)
                except Exception:
                    pass

                raise TimeoutError(
                    f'{service_name}: response timeout '
                    f'after {timeout_sec:.1f} s'
                )

            response = future.result()

            if response is None:
                raise RuntimeError(
                    f'{service_name}: empty response'
                )

            return response

        finally:

            self._service_request_lock.release()

    # ========================================================
    # RL Training - Send adaptive parameters and wait for ACK
    # ========================================================

    def send_adaptive_params_wait(self, values, timeout_sec=3.0):
        """
        Publish 5 adaptive MPC parameters:

            [alpha_Qxy, alpha_Qyaw, alpha_Rv, alpha_Rw, v_ref]

        Validate parameters against the global MPC bounds.

        Wait for a NEW matching feedback message from MPC.

        Must be called outside ROS callbacks while a separate
        ROS executor is spinning.
        """

        if timeout_sec <= 0.0:
            raise ValueError('timeout_sec must be positive')

        # ----------------------------------------------------
        # 1. Validate parameters
        # ----------------------------------------------------

        if len(values) != 5:
            raise ValueError(
                'Adaptive MPC action must contain 5 values'
            )

        params = [float(x) for x in values]

        if not all(math.isfinite(x) for x in params):
            raise ValueError(
                'Adaptive MPC parameters must be finite'
            )

        # Validate against the global MPC parameter bounds
        tolerance = 1e-8

        if any(
            value < lower - tolerance
            or value > upper + tolerance
            for value, lower, upper in zip(
                params,
                MPC_PARAM_MIN,
                MPC_PARAM_MAX
            )
        ):
            raise ValueError(
                'Adaptive MPC parameters outside global bounds: '
                f'params={params}, '
                f'lower={MPC_PARAM_MIN.tolist()}, '
                f'upper={MPC_PARAM_MAX.tolist()}'
            )

        # ----------------------------------------------------
        # 2. Prevent overlapping updates
        # ----------------------------------------------------

        if not self._adaptive_publish_lock.acquire(
            blocking=False
        ):
            raise RuntimeError(
                'Another adaptive parameter update is pending'
            )

        try:

            if self.adaptive_param_pub.get_subscription_count() < 1:

                raise RuntimeError(
                    'MPC adaptive parameter subscriber unavailable'
                )

            # ------------------------------------------------
            # 3. Record acknowledgement sequence
            # ------------------------------------------------

            with self._adaptive_ack_condition:

                previous_seq = self._adaptive_ack_seq

            # ------------------------------------------------
            # 4. Publish action
            # ------------------------------------------------

            msg = Float64MultiArray()
            msg.data = params

            self.adaptive_param_pub.publish(msg)

            # ------------------------------------------------
            # 5. Wait for a NEW matching acknowledgement
            # ------------------------------------------------

            deadline = time.monotonic() + timeout_sec

            with self._adaptive_ack_condition:

                while True:

                    is_new = (
                        self._adaptive_ack_seq > previous_seq
                    )

                    matches = (
                        self.adaptive_params is not None
                        and all(
                            math.isclose(
                                actual,
                                expected,
                                rel_tol=0.0,
                                abs_tol=1e-8
                            )
                            for actual, expected in zip(
                                self.adaptive_params,
                                params
                            )
                        )
                    )

                    if is_new and matches:

                        return list(self.adaptive_params)

                    remaining = deadline - time.monotonic()

                    if remaining <= 0.0:

                        raise TimeoutError(
                            'MPC adaptive parameter ACK timeout. '
                            f'Expected={params}, '
                            f'Latest={self.adaptive_params}'
                        )

                    self._adaptive_ack_condition.wait(
                        timeout=remaining
                    )

        finally:

            self._adaptive_publish_lock.release()

    # ========================================================
    # RL Training - Non-blocking Episode Manager status poll
    # ========================================================

    def poll_episode_status(self):

        if not self.status_probe_enabled:
            return

        # ----------------------------------------------------
        # 1. Process existing request
        # ----------------------------------------------------

        if self.episode_status_future is not None:

            future = self.episode_status_future

            if future.done():

                try:

                    response = future.result()

                    if response is None:
                        raise RuntimeError(
                            'Empty Episode Manager response'
                        )

                    status = self.parse_service_message(
                        response.message
                    )

                    phase = status.get('phase')

                    if not phase:

                        self.get_logger().warn(
                            'Episode status response has no phase'
                        )

                    else:

                        self.last_episode_status = status

                        if phase != self.last_episode_phase:

                            self.last_episode_phase = phase

                            self.get_logger().info(
                                f'Episode Manager phase={phase}'
                            )

                except Exception as exc:

                    self.get_logger().warn(
                        f'Episode status request failed: {exc}'
                    )

                self.episode_status_future = None

            else:

                elapsed = (
                    time.monotonic()
                    - self.episode_status_started
                )

                if elapsed > self.episode_status_timeout_sec:

                    try:

                        self.episode_status_client.remove_pending_request(
                            future
                        )

                    except Exception:
                        pass

                    self.episode_status_future = None

                    self.get_logger().warn(
                        'Episode status request timed out'
                    )

                return

        # ----------------------------------------------------
        # 2. Check service availability
        # ----------------------------------------------------

        if not self.episode_status_client.service_is_ready():
            return

        # ----------------------------------------------------
        # 3. Send new asynchronous request
        # ----------------------------------------------------

        try:

            self.episode_status_future = (
                self.episode_status_client.call_async(
                    Trigger.Request()
                )
            )

            self.episode_status_started = time.monotonic()

        except Exception as exc:

            self.get_logger().warn(
                f'Failed to send episode status request: {exc}'
            )

    # ========================================================
    # Robot pose from TF
    # ========================================================

    def get_robot_pose(self):

        target_frame = self.global_frame

        if (
            self.path is not None
            and self.path.header.frame_id
        ):

            target_frame = self.path.header.frame_id

        try:

            transform = self.tf_buffer.lookup_transform(
                target_frame,
                self.robot_frame,
                Time()
            )

        except TransformException:

            return None

        x = transform.transform.translation.x

        y = transform.transform.translation.y

        return x, y

    # ========================================================
    # Diagnostic report
    # ========================================================

    def report_status(self):

        # ====================================================
        # RL Training - Service availability
        # ====================================================

        missing_services = [
            name
            for name, client in self.required_clients.items()
            if not client.service_is_ready()
        ]

        ready_services = (
            len(self.required_clients) - len(missing_services)
        )

        total_services = len(self.required_clients)

        # Check whether MPC subscribes to adaptive parameters
        adaptive_subscribers = (
            self.adaptive_param_pub.get_subscription_count()
        )

        robot_pose = self.get_robot_pose()

        if robot_pose is None:

            tf_status = 'WAIT'

        else:

            tf_status = (
                f'OK x={robot_pose[0]:.2f}, '
                f'y={robot_pose[1]:.2f}'
            )

        if self.path is None:

            path_status = 'WAIT'

        else:

            path_status = str(len(self.path.poses))

        if self.odom is None:

            odom_status = 'WAIT'

        else:

            v = self.odom.twist.twist.linear.x

            w = self.odom.twist.twist.angular.z

            odom_status = (
                f'OK v={v:.2f}, w={w:.2f}'
            )

        if self.scan is None:

            scan_status = 'WAIT'

        else:

            scan_status = str(len(self.scan.ranges))

        if self.solver_success is None:

            solver_status = 'WAIT'

        else:

            solver_status = str(self.solver_success)

        if self.solver_time is None:

            solver_time_status = 'WAIT'

        else:

            solver_time_status = (
                f'{self.solver_time * 1000.0:.1f} ms'
            )

        if self.adaptive_params is None:

            adaptive_status = 'WAIT'

        else:

            adaptive_status = str(
                [round(x, 3) for x in self.adaptive_params]
            )

        self.get_logger().info(
            f'TF: {tf_status} | '
            f'Path: {path_status} | '
            f'Odom: {odom_status} | '
            f'LiDAR: {scan_status} | '
            f'Solver: {solver_status} | '
            f'Solve time: {solver_time_status} | '
            f'Adaptive: {adaptive_status} | '
            f'RL Services: {ready_services}/{total_services} | '
            f'Adaptive subscribers: {adaptive_subscribers}'
        )
        
        if missing_services:
            self.get_logger().debug(
                f'Missing RL services: {missing_services}'
            )

        # Non-blocking status probe
        self.poll_episode_status()


def main(args=None):

    rclpy.init(args=args)

    node = RosBridge()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
