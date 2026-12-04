#!/usr/bin/env python3

"""Standalone SAC policy inference node."""

import time
from pathlib import Path

import numpy as np
import torch

import rclpy
from rclpy.node import Node

from rl_mpc_training.training.export_sac_actor import (
    load_exported_actor
)

from rl_mpc_training.agents.sac_networks import (
    OBS_DIM,
    ACTION_DIM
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

        self.policy_path = Path(
            self.get_parameter('policy_path').value
        ).expanduser()

        self.policy_frequency = float(
            self.get_parameter('policy_frequency').value
        )

        self.apply_policy = bool(
            self.get_parameter('apply_policy').value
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
            'Initialization test only - '
            'MPC parameter publishing disabled'
        )

    # ========================================================
    # Policy execution
    # ========================================================

    def policy_loop(self):

        # Observation and online inference will be
        # integrated in the next implementation stage.

        pass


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