#!/usr/bin/env python3

"""Episode-level reward and control statistics for SAC-MPC."""

import math
import numpy as np


# ======================================================
# 1. Logging configuration
# ======================================================

REWARD_KEYS = (
    'progress',
    'path',
    'heading',
    'clearance',
    'unknown_lidar',
    'action_change',
    'control_effort',
    'time',
    'terminal',
)

MPC_PARAM_KEYS = (
    'alpha_Qxy',
    'alpha_Qyaw',
    'alpha_Rv',
    'alpha_Rw',
    'v_ref',
)

REWARD_STAT_COLUMNS = tuple(
    f'reward_{key}_sum'
    for key in REWARD_KEYS
)

MPC_STAT_COLUMNS = (
    *(
        f'{key}_{stat}'
        for key in MPC_PARAM_KEYS
        for stat in ('mean', 'std')
    ),

    'mission_time_s',
    'initial_goal_distance_m',
    'final_goal_distance_m',

    'path_rmse_m',
    'heading_rmse_rad',

    'mean_v_mps',
    'mean_abs_omega_radps',

    'min_lidar_hit_m',
)


# ======================================================
# 2. Episode statistics
# ======================================================

class EpisodeStatistics:

    """Collect statistics without modifying SAC training."""

    def __init__(self, reset_info=None):

        self.steps = 0

        self.reward_total = 0.0

        self.reward_sums = {
            key: 0.0
            for key in REWARD_KEYS
        }

        # Adaptive MPC parameters
        self.mpc_samples = []

        # Control performance
        self.path_errors = []
        self.heading_errors = []

        self.linear_speeds = []
        self.angular_speeds = []

        self.min_lidar_hit = None

        # Mission statistics
        self.initial_goal_distance = None
        self.final_goal_distance = None
        self.mission_time = None

        self.terminal_received = False

        # Initial observation from environment reset
        raw = self._get_raw_observation(
            reset_info or {}
        )

        if raw is not None:

            self.initial_goal_distance = float(
                raw[4]
            )

    # ==================================================
    # 3. Read raw observation
    # ==================================================

    @staticmethod
    def _get_raw_observation(info):

        value = info.get('raw_observation')

        if value is None:
            return None

        raw = np.asarray(
            value,
            dtype=np.float64
        )

        if raw.shape != (30,):

            raise ValueError(
                'Statistics require 30D raw observation'
            )

        if not np.isfinite(raw).all():

            raise ValueError(
                'Non-finite raw observation'
            )

        return raw

    # ==================================================
    # 4. Reward statistics
    # ==================================================

    def _update_reward(self, reward, info):

        reward = float(reward)

        components = info.get(
            'reward_components'
        )

        if (
            not isinstance(components, dict)
            or set(components) != set(REWARD_KEYS)
        ):

            raise ValueError(
                'Invalid reward components'
            )

        values = {
            key: float(components[key])
            for key in REWARD_KEYS
        }

        if not all(
            math.isfinite(value)
            for value in values.values()
        ):

            raise ValueError(
                'Non-finite reward component'
            )

        if not math.isclose(
            reward,
            sum(values.values()),
            rel_tol=1e-7,
            abs_tol=1e-6
        ):

            raise ValueError(
                'Reward component sum mismatch'
            )

        self.reward_total += reward

        for key, value in values.items():

            self.reward_sums[key] += value

    # ==================================================
    # 5. Running MPC statistics
    # ==================================================

    def _update_running(self, info):

        if not info.get('action_applied', False):
            return

        raw = self._get_raw_observation(info)

        if raw is None:

            raise ValueError(
                'Missing running raw observation'
            )

        # ----------------------------------------------
        # Confirmed adaptive MPC parameters
        # ----------------------------------------------

        params = raw[25:30].copy()

        self.mpc_samples.append(params)

        # ----------------------------------------------
        # Tracking errors
        # ----------------------------------------------

        self.path_errors.append(
            float(raw[3])
        )

        self.heading_errors.append(
            float(raw[2])
        )

        # ----------------------------------------------
        # Measured robot velocities
        # ----------------------------------------------

        self.linear_speeds.append(
            float(raw[22])
        )

        self.angular_speeds.append(
            abs(float(raw[23]))
        )

        # ----------------------------------------------
        # Minimum valid LiDAR hit distance
        # ----------------------------------------------

        distances = raw[7:12]

        valid_mask = raw[12:17] == 1.0

        hit_mask = raw[17:22] == 1.0

        valid_hits = valid_mask & hit_mask

        if np.any(valid_hits):

            distance = float(
                np.min(distances[valid_hits])
            )

            if self.min_lidar_hit is None:

                self.min_lidar_hit = distance

            else:

                self.min_lidar_hit = min(
                    self.min_lidar_hit,
                    distance
                )

    # ==================================================
    # 6. Terminal statistics
    # ==================================================

    def _update_terminal(self, info):

        self.terminal_received = True

        # ----------------------------------------------
        # Final goal distance
        #
        # Do not use a reused terminal observation
        # as the actual final position.
        # ----------------------------------------------

        if not info.get(
            'terminal_observation_reused',
            True
        ):

            raw = self._get_raw_observation(info)

            if raw is not None:

                self.final_goal_distance = float(
                    raw[4]
                )

        # ----------------------------------------------
        # Mission elapsed time reported by Episode Manager
        # ----------------------------------------------

        status = info.get(
            'episode_status',
            {}
        )

        elapsed = status.get(
            'elapsed_sec'
        )

        try:

            elapsed = float(elapsed)

        except (TypeError, ValueError):

            elapsed = None

        if (
            elapsed is not None
            and math.isfinite(elapsed)
            and elapsed >= 0.0
        ):

            self.mission_time = elapsed

    # ==================================================
    # 7. Collect one environment step
    # ==================================================

    def update(self, reward, info):

        if self.terminal_received:

            raise RuntimeError(
                'Statistics already received terminal'
            )

        self._update_reward(
            reward,
            info
        )

        self.steps += 1

        if info['phase'] == 'EPISODE_RUNNING':

            self._update_running(info)

        else:

            self._update_terminal(info)

    # ==================================================
    # 8. Statistical helpers
    # ==================================================

    @staticmethod
    def _mean(values):

        if not values:
            return None

        return float(
            np.mean(values)
        )

    @staticmethod
    def _rmse(values):

        if not values:
            return None

        values = np.asarray(
            values,
            dtype=np.float64
        )

        return float(
            np.sqrt(
                np.mean(values ** 2)
            )
        )

    # ==================================================
    # 9. Completed episode summary
    # ==================================================

    def summary(
        self,
        expected_steps=None,
        expected_return=None
    ):

        if not self.terminal_received:

            raise RuntimeError(
                'Episode statistics are not complete'
            )

        if (
            expected_steps is not None
            and self.steps != expected_steps
        ):

            raise RuntimeError(
                'Episode statistics step mismatch'
            )

        component_total = sum(
            self.reward_sums.values()
        )

        if not math.isclose(
            component_total,
            self.reward_total,
            rel_tol=1e-7,
            abs_tol=1e-6
        ):

            raise RuntimeError(
                'Reward aggregation mismatch'
            )

        if expected_return is not None:

            if not math.isclose(
                component_total,
                float(expected_return),
                rel_tol=1e-7,
                abs_tol=1e-6
            ):

                raise RuntimeError(
                    'Episode return mismatch'
                )

        # ----------------------------------------------
        # Reward components
        # ----------------------------------------------

        result = {
            f'reward_{key}_sum':
                float(self.reward_sums[key])
            for key in REWARD_KEYS
        }

        # ----------------------------------------------
        # Adaptive MPC statistics
        # ----------------------------------------------

        if self.mpc_samples:

            samples = np.asarray(
                self.mpc_samples,
                dtype=np.float64
            )

            means = np.mean(
                samples,
                axis=0
            )

            stds = np.std(
                samples,
                axis=0
            )

            for i, key in enumerate(MPC_PARAM_KEYS):

                result[f'{key}_mean'] = float(
                    means[i]
                )

                result[f'{key}_std'] = float(
                    stds[i]
                )

        else:

            for key in MPC_PARAM_KEYS:

                result[f'{key}_mean'] = None
                result[f'{key}_std'] = None

        # ----------------------------------------------
        # Control performance
        # ----------------------------------------------

        result.update({

            'mission_time_s':
                self.mission_time,

            'initial_goal_distance_m':
                self.initial_goal_distance,

            'final_goal_distance_m':
                self.final_goal_distance,

            'path_rmse_m':
                self._rmse(self.path_errors),

            'heading_rmse_rad':
                self._rmse(self.heading_errors),

            'mean_v_mps':
                self._mean(self.linear_speeds),

            'mean_abs_omega_radps':
                self._mean(self.angular_speeds),

            'min_lidar_hit_m':
                self.min_lidar_hit,

        })

        return result