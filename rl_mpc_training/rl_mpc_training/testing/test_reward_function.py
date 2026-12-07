#!/usr/bin/env python3

"""Synthetic reward tests."""

import numpy as np

from rl_mpc_training.utils.reward_function import (
    compute_reward
)

from rl_mpc_training.utils.sac_action_guard import (
    DEFAULT_ACTION,
    TEST_ACTION
)

from rl_mpc_training.utils.action_mapping import (
    map_action_to_mpc
)


def make_observation(distance=10.0):

    raw = np.zeros(30, dtype=np.float32)

    # Goal distance
    raw[4] = distance

    # LiDAR distances: all sectors have valid hits.
    raw[7:12] = 3.0

    raw[12:17] = 1.0
    raw[17:22] = 1.0

    # MPC parameters
    raw[25:30] = map_action_to_mpc(DEFAULT_ACTION)

    # Default stationary motion
    raw[22] = 0.0
    raw[23] = 0.0

    # Reference speed difference
    raw[24] = raw[29] - raw[22]

    return raw


def reward(prev, curr, phase='EPISODE_RUNNING',
           prev_action=None, curr_action=None):

    if prev_action is None:
        prev_action = DEFAULT_ACTION

    if curr_action is None:
        curr_action = DEFAULT_ACTION

    return compute_reward(
        prev,
        curr,
        prev_action,
        curr_action,
        dt_s=0.5,
        phase=phase
    )


def main():

    print('\n[1] Testing reward components')

    previous = make_observation(10.0)

    current = make_observation(9.75)

    # --------------------------------------------
    # Forward progress
    # --------------------------------------------

    forward = reward(previous, current)

    assert forward['total'] > 0.0

    print('[PASS] Forward progress rewarded')

    # --------------------------------------------
    # No progress
    # --------------------------------------------

    stationary = reward(
        previous,
        make_observation(10.0)
    )

    assert forward['total'] > stationary['total']

    print('[PASS] Stationary behavior less rewarded')

    # --------------------------------------------
    # Moving away from goal
    # --------------------------------------------

    backward = reward(
        previous,
        make_observation(10.1)
    )

    assert backward['total'] < stationary['total']

    print('[PASS] Moving away penalized')

    # --------------------------------------------
    # Path error
    # --------------------------------------------

    path_error = current.copy()
    path_error[3] = 0.5

    with_path_error = reward(
        previous,
        path_error
    )

    assert with_path_error['total'] < forward['total']

    print('[PASS] Path tracking error penalized')

    # --------------------------------------------
    # Heading error
    # --------------------------------------------

    heading_error = current.copy()
    heading_error[2] = 0.5

    with_heading_error = reward(
        previous,
        heading_error
    )

    assert with_heading_error['total'] < forward['total']

    print('[PASS] Heading error penalized')

    # --------------------------------------------
    # Obstacle-dependent speed penalty
    # --------------------------------------------

    def obstacle_reward(distance, speed):

        obs = current.copy()

        obs[7:12] = 3.0
        obs[7] = distance

        obs[22] = speed
        obs[24] = obs[29] - obs[22]

        return reward(previous, obs)


    # Test 1: No penalty in open space
    open_space = obstacle_reward(
        distance=3.0,
        speed=1.0
    )

    np.testing.assert_allclose(
        open_space['components']['clearance'],
        0.0,
        atol=1e-7
    )

    print('[PASS] High speed allowed in open space')


    # Test 2: Slow motion near obstacle
    near_slow = obstacle_reward(
        distance=0.3,
        speed=0.2
    )

    np.testing.assert_allclose(
        near_slow['components']['clearance'],
        0.0,
        atol=1e-7
    )

    print('[PASS] Slow motion near obstacle not penalized')


    # Test 3: High speed near obstacle
    near_fast = obstacle_reward(
        distance=0.3,
        speed=0.6
    )

    np.testing.assert_allclose(
        near_fast['components']['clearance'],
        -0.8,
        atol=1e-7
    )

    assert (
        near_fast['components']['clearance']
        < near_slow['components']['clearance']
    )

    print('[PASS] High speed near obstacle penalized')


    # Test 4: Penalty increases with speed
    medium_speed = obstacle_reward(
        distance=0.3,
        speed=0.5
    )

    high_speed = obstacle_reward(
        distance=0.3,
        speed=1.0
    )

    assert (
        high_speed['components']['clearance']
        < medium_speed['components']['clearance']
    )

    print('[PASS] Penalty increases with forward speed')


    # Test 5: Penalty increases as obstacle gets closer
    far_obstacle = obstacle_reward(
        distance=1.0,
        speed=0.8
    )

    near_obstacle = obstacle_reward(
        distance=0.4,
        speed=0.8
    )

    assert (
        near_obstacle['components']['clearance']
        < far_obstacle['components']['clearance']
    )

    print('[PASS] Penalty increases as obstacle gets closer')


    # Test 6: Intermediate distance interpolation
    intermediate = obstacle_reward(
        distance=0.75,
        speed=0.6
    )

    expected_limit = (
        0.2 + (1.0 - 0.2)
        * (0.75 - 0.4) / (1.5 - 0.4)
    )

    expected_penalty = (
        -2.0 * (0.6 - expected_limit)
    )

    np.testing.assert_allclose(
        intermediate['metrics']['obstacle_speed_limit_mps'],
        expected_limit,
        atol=1e-7
    )

    np.testing.assert_allclose(
        intermediate['components']['clearance'],
        expected_penalty,
        atol=1e-7
    )

    print('[PASS] Distance-dependent speed limit verified')


    # Test 7: Stationary robot near obstacle
    stationary_near = obstacle_reward(
        distance=0.3,
        speed=0.0
    )

    assert stationary_near['components']['clearance'] == 0.0

    print('[PASS] Stationary robot near obstacle not penalized')


    # Test 8: No forward penalty when reversing
    reverse_near = obstacle_reward(
        distance=0.3,
        speed=-0.1
    )

    assert reverse_near['components']['clearance'] == 0.0

    print('[PASS] Forward obstacle penalty ignores reverse motion')


    # Test 9: No obstacle detected
    no_obstacle = current.copy()

    no_obstacle[7:12] = 12.0
    no_obstacle[12:17] = 1.0
    no_obstacle[17:22] = 0.0

    no_obstacle[22] = 1.0
    no_obstacle[24] = no_obstacle[29] - no_obstacle[22]

    without_obstacle = reward(
        previous,
        no_obstacle
    )

    assert (
        without_obstacle['components']['clearance']
        == 0.0
    )

    assert (
        without_obstacle['metrics']['min_hit_distance_m']
        is None
    )

    print('[PASS] No clearance penalty without obstacle hits')

    # --------------------------------------------
    # Unknown LiDAR penalty disabled
    # --------------------------------------------

    unknown_scan = current.copy()

    unknown_scan[7] = 12.0
    unknown_scan[12] = 0.0
    unknown_scan[17] = 0.0

    with_unknown = reward(
        previous,
        unknown_scan
    )

    assert (
        with_unknown['components']['unknown_lidar']
        == 0.0
    )

    np.testing.assert_allclose(
        with_unknown['total'],
        forward['total'],
        rtol=0.0,
        atol=1e-8
    )

    np.testing.assert_allclose(
        with_unknown['metrics']['unknown_sector_fraction'],
        0.2,
        atol=1e-8
    )

    print('[PASS] Unknown LiDAR penalty disabled')
    print('[PASS] Unknown LiDAR diagnostics preserved')

    # --------------------------------------------
    # Adaptive MPC parameter variation
    # --------------------------------------------

    different_action = TEST_ACTION.copy()

    changed_observation = current.copy()

    changed_observation[25:30] = map_action_to_mpc(
        different_action
    )

    # Keep speed gap consistent with the new v_ref
    changed_observation[24] = (
        changed_observation[29]
        - changed_observation[22]
    )

    changed = reward(
        previous,
        changed_observation,
        curr_action=different_action
    )

    assert changed['total'] < forward['total']

    print('[PASS] Adaptive MPC parameter variation penalized')

    # --------------------------------------------
    # Reward independence from MPC weight magnitude
    # --------------------------------------------

    low_R_action = np.array(
        [-1.0, -1.0, -1.0, -1.0, -0.25],
        dtype=np.float32
    )

    high_R_action = np.array(
        [-1.0, -1.0, 1.0, 1.0, -0.25],
        dtype=np.float32
    )

    low_previous = previous.copy()
    low_current = current.copy()

    high_previous = previous.copy()
    high_current = current.copy()

    low_previous[25:30] = map_action_to_mpc(low_R_action)
    low_current[25:30] = map_action_to_mpc(low_R_action)

    high_previous[25:30] = map_action_to_mpc(high_R_action)
    high_current[25:30] = map_action_to_mpc(high_R_action)

    low_reward = reward(
        low_previous,
        low_current,
        prev_action=low_R_action,
        curr_action=low_R_action
    )

    high_reward = reward(
        high_previous,
        high_current,
        prev_action=high_R_action,
        curr_action=high_R_action
    )

    np.testing.assert_allclose(
        low_reward['total'],
        high_reward['total'],
        rtol=0.0,
        atol=1e-8
    )

    print('[PASS] Reward independent of absolute R weights')

    # --------------------------------------------
    # Control effort penalty
    # --------------------------------------------

    def effort_reward(v, omega):

        obs = current.copy()

        obs[22] = v
        obs[23] = omega

        obs[24] = obs[29] - obs[22]

        return reward(previous, obs)


    # Test 1: Stationary robot
    zero_effort = effort_reward(
        v=0.0,
        omega=0.0
    )

    assert (
        zero_effort['components']['control_effort']
        == 0.0
    )

    print('[PASS] Zero velocity produces zero effort penalty')


    # Test 2: Linear effort
    linear = effort_reward(
        v=0.5,
        omega=0.0
    )

    np.testing.assert_allclose(
        linear['components']['control_effort'],
        -0.0125,
        rtol=0.0,
        atol=1e-7
    )

    print('[PASS] Linear effort penalty verified')


    # Test 3: Angular effort
    angular = effort_reward(
        v=0.0,
        omega=0.5
    )

    np.testing.assert_allclose(
        angular['components']['control_effort'],
        -0.1,
        rtol=0.0,
        atol=1e-7
    )

    print('[PASS] Angular effort penalty verified')


    # Test 4: Combined control effort
    combined = effort_reward(
        v=0.5,
        omega=0.3
    )

    np.testing.assert_allclose(
        combined['components']['control_effort'],
        -0.0485,
        rtol=0.0,
        atol=1e-7
    )

    print('[PASS] Combined control effort verified')


    # Test 5: Maximum nominal effort
    maximum = effort_reward(
        v=1.0,
        omega=0.5
    )

    np.testing.assert_allclose(
        maximum['components']['control_effort'],
        -0.15,
        rtol=0.0,
        atol=1e-7
    )

    print('[PASS] Maximum nominal effort penalty verified')


    # Test 6: Direction independence
    positive = effort_reward(
        v=0.1,
        omega=0.3
    )

    negative = effort_reward(
        v=-0.1,
        omega=-0.3
    )

    np.testing.assert_allclose(
        positive['components']['control_effort'],
        negative['components']['control_effort'],
        rtol=0.0,
        atol=1e-7
    )

    print('[PASS] Effort penalty independent of motion direction')


    # Test 7: Penalty increases with linear velocity
    low_v = effort_reward(
        v=0.2,
        omega=0.0
    )

    high_v = effort_reward(
        v=0.8,
        omega=0.0
    )

    assert (
        high_v['components']['control_effort']
        < low_v['components']['control_effort']
    )

    print('[PASS] Effort penalty increases with linear speed')


    # Test 8: Penalty increases with angular velocity
    low_w = effort_reward(
        v=0.0,
        omega=0.1
    )

    high_w = effort_reward(
        v=0.0,
        omega=0.4
    )

    assert (
        high_w['components']['control_effort']
        < low_w['components']['control_effort']
    )

    print('[PASS] Effort penalty increases with angular speed')


    # Test 9: Reward component consistency
    assert len(combined['components']) == 9

    np.testing.assert_allclose(
        combined['total'],
        sum(combined['components'].values()),
        rtol=0.0,
        atol=1e-8
    )

    print('[PASS] Nine reward components included in total reward')

    # Test 10: Effort independent of adaptive R weights
    low_R_motion = low_current.copy()
    high_R_motion = high_current.copy()

    for obs in (low_R_motion, high_R_motion):

        obs[22] = 0.5
        obs[23] = 0.3
        obs[24] = obs[29] - obs[22]

    low_R_effort = reward(
        low_previous,
        low_R_motion,
        prev_action=low_R_action,
        curr_action=low_R_action
    )

    high_R_effort = reward(
        high_previous,
        high_R_motion,
        prev_action=high_R_action,
        curr_action=high_R_action
    )

    np.testing.assert_allclose(
        low_R_effort['components']['control_effort'],
        high_R_effort['components']['control_effort'],
        rtol=0.0,
        atol=1e-8
    )

    print('[PASS] Control effort independent of absolute R weights')

    # --------------------------------------------
    # Terminal rewards
    # --------------------------------------------

    print('\n[2] Testing terminal rewards')

    success = reward(
        previous,
        current,
        phase='EPISODE_SUCCESS'
    )

    collision = reward(
        previous,
        current,
        phase='EPISODE_COLLISION'
    )

    timeout = reward(
        previous,
        current,
        phase='EPISODE_TIMEOUT'
    )

    planning_failure = reward(
        previous,
        current,
        phase='EPISODE_PLANNING_FAILURE'
    )

    assert success['total'] > forward['total']

    assert collision['total'] < timeout['total']

    assert timeout['total'] < forward['total']

    assert planning_failure['total'] < forward['total']

    print('[PASS] Success rewarded')
    print('[PASS] Collision penalized')
    print('[PASS] Timeout penalized')
    print('[PASS] Planning failure penalized')

    # --------------------------------------------
    # Invalid input
    # --------------------------------------------

    print('\n[3] Testing invalid inputs')

    try:

        compute_reward(
            previous,
            current,
            DEFAULT_ACTION,
            DEFAULT_ACTION,
            dt_s=0.0
        )

    except ValueError:

        print('[PASS] Invalid time interval rejected')

    else:

        raise AssertionError('Invalid dt accepted')

    try:

        compute_reward(
            previous,
            current,
            DEFAULT_ACTION,
            DEFAULT_ACTION,
            dt_s=0.5,
            phase='EP_WAIT_GOAL_HOLD'
        )

    except ValueError:

        print('[PASS] Non-terminal HOLD rejected')

    else:

        raise AssertionError('Finalizing phase accepted')

    print('\n[4] Example reward breakdown')

    print('Total reward:', forward['total'])

    for name, value in forward['components'].items():

        print(f'{name}: {value:.6f}')

    print('\n[PASS] Reward function tests completed')


if __name__ == '__main__':
    main()
