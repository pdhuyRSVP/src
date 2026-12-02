#!/usr/bin/env python3
""" Persistent SAC-MPC training in Gazebo.

Features:
- Multiple episodes per session.
- Checkpoint and CSV after each completed episode.
- Automatic resume at the next global episode.
- Verify replay commands against acknowledged MPC actions.
- Stop after unsuccessful terminal events.
- No physical-robot support.

Only load checkpoints created by this project.
"""

import argparse
import sys
import shutil
import time
from pathlib import Path
from math import pi

import numpy as np
import torch

from rl_mpc_training.agents.sac_agent import SACAgent

from rl_mpc_training.training.sac_training_loop import (
    SACTrainingLoop,
    TrainingConfig,
)

from rl_mpc_training.training.sac_training_checkpoint import (
    save_checkpoint,
    load_checkpoint,
    export_training_csv,
)

from rl_mpc_training.utils.action_mapping import (
    map_action_to_mpc,
)

from rl_mpc_training.utils.sac_replay_buffer import (
    SACReplayBuffer,
)

from rl_mpc_training.utils.sac_training_action_adapter import (
    command_to_mpc_action,
)

from rl_mpc_training.utils.goal_sampler import (
    select_episode_goal,
)

# ======================================================
# Configuration
# ======================================================

SEED = 431

GOAL_CANDIDATES = (

    # Group 1: Bottom
    (10.0, 0.0, 0.0),
    (20.0, 0.0, pi / 2),
    (34.0, 0.0, -pi / 6),
    (43.0, 0.0, 0.0),
    (51.0, 0.0, pi),
    (60.0, 0.0, -pi / 4),

    # Group 2: Right
    # (63.0, 4.0, pi / 2),
    # (63.0, 10.0, 0.0),
    # (63.0, 13.0, -pi / 2),
    # (63.0, 16.0, pi),

    # Group 3: Top
    (10, 16.0, pi / 2),
    (25, 16.0, -pi / 3),
    (32.0, 16.0, 0.0),
    (47.0, 16.0, pi),
    (56.0, 16.0, -pi / 4),
    (61.0, 16.0, pi),
    (3.0, 16.0, pi / 2),
    (5.0, 16.0, -pi / 3),
    (7.0, 16.0, pi / 2),

    # Group 4: Left
    (0.0, 7.0, -pi / 2),
    (-2.0, 6.0, 0.0),
    (0.0, 12.0, pi),
    (-3.0, 5.0, 0.0),
    (0.0, 11.0, -pi / 2),
    (0.0, 16.0, pi / 2),
    (-4.0, 6.0, -pi / 2),
    (-3.0, 7.0, 0.0),

)

HOME_POSITION = (0.0, 0.0)

CONTINUABLE_TERMINAL_PHASES = frozenset({
    'EPISODE_SUCCESS',
    'EPISODE_COLLISION',
    'EPISODE_TIMEOUT',
    'EPISODE_PLANNING_FAILURE',
})

TOTAL_EPISODES = 3000

EPISODES_PER_SESSION = 3000

BUFFER_CAPACITY = 4096

MAX_EPISODE_WALL_SEC = 360.0

MAX_STARTUP_ATTEMPTS_PER_GOAL = 2

MAX_STARTUP_GOALS = 3

STARTUP_RETRY_DELAY_SEC = 0.5

MIN_FREE_DISK_MB = 80

RUN_DIR = (
    Path.home()
    / 'agv_ws'
    / 'sac_runs'
    / 'ep3000_clear'
)


def make_config(total_episodes=TOTAL_EPISODES):

    return TrainingConfig(
        episodes=total_episodes,
        max_episode_steps=500,
        warmup_steps=5,
        initial_random_steps=128,
        learning_starts=128,
        batch_size=64,
        updates_per_step=1,
        planning_failure_mode='external_interruption',
    )


# ======================================================
# 1. Timed SAC Agent
# ======================================================

class TimedSACAgent(SACAgent):

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.update_times_ms = []

    def update(self, batch):

        start = time.perf_counter()

        metrics = super().update(batch)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        self.update_times_ms.append(elapsed_ms)

        if (
            self.update_count == 1
            or self.update_count % 20 == 0
        ):

            print(
                f'[LEARN {self.update_count:05d}] '
                f'critic={metrics["critic_loss"]:.3f} '
                f'actor={metrics["actor_loss"]:.3f} '
                f'alpha={metrics["alpha"]:.4f} '
                f'update_ms={elapsed_ms:.1f}',
                flush=True,
            )

        return metrics


# ======================================================
# 2. Gazebo Environment Monitor
# ======================================================

class TrainingMonitor:

    def __init__(self,base,seed=SEED,goal_candidates=None,):

        self.base = base
        self.seed = seed

        self.goal_candidates = (
            tuple(
                tuple(goal)
                for goal in goal_candidates
            )
            if goal_candidates is not None
            else None
        )

        self.selected_goal = None

        self.observation_space = (
            base.observation_space
        )

        self.action_space = (
            base.action_space
        )

        self.episode_index = None
        self.episode_steps = 0
        self.episode_start = None

        self.confirmed_actions = {}

        self.step_times_ms = []
        self.actual_dt_s = []

    def _startup_goal_sequence(self):

        # Backward-compatible fixed-goal mode.
        if self.goal_candidates is None:
            return [None]

        goals = []
        seen = set()

        number_of_goals = len(self.goal_candidates)

        # Preserve deterministic goal selection.
        for offset in range(2 * number_of_goals):

            goal = select_episode_goal(
                goal_candidates=self.goal_candidates,
                episode_index=self.episode_index + offset,
                seed=self.seed,
                home=HOME_POSITION,
            )

            if goal in seen:
                continue

            seen.add(goal)
            goals.append(goal)

            if len(goals) >= MAX_STARTUP_GOALS:
                break

        return goals

    # --------------------------------------------------
    # Reset
    # --------------------------------------------------

    def reset(self, seed=None):

        if seed is None:
            raise ValueError(
                'Global episode seed is required'
            )

        # ==================================================
        # 1. Global episode index
        # ==================================================

        self.episode_index = int(seed) - self.seed

        if self.episode_index < 0:
            raise ValueError(
                'Invalid global episode index'
            )

        self.selected_goal = None
        self.episode_start = None
        self.episode_steps = 0

        # ==================================================
        # 2. Deterministic goal candidates
        # ==================================================

        goals = self._startup_goal_sequence()

        startup_failures = 0
        last_failure = None

        # ==================================================
        # 3. Bounded startup recovery
        # ==================================================

        for goal_index, goal in enumerate(goals, start=1):

            for attempt in range(
                1,
                MAX_STARTUP_ATTEMPTS_PER_GOAL + 1
            ):

                print(
                    f'\n[EP {self.episode_index:03d}] '
                    f'STARTUP '
                    f'goal={goal_index}/{len(goals)} '
                    f'attempt='
                    f'{attempt}/{MAX_STARTUP_ATTEMPTS_PER_GOAL} '
                    f'target={goal}',
                    flush=True,
                )

                try:

                    if goal is None:

                        obs, info = self.base.reset(
                            seed=seed
                        )

                    else:

                        obs, info = self.base.reset(
                            seed=seed,
                            options={
                                'goal': goal
                            }
                        )

                except Exception as exc:

                    # Import only when a reset exception occurs.
                    # This preserves CPU-only training tests
                    # that do not initialize ROS2.
                    from rl_mpc_training.env.rl_mpc_env import (
                        EpisodeStartupRetryableError
                    )

                    if not isinstance(
                        exc,
                        EpisodeStartupRetryableError
                    ):
                        raise

                    startup_failures += 1
                    last_failure = exc

                    print(
                        f'[RECOVERY] EP {self.episode_index:03d} '
                        f'startup failed: '
                        f'goal={goal}, '
                        f'failure_count={startup_failures}',
                        flush=True,
                    )

                    print(
                        '[RECOVERY] Episode Manager '
                        'confirmed a recoverable '
                        'pre-RESUME startup failure.',
                        flush=True,
                    )

                    time.sleep(
                        STARTUP_RETRY_DELAY_SEC
                    )

                    continue

                # ==========================================
                # 4. Successful startup
                # ==========================================

                info = dict(info)

                if info['phase'] != 'EPISODE_RUNNING':
                    raise RuntimeError(
                        'Episode reset did not reach RUNNING'
                    )

                self.selected_goal = goal

                if goal is not None:
                    info['selected_goal'] = goal

                info['startup_recovery_failures'] = (
                    startup_failures
                )

                self.episode_steps = 0
                self.episode_start = time.monotonic()

                print(
                    f'\n[EP {self.episode_index:03d}] '
                    f'RESET SUCCESS '
                    f'goal={goal} '
                    f'startup_failures={startup_failures}',
                    flush=True,
                )

                return obs, info

        # ==================================================
        # 5. Recovery attempts exhausted
        # ==================================================

        raise RuntimeError(
            f'Episode {self.episode_index} startup '
            f'recovery exhausted: '
            f'goals_tried={len(goals)}, '
            f'failures={startup_failures}. '
            'Training stopped safely.'
        ) from last_failure

    # --------------------------------------------------
    # Step
    # --------------------------------------------------

    def step(self, mpc_action):

        if self.episode_start is None:
            raise RuntimeError(
                'Call reset() before step()'
            )

        if (
            time.monotonic() - self.episode_start
            > MAX_EPISODE_WALL_SEC
        ):
            raise TimeoutError(
                'Episode wall-time limit exceeded'
            )

        expected_params = np.asarray(
            map_action_to_mpc(mpc_action),
            dtype=np.float64,
        )

        start = time.perf_counter()

        (
            next_obs,
            reward,
            terminated,
            truncated,
            info,
        ) = self.base.step(mpc_action)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        self.step_times_ms.append(
            elapsed_ms
        )

        self.episode_steps += 1

        # --------------------------------------------------
        # Record only ACK-confirmed MPC actions
        # --------------------------------------------------

        applied = bool(
            info['action_applied']
        )

        if applied:

            key = (
                self.episode_index,
                self.episode_steps
            )

            self.confirmed_actions[key] = (
                np.asarray(
                    mpc_action,
                    dtype=np.float32
                ).copy()
            )

        # --------------------------------------------------
        # Verify feedback during running transitions
        # --------------------------------------------------

        if not (terminated or truncated):

            if not applied:
                raise RuntimeError(
                    'Running MPC action not acknowledged'
                )

            np.testing.assert_allclose(
                info['raw_observation'][25:30],
                expected_params,
                rtol=0.0,
                atol=1e-5,
            )

        dt = info.get('actual_dt_s')

        if dt is not None:

            dt = float(dt)

            if not np.isfinite(dt) or dt <= 0:
                raise ValueError(
                    'Invalid actual_dt_s'
                )

            self.actual_dt_s.append(dt)

        if (
            self.episode_steps % 10 == 0
            or terminated
            or truncated
        ):

            print(
                f'[EP {self.episode_index:03d} '
                f'STEP {self.episode_steps:03d}] '
                f'phase={info["phase"]} '
                f'ack={applied} '
                f'mpc={np.round(expected_params, 3).tolist()} '
                f'r={float(reward):.3f}',
                flush=True,
            )

        return (
            next_obs,
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self):

        self.base.close()


# ======================================================
# 3. Verify stored commands for one completed episode
# ======================================================

def verify_episode_replay(
    buffer,
    monitor,
    episode_row
):

    ep = int(
        episode_row['episode_index']
    )

    count = 0

    # Read active physical slots without sampling.
    # This preserves Replay Buffer RNG state.

    for slot in range(len(buffer)):

        if int(buffer.episode_indices[slot]) != ep:
            continue

        step = int(
            buffer.step_indices[slot]
        )

        key = (ep, step)

        if key not in monitor.confirmed_actions:
            raise AssertionError(
                f'Missing MPC ACK for {key}'
            )

        reconstructed = command_to_mpc_action(
            buffer.observations[slot],
            buffer.actions[slot],
        )

        np.testing.assert_array_equal(
            reconstructed,
            monitor.confirmed_actions[key],
        )

        count += 1

    if count != episode_row['stored']:
        raise AssertionError(
            'Episode Replay Buffer count mismatch'
        )

    print(
        f'[PASS] Episode {ep}: '
        f'{count} SAC commands reproduce ACK actions'
    )


# ======================================================
# 4. Build, resume and run a training session
# ======================================================

def run_training_session(
    *,
    run_dir,
    config,
    env_factory,
    episodes_this_session,
    capacity=BUFFER_CAPACITY,
    seed=SEED,
    goal_candidates=None,
):

    if (
        type(episodes_this_session) is not int
        or episodes_this_session < 1
    ):
        raise ValueError(
            'episodes_this_session must be positive'
        )

    run_dir = Path(
        run_dir
    ).expanduser()

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    free_mb = (
        shutil.disk_usage(run_dir).free
        / (1024 * 1024)
    )

    if free_mb < MIN_FREE_DISK_MB:
        raise RuntimeError(
            f'Insufficient free disk space: '
            f'{free_mb:.1f} MB'
        )

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    agent = TimedSACAgent(
        obs_dim=30,
        action_dim=5,
        device='cpu',
        gamma=0.99,
        tau=0.005,
        init_alpha=0.2,
        automatic_entropy_tuning=True,
    )

    buffer = SACReplayBuffer(
        capacity=capacity,
        seed=seed,
    )

    # Environment will be attached after restoring state.
    trainer = SACTrainingLoop(
        env=None,
        agent=agent,
        buffer=buffer,
        config=config,
        seed=seed,
    )

    checkpoint = (
        run_dir / 'latest.pt'
    )

    # ==================================================
    # Restore existing session
    # ==================================================

    if checkpoint.exists():

        print(
            f'[RESUME] {checkpoint}',
            flush=True,
        )

        metadata = load_checkpoint(
            checkpoint,
            agent,
            buffer,
            trainer,
        )

        print(
            '[RESUME] '
            f'episodes={metadata["episodes"]} '
            f'env_steps={metadata["env_steps"]} '
            f'updates={metadata["updates"]} '
            f'replay={metadata["replay_size"]}',
            flush=True,
        )

        # Regenerate logs from the authoritative checkpoint.
        export_training_csv(
            run_dir / 'logs',
            trainer,
        )

    else:

        print(
            '[NEW RUN] Starting from initialized SAC',
            flush=True,
        )

    completed = len(
        trainer.episodes_log
    )

    # ==================================================
    # Do not continue after a failed terminal
    # ==================================================

    if completed:

        last_phase = (
            trainer.episodes_log[-1]['phase']
        )

        if last_phase not in CONTINUABLE_TERMINAL_PHASES:

            raise RuntimeError(
                'Previous completed episode ended with '
                f'{last_phase}. '
                'Automatic resume is not permitted.'
            )

        if last_phase != 'EPISODE_SUCCESS':

            print(
                '[RESUME] Previous episode ended with '
                f'{last_phase}. '
                'Terminal accepted for continued training.',
                flush=True,
            )

    remaining = (
        config.episodes - completed
    )

    if remaining < 0:
        raise RuntimeError(
            'Checkpoint exceeds configured episode target'
        )

    if remaining == 0:

        print(
            '[COMPLETE] Training target already reached'
        )

        return agent, buffer, trainer

    count = min(
        remaining,
        episodes_this_session
    )

    print(
        f'[SESSION] completed={completed} '
        f'new_episodes={count} '
        f'target={config.episodes}',
        flush=True,
    )

    # ==================================================
    # Initialize environment only when work remains
    # ==================================================

    monitor = None

    try:

        monitor = TrainingMonitor(
            env_factory(),
            seed=seed,
            goal_candidates=goal_candidates,
        )

        trainer.env = monitor

        # ==============================================
        # Execute exactly one episode per trainer call
        # ==============================================

        for _ in range(count):

            updates_before = (
                agent.update_count
            )

            trainer.run(
                max_new_episodes=1
            )

            row = trainer.episodes_log[-1]

            # Verify action semantics before checkpointing.
            verify_episode_replay(
                buffer,
                monitor,
                row,
            )

            if monitor.selected_goal is not None:

                # Verify selected goal belongs to
                # the episode that just completed.

                if monitor.episode_index != row['episode_index']:

                    raise RuntimeError(
                        'Episode goal metadata index mismatch'
                    )

                goal_x, goal_y, goal_yaw = (
                    monitor.selected_goal
                )

                row['goal_x'] = float(goal_x)
                row['goal_y'] = float(goal_y)
                row['goal_yaw'] = float(goal_yaw)

                print(
                    '[EPISODE GOAL] '
                    f'episode={row["episode_index"]} '
                    f'goal=({goal_x:.3f}, '
                    f'{goal_y:.3f}, '
                    f'{goal_yaw:.3f})',
                    flush=True,
                )

            # ==========================================
            # Save completed episode
            # ==========================================

            save_checkpoint(
                checkpoint,
                agent,
                buffer,
                trainer,
            )

            outputs = export_training_csv(
                run_dir / 'logs',
                trainer,
            )

            new_updates = (
                agent.update_count - updates_before
            )

            print(
                f'[SAVED EP {row["episode_index"]:03d}] '
                f'phase={row["phase"]} '
                f'steps={row["steps"]} '
                f'return={row["return"]:.3f} '
                f'stored={row["stored"]} '
                f'updates={new_updates} '
                f'buffer={len(buffer)} '
                f'alpha={agent.alpha:.4f}',
                flush=True,
            )

            print(
                f'[CHECKPOINT] {checkpoint}',
                flush=True,
            )

            print(
                f'[CSV] {outputs["episodes.csv"]}',
                flush=True,
            )

            # ==========================================
            # Continue after valid terminal
            # ==========================================

            terminal_phase = row['phase']

            if terminal_phase not in CONTINUABLE_TERMINAL_PHASES:

                print(
                    '[STOP] Non-continuable terminal: '
                    f'{terminal_phase}. '
                    'Checkpoint saved; training stopped.',
                    flush=True,
                )

                break

            if terminal_phase == 'EPISODE_SUCCESS':

                print(
                    '[CONTINUE] Episode completed successfully.',
                    flush=True,
                )

            else:

                print(
                    '[CONTINUE] Valid unsuccessful terminal: '
                    f'{terminal_phase}. '
                    'Next episode will reset robot to Home.',
                    flush=True,
                )

        # ==============================================
        # End-of-session statistics
        # ==============================================

        print(
            '\n[SESSION SUMMARY] '
            f'completed={len(trainer.episodes_log)}/'
            f'{config.episodes} '
            f'env_steps={trainer.total_env_steps} '
            f'stored={trainer.total_stored} '
            f'skipped={trainer.total_skipped} '
            f'updates={agent.update_count} '
            f'alpha={agent.alpha:.4f}',
            flush=True,
        )

        if agent.update_times_ms:

            times = np.asarray(
                agent.update_times_ms
            )

            print(
                '[TIMING] SAC update: '
                f'mean={times.mean():.1f} ms, '
                f'p95={np.percentile(times, 95):.1f} ms, '
                f'max={times.max():.1f} ms',
                flush=True,
            )

        if monitor.actual_dt_s:

            dt = np.asarray(
                monitor.actual_dt_s
            )

            print(
                '[TIMING] RL actual_dt: '
                f'mean={dt.mean():.3f} s, '
                f'max={dt.max():.3f} s',
                flush=True,
            )

        return agent, buffer, trainer

    finally:

        if monitor is not None:

            print(
                '[CLOSE] Requesting environment shutdown',
                flush=True,
            )

            monitor.close()

# ======================================================
# Training CLI Configuration
# ======================================================

def parse_training_args(argv=None):

    parser = argparse.ArgumentParser(
        description='SAC-MPC Long-Term Training'
    )

    parser.add_argument(
        '--training-mode',
        choices=['new', 'resume', 'auto'],
        default='auto',
    )

    parser.add_argument(
        '--total-episodes',
        type=int,
        default=TOTAL_EPISODES,
    )

    parser.add_argument(
        '--episodes-per-session',
        type=int,
        default=EPISODES_PER_SESSION,
    )

    parser.add_argument(
        '--run-dir',
        type=str,
        default=str(RUN_DIR),
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=SEED,
    )

    # Separate application arguments from ROS arguments.
    if argv is None:

        from rclpy.utilities import remove_ros_args

        argv = remove_ros_args(
            args=sys.argv
        )[1:]

    args = parser.parse_args(argv)

    if args.total_episodes < 1:
        parser.error(
            '--total-episodes must be positive'
        )

    if args.episodes_per_session < 1:
        parser.error(
            '--episodes-per-session must be positive'
        )

    if args.seed < 0:
        parser.error(
            '--seed must be nonnegative'
        )

    return args

# ======================================================
# 5. Main - Gazebo only
# ======================================================

def main():

    args = parse_training_args()

    run_dir = Path(
        args.run_dir
    ).expanduser().resolve()

    checkpoint = (
        run_dir / 'latest.pt'
    )

    # ================================================
    # 1. Validate selected training mode
    # ================================================

    if args.training_mode == 'new':

        if run_dir.exists() and any(run_dir.iterdir()):

            raise FileExistsError(
                'NEW training requires a new or empty '
                f'run directory: {run_dir}'
            )

    elif args.training_mode == 'resume':

        if not checkpoint.is_file():

            raise FileNotFoundError(
                'RESUME requires an existing checkpoint: '
                f'{checkpoint}'
            )

    # ================================================
    # 2. Display configuration
    # ================================================

    print(
        '\nStep 4.5.2a - '
        'SAC-MPC Training Configuration'
    )

    print(
        f'Training mode: {args.training_mode}\n'
        f'Total episodes: {args.total_episodes}\n'
        f'Episodes per session: '
        f'{args.episodes_per_session}\n'
        f'Seed: {args.seed}\n'
        f'Output: {run_dir}'
    )

    # ================================================
    # 3. Confirm training
    # ================================================

    answer = input(
        'Type TRAIN_CLEAR to continue: '
    ).strip().upper()

    if answer != 'TRAIN_CLEAR':

        print('Cancelled')
        return

    # ================================================
    # 4. Initialize training environment
    # ================================================

    from rl_mpc_training.env.rl_mpc_env import (
        RLMPCEnv
    )

    run_training_session(
        run_dir=run_dir,
        config=make_config(
            total_episodes=args.total_episodes
        ),
        env_factory=RLMPCEnv,
        episodes_this_session=(
            args.episodes_per_session
        ),
        capacity=BUFFER_CAPACITY,
        seed=args.seed,
        goal_candidates=GOAL_CANDIDATES,
    )


if __name__ == '__main__':
    main()
