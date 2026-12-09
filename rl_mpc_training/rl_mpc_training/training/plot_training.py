#!/usr/bin/env python3
"""Read SAC training CSVs and display live or static diagnostics. No ROS required."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PHASES = {
    'EPISODE_SUCCESS': ('Success', 25.0),
    'EPISODE_COLLISION': ('Collision', -100.0),
    'EPISODE_TIMEOUT': ('Timeout', -30.0),
    'EPISODE_PLANNING_FAILURE': ('Planning failure', -30.0),
}
EP_COLS = ['episode_index', 'steps', 'return', 'phase', 'stored', 'skipped', 'updates', 'buffer_size', 'alpha']
UP_COLS = ['env_step', 'update_count', 'critic_loss', 'actor_loss', 'alpha_loss', 'alpha', 'target_q_mean', 'q1_mean', 'q2_mean', 'policy_entropy_estimate', 'bootstrap_fraction']


def rolling(s, window):
    # Full trailing window, not a centered window. No artificial early averages.
    return s.rolling(window, min_periods=window).mean()


def read_logs(folder):
    ep = pd.read_csv(folder / 'episodes.csv')
    up = pd.read_csv(folder / 'updates.csv')
    for df, cols, name in [(ep, EP_COLS, 'episodes.csv'), (up, UP_COLS, 'updates.csv')]:
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f'{name}: missing {sorted(missing)}')
    if ep.empty:
        raise ValueError('No completed episodes yet')
    ep = ep.sort_values('episode_index').reset_index(drop=True)
    up = up.sort_values('update_count').reset_index(drop=True)
    if not np.array_equal(ep['episode_index'].to_numpy(), np.arange(len(ep))):
        raise ValueError('Episode indices are not contiguous from zero')
    if not np.array_equal(up['update_count'].to_numpy(), np.arange(1, len(up) + 1)):
        raise ValueError('Update indices are not contiguous from one')
    if (ep['steps'] <= 0).any() or not (ep['stored'] + ep['skipped']).eq(ep['steps']).all():
        raise ValueError('Invalid episode step counters')
    # CSV files are replaced separately. Retry if read during the boundary.
    if int(ep['updates'].sum()) != len(up):
        raise RuntimeError('CSV pair temporarily inconsistent; retry on next refresh')
    if not up.empty and int(up['env_step'].max()) > int(ep['steps'].sum()):
        raise RuntimeError('Update CSV ahead of episode CSV')
    if not ep['phase'].isin(PHASES).all():
        raise ValueError('Unknown terminal phase in episodes.csv')
    return ep, up


def trend(ax, x, y, window, label, raw=True, **kwargs):
    if raw:
        ax.plot(x, y, alpha=.18, linewidth=.65, **kwargs)
    if len(y) >= window:
        ax.plot(x, rolling(y, window), linewidth=1.7, label=f'{label} MA{window}', **kwargs)
    elif not raw:
        ax.plot(x, y, linewidth=1.2, label=f'{label} (raw)', **kwargs)
    else:
        ax.plot(x, y, linewidth=1.0, label=f'{label} (raw)', **kwargs)


def finish(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc='best')


def render(ep, up, figures, w, uw, target_entropy):
    fig_ep, ax_ep, fig_up, ax_up = figures
    for ax in [*ax_ep.flat, *ax_up.flat]:
        ax.clear()
    x = ep['episode_index'] + 1
    n = len(ep)
    a = ax_ep.flat
    a[0].plot(x, ep['return'], alpha=.2, linewidth=.7, label='Raw')
    for window in sorted({w, 2*w}):
        if n >= window:
            a[0].plot(x, rolling(ep['return'], window), label=f'MA{window}')
    finish(a[0], 'Episode return (undiscounted)', 'Episode', 'Return')
    terminal = ep['phase'].map({k:v[1] for k,v in PHASES.items()})
    dense = ep['return'] - terminal
    trend(a[1], x, ep['return'] / ep['steps'], w, 'Total / step')
    trend(a[1], x, dense / ep['steps'], w, 'Dense / step')
    finish(a[1], 'Reward per step', 'Episode', 'Reward / step')
    for phase, (label, _) in PHASES.items():
        flags = ep['phase'].eq(phase).astype(float) * 100
        # Before full window, display explicitly labelled cumulative rate.
        if n >= w:
            a[2].plot(x, rolling(flags, w), label=label)
        else:
            a[2].plot(x, flags.expanding().mean(), label=label)
    a[2].set_ylim(-2,102)
    finish(a[2], f'Terminal rates ({"MA"+str(w) if n>=w else "cumulative"})', 'Episode', '%')
    ok = ep['phase'].eq('EPISODE_SUCCESS')
    a[3].scatter(x[ok], ep.loc[ok, 'steps'], s=7, alpha=.4, label='Success')
    a[3].scatter(x[~ok], ep.loc[~ok, 'steps'], s=7, alpha=.2, label='Other')
    # A rolling conditional mean over the last W episodes, not W successes.
    if n >= w:
        num = ep['steps'].where(ok, 0).rolling(w, min_periods=w).sum()
        den = ok.astype(int).rolling(w, min_periods=w).sum().replace(0, np.nan)
        a[3].plot(x, num/den, label=f'Success mean (last {w} ep)')
    finish(a[3], 'Episode length by outcome', 'Episode', 'Steps')
    a[4].plot(x, ep['alpha'], label='Alpha')
    finish(a[4], 'Entropy coefficient at episode end', 'Episode', 'Alpha')
    ratio = 100 * ep['skipped'] / ep['steps']
    trend(a[5], x, ratio, w, 'Skipped transitions')
    finish(a[5], 'Replay transition skip rate', 'Episode', '%')
    fig_ep.suptitle(f'SAC task performance | {n} completed episodes')

    b = ax_up.flat
    if not up.empty:
        t = up['env_step']
        for ax, col, title in [(b[0], 'critic_loss', 'Critic loss'), (b[1], 'actor_loss', 'Actor loss'), (b[2], 'alpha_loss', 'Alpha loss')]:
            trend(ax, t, up[col], uw, title)
            finish(ax, title, 'Environment step', 'Loss')
        # Log scale is useful only for strictly positive data.
        if (up['critic_loss'] > 0).all():
            b[0].set_yscale('log')
        for key, label in [('q1_mean','Q1 mean'),('q2_mean','Q2 mean'),('target_q_mean','Target Q mean')]:
            trend(b[3], t, up[key], uw, label, raw=False)
        finish(b[3], 'Critic estimates vs Bellman target', 'Environment step', 'Q')
        trend(b[4], t, up['policy_entropy_estimate'], uw, 'Entropy')
        b[4].axhline(target_entropy, linestyle='--', label=f'Target {target_entropy:g}')
        finish(b[4], 'Policy differential entropy', 'Environment step', 'Entropy (nats)')
        trend(b[5], t, 100*up['bootstrap_fraction'], uw, 'Bootstrap fraction')
        finish(b[5], 'Replay minibatch bootstrap fraction', 'Environment step', '%')
    else:
        for ax in b:
            ax.text(.5,.5,'No SAC updates yet', ha='center', va='center', transform=ax.transAxes)
    fig_up.suptitle(f'SAC optimizer diagnostics | {len(up)} updates')
    for fig in [fig_ep, fig_up]:
        fig.tight_layout(rect=(0,0,1,.95))
        fig.canvas.draw_idle()

    recent = ep.tail(w)
    print(f'\nEpisodes: {n} | env steps: {int(ep.steps.sum())} | updates: {len(up)} | buffer: {int(ep.buffer_size.iloc[-1])}')
    for name, data in [('All episodes', ep), (f'Last {len(recent)} episodes', recent)]:
        rates = data.phase.value_counts(normalize=True)*100
        summary = ', '.join(f'{label}={rates.get(phase,0):.1f}%' for phase,(label,_) in PHASES.items())
        success = data.loc[data.phase.eq('EPISODE_SUCCESS'), 'steps']
        print(f'{name}: return={data["return"].mean():.3f}; {summary}; success mean steps={success.mean():.2f}')
    print(f'Stored={int(ep.stored.sum())} | skipped={int(ep.skipped.sum())}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Run directory containing logs/')
    parser.add_argument('--window', type=int, default=50, help='Episode moving average window')
    parser.add_argument('--update-window', type=int, default=500, help='Update moving average window')
    parser.add_argument('--target-entropy', type=float, default=-5.0)
    parser.add_argument('--watch', type=float, default=0, metavar='SECONDS', help='Refresh interval; 0 = static')
    parser.add_argument('--save-dir', type=Path, default=None, help='Optional PNG output directory')
    parser.add_argument('--no-show', action='store_true', help='Save only; requires --save-dir')
    args = parser.parse_args()
    if args.window < 1 or args.update_window < 1 or args.watch < 0:
        parser.error('Windows must be positive and watch interval nonnegative')
    if args.no_show and (args.save_dir is None or args.watch):
        parser.error('--no-show requires --save-dir and static mode')
    folder = args.run_dir.expanduser() / 'logs'
    fig_ep, ax_ep = plt.subplots(2,3,figsize=(15,8), num='SAC episode performance')
    fig_up, ax_up = plt.subplots(2,3,figsize=(15,8), num='SAC update diagnostics')
    figures = fig_ep, ax_ep, fig_up, ax_up
    last_stamp = None
    if args.watch:
        plt.ion()
        plt.show(block=False)
    while True:
        try:
            stamp = tuple((folder / file).stat().st_mtime_ns for file in ('episodes.csv','updates.csv'))
            if stamp != last_stamp:
                ep, up = read_logs(folder)
                render(ep, up, figures, args.window, args.update_window, args.target_entropy)
                if args.save_dir:
                    out = args.save_dir.expanduser()
                    out.mkdir(parents=True, exist_ok=True)
                    fig_ep.savefig(out/'episode_performance.png', dpi=160)
                    fig_up.savefig(out/'update_diagnostics.png', dpi=160)
                last_stamp = stamp
        except (OSError, ValueError, RuntimeError) as exc:
            if not args.watch:
                raise SystemExit(str(exc))
            print(f'[WAIT] {exc}', flush=True)
        if not args.watch:
            if not args.no_show:
                plt.show()
            break
        until = time.monotonic() + args.watch
        while time.monotonic() < until:
            if not (plt.fignum_exists(fig_ep.number) and plt.fignum_exists(fig_up.number)):
                return
            plt.pause(min(.2, max(.001, until-time.monotonic())))


if __name__ == '__main__':
    main()
