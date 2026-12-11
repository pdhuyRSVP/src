#!/usr/bin/env python3
"""Plot SAC-MPC training CSVs, including optional episode statistics. No ROS required."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

PHASES = {
    'EPISODE_SUCCESS': ('Success', 25.0),
    'EPISODE_COLLISION': ('Collision', -100.0),
    'EPISODE_TIMEOUT': ('Timeout', -30.0),
    'EPISODE_PLANNING_FAILURE': ('Planning failure', -30.0),
}
REWARDS = ('progress', 'path', 'heading', 'clearance', 'unknown_lidar',
           'action_change', 'control_effort', 'time', 'terminal')
PARAMS = ('alpha_Qxy', 'alpha_Qyaw', 'alpha_Rv', 'alpha_Rw', 'v_ref')
REWARD_COLS = [f'reward_{key}_sum' for key in REWARDS]
MPC_COLS = [f'{p}_{s}' for p in PARAMS for s in ('mean', 'std')] + [
    'mission_time_s', 'initial_goal_distance_m', 'final_goal_distance_m',
    'path_rmse_m', 'heading_rmse_rad', 'mean_v_mps', 'mean_abs_omega_radps',
    'min_lidar_hit_m']
FILES = {
    'performance': ('episodes.csv', ['episode_index', 'steps', 'return', 'phase',
                    'stored', 'skipped', 'updates', 'buffer_size', 'alpha']),
    'learning': ('updates.csv', ['env_step', 'update_count', 'critic_loss',
                 'actor_loss', 'alpha_loss', 'alpha', 'target_q_mean',
                 'q1_mean', 'q2_mean', 'policy_entropy_estimate', 'bootstrap_fraction']),
    'reward': ('reward_components.csv', ['episode_index', *REWARD_COLS]),
    'adaptive': ('mpc_statistics.csv', ['episode_index', *MPC_COLS]),
}
OUTPUTS = dict(performance='episode_performance.png', learning='update_diagnostics.png',
               reward='reward_components.png', adaptive='mpc_statistics.png')

# Names follow the existing subplot order (row-major).
SUBPLOT_NAMES = {
    'performance': ('episode_return', 'reward_per_step', 'terminal_rates',
                    'episode_length', 'episode_alpha', 'replay_skip_rate'),
    'learning': ('critic_loss', 'actor_loss', 'alpha_loss', 'critic_estimates',
                 'policy_entropy', 'bootstrap_fraction'),
    'reward': tuple(f'reward_{key}' for key in REWARDS),
    'adaptive': (*PARAMS, 'tracking_rmse', 'mission_time',
                 'min_lidar_hit', 'final_goal_distance'),
}
PLOT_NAMES = tuple(name for names in SUBPLOT_NAMES.values() for name in names)


def save_individual_subplots(fig, axes, key, out, names, image_format, dpi):
    """Export each existing subplot, including its labels and twin axes.

    Hide other axes and the shared title only during export. This preserves
    the original artists, colors, data, legends, and GUI layout.
    """
    from matplotlib.transforms import Bbox

    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    primary = list(axes.flat)
    subplots = SUBPLOT_NAMES[key]
    if len(primary) != len(subplots):
        raise RuntimeError(f'{key}: subplot count mismatch')
    all_axes = list(fig.axes)
    original_visibility = {ax: ax.get_visible() for ax in all_axes}
    # Figure-level text contains the shared dashboard heading.
    text_visibility = {t: t.get_visible() for t in fig.texts}
    for ax, name in zip(primary, subplots):
        if name not in names:
            continue
        related = [ax]
        if key == 'adaptive' and name == 'tracking_rmse':
            related += [other for other in all_axes
                        if other.get_gid() == 'heading_twin']
        try:
            for other in all_axes:
                other.set_visible(other in related)
            for t in text_visibility:
                t.set_visible(False)
            boxes = [other.get_tightbbox(renderer) for other in related]
            boxes = [box for box in boxes if box is not None]
            if not boxes:
                raise RuntimeError(f'{name}: no exportable axes')
            # get_tightbbox uses display pixels; savefig expects inches.
            bbox = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
            bbox = bbox.padded(0.10)
            fig.savefig(out / f'{name}.{image_format}', dpi=dpi,
                        bbox_inches=bbox, facecolor='white')
        finally:
            for other, visible in original_visibility.items():
                other.set_visible(visible)
            for t, visible in text_visibility.items():
                t.set_visible(visible)
    fig.canvas.draw_idle()



def stamps(folder):
    result = []
    for filename, _ in FILES.values():
        try:
            s = (folder / filename).stat()
            result.append((s.st_ino, s.st_size, s.st_mtime_ns))
        except FileNotFoundError:
            result.append(None)
    return tuple(result)


def read_logs(folder):
    before = stamps(folder)
    data = {}
    for i, (key, (filename, cols)) in enumerate(FILES.items()):
        if before[i] is None and key in ('reward', 'adaptive'):
            continue  # Old training run.
        df = pd.read_csv(folder / filename)
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f'{filename}: missing {sorted(missing)}')
        index = 'update_count' if key == 'learning' else 'episode_index'
        df = df.sort_values(index).reset_index(drop=True)
        for col in cols:
            if col != 'phase':
                df[col] = pd.to_numeric(df[col], errors='raise')
                if np.isinf(df[col].to_numpy(dtype=float)).any():
                    raise ValueError(f'{filename}: infinite {col}')
        start = int(key == 'learning')
        if not np.array_equal(df[index].to_numpy(), np.arange(start, len(df)+start)):
            raise ValueError(f'{filename}: invalid {index}')
        data[key] = df
    if before != stamps(folder):
        raise RuntimeError('CSV changed during read; retry on next refresh')
    ep, up = data['performance'], data['learning']
    if ep.empty:
        raise ValueError('No completed episodes yet')
    required = [c for c in FILES['performance'][1] if c != 'phase']
    if ep[required].isna().any().any():
        raise ValueError('Missing core episode data')
    if (ep.steps <= 0).any() or not (ep.stored + ep.skipped).eq(ep.steps).all():
        raise ValueError('Invalid episode step counters')
    if ep.updates.sum() != len(up) or (not up.empty and up.env_step.max() > ep.steps.sum()):
        raise RuntimeError('Episode/update CSV snapshots not aligned')
    if not ep.phase.isin(PHASES).all():
        raise ValueError('Unknown terminal phase')
    for key in ('reward', 'adaptive'):
        if key in data and not data[key].episode_index.equals(ep.episode_index):
            # equals also checks dtype; compare actual indices instead.
            if not np.array_equal(data[key].episode_index, ep.episode_index):
                raise RuntimeError(f'{FILES[key][0]} not aligned with episodes.csv')
    if 'reward' in data:
        r = data['reward'][REWARD_COLS]
        complete = r.notna().all(axis=1)
        if (r.notna().any(axis=1) & ~complete).any():
            raise ValueError('Partial reward component row')
        if not np.allclose(r.loc[complete].sum(axis=1), ep.loc[complete, 'return'],
                           rtol=1e-7, atol=1e-6):
            raise ValueError('Reward component sums do not match episode return')
    return data, before


def rolling(y, window):
    return y.rolling(window, min_periods=window).mean()


def trend(ax, x, y, window, label, raw=True, color='black'):
    y = pd.Series(y, index=y.index, dtype=float)
    if not y.notna().any():
        return
    ma = rolling(y, window)
    if raw and ma.notna().any():
        line, = ax.plot(x, y, alpha=.18, linewidth=.65, color=color)
        color = line.get_color()
    if ma.notna().any():
        ax.plot(x, ma, linewidth=1.7, label=f'{label} MA{window}', color=color)
    else:
        ax.plot(x, y, linewidth=1, marker='.', markersize=2, label=f'{label} (raw)', color=color)


def finish(ax, title, ylabel, xlabel='Episode'):
    ax.set(title=title, ylabel=ylabel, xlabel=xlabel)
    ax.grid(True, alpha=.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc='best')


def empty_note(ax, text='No valid data'):
    ax.text(.5, .5, text, ha='center', va='center', transform=ax.transAxes)


def performance(ep, axes, w):
    x = ep.episode_index + 1
    a = axes.flat
    a[0].plot(x, ep['return'], color='black', alpha=.25, linewidth=.7, label='Raw')
    for window, color in zip((w, 2*w), ('black', 'red')):
        if len(ep) >= window:
            a[0].plot(x, rolling(ep['return'], window), color=color, label=f'MA{window}')
    finish(a[0], 'Episode return (undiscounted)', 'Return')
    terminal = ep.phase.map({k: v[1] for k, v in PHASES.items()})
    trend(a[1], x, ep['return']/ep.steps, w, 'Total / step', color='black')
    trend(a[1], x, (ep['return']-terminal)/ep.steps, w, 'Dense / step', color='red')
    finish(a[1], 'Reward per step', 'Reward / step')
    for (phase, (label, _)), color in zip(PHASES.items(), ('black', 'green', 'blue', 'red')):
        flags = 100 * ep.phase.eq(phase).astype(float)
        a[2].plot(x, rolling(flags, w) if len(ep)>=w else flags.expanding().mean(), color=color, label=label)
    a[2].set_ylim(-2, 102)
    finish(a[2], f'Terminal rates ({"MA"+str(w) if len(ep)>=w else "cumulative"})', '%')
    ok = ep.phase.eq('EPISODE_SUCCESS')
    a[3].scatter(x[ok], ep.loc[ok, 'steps'], s=7, color='black', alpha=.4, label='Success')
    a[3].scatter(x[~ok], ep.loc[~ok, 'steps'], s=7, color='red', alpha=.2, label='Other')
    if len(ep)>=w:
        num = ep.steps.where(ok, 0).rolling(w, min_periods=w).sum()
        den = ok.astype(int).rolling(w, min_periods=w).sum().replace(0, np.nan)
        a[3].plot(x, num/den, color='black', label=f'Success mean (last {w} ep)')
    finish(a[3], 'Episode length by outcome', 'Steps')
    a[4].plot(x, ep.alpha, color='black', label='Alpha')
    finish(a[4], 'Entropy coefficient at episode end', 'Alpha')
    trend(a[5], x, 100*ep.skipped/ep.steps, w, 'Skipped transitions')
    finish(a[5], 'Replay transition skip rate', '%')


def learning(up, axes, uw, target_entropy):
    a = axes.flat
    if up.empty:
        for ax in a:
            empty_note(ax, 'No SAC updates yet')
        return
    t = up.env_step
    for ax, col, title in zip(a, ('critic_loss', 'actor_loss', 'alpha_loss'),
                              ('Critic loss', 'Actor loss', 'Alpha loss')):
        trend(ax, t, up[col], uw, title)
        finish(ax, title, 'Loss', 'Environment step')
    if (up.critic_loss > 0).all():
        a[0].set_yscale('log')
    for (key, label), color in zip(
            [('q1_mean','Q1 mean'), ('q2_mean','Q2 mean'), ('target_q_mean','Target Q mean')],
            ('black', 'blue', 'red')):
        trend(a[3], t, up[key], uw, label, raw=False, color=color)
    finish(a[3], 'Critic estimates vs Bellman target', 'Q', 'Environment step')
    trend(a[4], t, up.policy_entropy_estimate, uw, 'Entropy')
    a[4].axhline(target_entropy, color='red', linestyle='--', label=f'Target {target_entropy:g}')
    finish(a[4], 'Policy differential entropy', 'Entropy (nats)', 'Environment step')
    trend(a[5], t, 100*up.bootstrap_fraction, uw, 'Bootstrap fraction')
    finish(a[5], 'Replay minibatch bootstrap fraction', '%', 'Environment step')


def reward_plot(ep, r, axes, w, mode):
    x = ep.episode_index+1
    for ax, key, col in zip(axes.flat, REWARDS, REWARD_COLS):
        y = r[col]
        if mode == 'per-step':
            y = y / ep.steps
        if y.notna().any():
            trend(ax, x, y, w, key.replace('_', ' ').title())
        else:
            empty_note(ax)
        finish(ax, key.replace('_', ' ').title(),
               'Reward / step' if mode == 'per-step' else 'Episode sum')


def adaptive_plot(ep, mpc, axes, w, v_ref_default):
    x = ep.episode_index + 1
    a = axes.flat
    names = (r'$\alpha_{Qxy}$', r'$\alpha_{Qyaw}$', r'$\alpha_{Rv}$', r'$\alpha_{Rw}$', r'$v_{ref}$')
    for i, (key, title, default) in enumerate(zip(PARAMS, names, (1, 1, 1, 1, v_ref_default))):
        ax = a[i]
        y, sd = mpc[f'{key}_mean'], mpc[f'{key}_std']
        if y.notna().any():
            lo = y - sd
            hi = y + sd
            if key in ('alpha_Rv', 'alpha_Rw'):
                # A linear mean +/- std band can extend below 1; omit that
                # nonpositive/out-of-domain part on the logarithmic display.
                lo = lo.clip(lower=1.0)
                ax.set_yscale('log')
            ax.fill_between(x.to_numpy(dtype=float), lo.to_numpy(dtype=float),
                            hi.to_numpy(dtype=float), color='black', alpha=.13, label='Mean +/- std (R lower >= 1)' if key.startswith('alpha_R') else 'Mean +/- std')
            trend(ax, x, y, w, 'Episode mean')
            ax.axhline(default, color='red', linestyle='--', linewidth=1, label='Fixed MPC')
        else:
            empty_note(ax)
        finish(ax, title, 'm/s' if key=='v_ref' else 'Multiplier')
    # RMSEs have different units. Recreate the twin axis once per redraw.
    ax = a[5]
    twin = ax.twinx()
    twin.set_gid('heading_twin')
    trend(ax, x, mpc.path_rmse_m, w, 'Path', color='black')
    trend(twin, x, mpc.heading_rmse_rad, w, 'Heading', color='red')
    ax.set(title='Tracking RMSE', xlabel='Episode', ylabel='Path (m)')
    twin.set_ylabel('Heading (rad)', color='red')
    twin.tick_params(axis='y', labelcolor='red')
    ax.grid(True, alpha=.25)
    h1,l1 = ax.get_legend_handles_labels()
    h2,l2 = twin.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1+h2,l1+l2,fontsize=8,loc='best')
    else:
        empty_note(ax)
    ok = ep.phase.eq('EPISODE_SUCCESS')
    for ax, col, title, unit in [(a[6], 'mission_time_s','Mission time (success only)','s'),
                                 (a[7], 'min_lidar_hit_m','Minimum valid LiDAR hit (running samples)','m'),
                                 (a[8], 'final_goal_distance_m','Final distance to tracking path endpoint','m')]:
        y = mpc[col]
        if col == 'mission_time_s':
            y = y.where(ok)
            ax.scatter(x[y.notna()], y.dropna(), s=8, color='black', alpha=.35, label='Success')
            count = y.notna().astype(int).rolling(w,min_periods=w).sum().replace(0,np.nan)
            avg = y.fillna(0).rolling(w,min_periods=w).sum()/count
            if avg.notna().any():
                ax.plot(x,avg,color='black',label=f'Success mean (last {w} ep)')
        else:
            trend(ax, x, y, w, title)
        if not y.notna().any():
            empty_note(ax)
        finish(ax,title,unit)


def print_summary(data, w):
    ep, up = data['performance'], data['learning']
    print(f'\nEpisodes: {len(ep)} | env steps: {int(ep.steps.sum())} | updates: {len(up)} | buffer: {int(ep.buffer_size.iloc[-1])}')
    for name, df in [('All episodes',ep),(f'Last {min(w,len(ep))} episodes',ep.tail(w))]:
        rates = df.phase.value_counts(normalize=True)*100
        summary = ', '.join(f'{label}={rates.get(phase,0):.1f}%' for phase,(label,_) in PHASES.items())
        print(f'{name}: return={df["return"].mean():.3f}; {summary}; success mean steps={df.loc[df.phase.eq("EPISODE_SUCCESS"),"steps"].mean():.2f}')
    for key, cols in [('reward',REWARD_COLS),('adaptive',MPC_COLS)]:
        if key in data:
            count = int(data[key][cols].notna().any(axis=1).sum())
            print(f'{FILES[key][0]}: {count}/{len(ep)} episodes with data')
        else:
            print(f'[INFO] {FILES[key][0]} not found (old run)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--window',type=int,default=50)
    p.add_argument('--update-window',type=int,default=500)
    p.add_argument('--target-entropy',type=float,default=-5.0)
    p.add_argument('--fixed-v-ref',type=float,default=.5,help='Reference line only (does not change MPC)')
    p.add_argument('--reward-mode',choices=('sum','per-step'),default='sum')
    p.add_argument('--figures',nargs='+',choices=['all',*FILES],default=['all'])
    p.add_argument('--watch',type=float,default=0,metavar='SECONDS')
    p.add_argument('--save-dir',type=Path)
    p.add_argument('--save-mode', choices=('individual', 'grouped', 'both'),
                   default='individual', help='Export separate subplots, dashboards, or both')
    p.add_argument('--save-plots', nargs='+', choices=['all', *PLOT_NAMES],
                   default=['all'], help='Select individual subplot names')
    p.add_argument('--save-format', choices=('png', 'svg'), default='png')
    p.add_argument('--dpi', type=int, default=300, help='Raster export resolution')
    p.add_argument('--no-show',action='store_true')
    args=p.parse_args()
    if args.window<1 or args.update_window<1 or not np.isfinite(args.watch) or args.watch<0:
        p.error('Windows must be positive and watch interval nonnegative')
    if not np.isfinite(args.fixed_v_ref) or args.fixed_v_ref<=0 or not np.isfinite(args.target_entropy):
        p.error('Invalid reference line values')
    if args.no_show and (args.save_dir is None or args.watch):
        p.error('--no-show requires --save-dir and static mode')
    if args.no_show:
        plt.switch_backend('Agg')
    selected=list(FILES) if 'all' in args.figures else list(dict.fromkeys(args.figures))
    if args.dpi < 1:
        p.error('--dpi must be positive')
    available_names = {name for key in selected for name in SUBPLOT_NAMES[key]}
    save_names = available_names if 'all' in args.save_plots else set(args.save_plots)
    if 'all' not in args.save_plots:
        if args.save_dir is None or args.save_mode == 'grouped':
            p.error('--save-plots requires --save-dir and individual or both mode')
        if not save_names <= available_names:
            p.error('Selected plots are outside --figures: ' + ', '.join(sorted(save_names - available_names)))
    folder=args.run_dir.expanduser()/'logs'
    figures={}
    closed=set()
    last_stamp=None
    if args.watch:
        plt.ion()
    try:
        while True:
            for key,(fig,_) in list(figures.items()):
                if not plt.fignum_exists(fig.number):
                    closed.add(key)
                    del figures[key]
            if all(k in closed for k in selected):
                return
            try:
                if stamps(folder)!=last_stamp:
                    data,snapshot=read_logs(folder)
                    ep=data['performance']
                    print_summary(data,args.window)
                    for key in selected:
                        if key in closed:
                            continue
                        if key not in data:
                            print(f'[INFO] Skip {key}: CSV not available')
                            continue
                        if key in ('reward','adaptive') and not data[key].drop(columns='episode_index').notna().any().any():
                            print(f'[INFO] Skip {key}: no logged statistics yet')
                            continue
                        if key not in figures:
                            rows=2 if key in ('performance','learning') else 3
                            figures[key]=plt.subplots(rows,3,figsize=(15,8 if rows==2 else 10),num=f'SAC {key}')
                        fig,axes=figures[key]
                        for ax in list(fig.axes):
                            if ax.get_gid()=='heading_twin':
                                ax.remove()
                        for ax in axes.flat:
                            ax.clear()
                        if key=='performance':
                            performance(ep,axes,args.window)
                        elif key=='learning':
                            learning(data[key],axes,args.update_window,args.target_entropy)
                        elif key=='reward':
                            reward_plot(ep,data[key],axes,args.window,args.reward_mode)
                        else:
                            adaptive_plot(ep,data[key],axes,args.window,args.fixed_v_ref)
                        fig.suptitle(f'SAC {key} | {len(ep)} completed episodes')
                        fig.tight_layout(rect=(0,0,1,.95))
                        fig.canvas.draw_idle()
                        if args.save_dir:
                            out=args.save_dir.expanduser()
                            out.mkdir(parents=True,exist_ok=True)
                            if args.save_mode in ('grouped', 'both'):
                                filename = Path(OUTPUTS[key]).with_suffix('.' + args.save_format)
                                fig.savefig(out / filename, dpi=args.dpi)
                            if args.save_mode in ('individual', 'both'):
                                save_individual_subplots(
                                    fig, axes, key, out / 'individual',
                                    save_names, args.save_format, args.dpi)
                    last_stamp=snapshot
            except (OSError,ValueError,RuntimeError) as exc:
                if not args.watch:
                    raise SystemExit(str(exc))
                print(f'[WAIT] {exc}',flush=True)
            if not args.watch:
                if not args.no_show and figures:
                    plt.show()
                break
            if figures:
                plt.show(block=False)
            until=time.monotonic()+args.watch
            while time.monotonic()<until:
                if figures and not any(plt.fignum_exists(f.number) for f,_ in figures.values()):
                    return
                delay=min(.2,max(.001,until-time.monotonic()))
                if figures:
                    plt.pause(delay)
                else:
                    time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        plt.close('all')


if __name__=='__main__':
    main()
