#!/usr/bin/env python3
"""Display grouped mission plots and export individual subplots (no ROS dependency)."""
import argparse
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

PLOTS = {
    'trajectory': 'tracking', 'position_x': 'tracking', 'position_y': 'tracking',
    'heading': 'tracking', 'reference_position_error': 'tracking',
    'path_error': 'tracking', 'heading_error': 'tracking', 'goal_distance': 'tracking',
    'linear_velocity': 'velocity', 'angular_velocity': 'velocity',
    'linear_velocity_error': 'velocity', 'angular_velocity_error': 'velocity',
    'min_lidar_range': 'velocity',
    'solver_time': 'timing', 'solver_success': 'timing',
    'control_period_ros': 'timing', 'control_period_wall': 'timing',
    'control_execution_time': 'timing',
    'alpha_Qxy': 'adaptive', 'alpha_Qyaw': 'adaptive', 'alpha_Rv': 'adaptive',
    'alpha_Rw': 'adaptive', 'v_ref': 'adaptive',
}
GROUP_TITLES = {
    'tracking': 'Trajectory and tracking',
    'velocity': 'Velocity and clearance',
    'timing': 'MPC timing and solver',
    'adaptive': 'Adaptive MPC parameters',
}
PLOT_TITLES = {
    'trajectory': 'XY trajectory', 'position_x': 'X tracking',
    'position_y': 'Y tracking', 'heading': 'Heading tracking',
    'reference_position_error': 'Reference position error',
    'path_error': 'Logged path error', 'heading_error': 'Heading error',
    'goal_distance': 'Distance to goal', 'linear_velocity': 'Linear velocity',
    'angular_velocity': 'Angular velocity',
    'linear_velocity_error': 'Linear velocity error',
    'angular_velocity_error': 'Angular velocity error',
    'min_lidar_range': 'Minimum LiDAR range', 'solver_time': 'Solver time',
    'solver_success': 'Sampled solver success',
    'control_period_ros': 'Control period (ROS)',
    'control_period_wall': 'Control period (wall)',
    'control_execution_time': 'Control execution time',
    'alpha_Qxy': r'$\alpha_{Q_{xy}}$', 'alpha_Qyaw': r'$\alpha_{Q_\psi}$',
    'alpha_Rv': r'$\alpha_{R_v}$', 'alpha_Rw': r'$\alpha_{R_\omega}$',
    'v_ref': 'Adaptive reference velocity',
}
DATA = ('time x y yaw x_ref y_ref yaw_ref v_cmd w_cmd v_actual w_actual '
        'solver_id solver_time solver_success min_laser_range goal_x goal_y path_id num_path_points').split()
PATH = 'path_id point_index x y yaw'.split()
TIMING = 'time control_cycle_id ros_time period_ros period_wall execution_time solver_executed solver_time cmd_published'.split()
ADAP = 'time alpha_Qxy alpha_Qyaw alpha_Rv alpha_Rw v_ref'.split()


def read_csv(path, cols, allow_empty=False):
    df = pd.read_csv(path)
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    df = df[cols].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    if df.empty and not allow_empty:
        raise ValueError(f'{path.name}: no samples')
    if 'time' in df and (df.time.isna().any() or (df.time < 0).any() or (df.time.diff().dropna() < -1e-8).any()):
        raise ValueError(f'{path.name}: invalid/nonmonotonic mission time')
    return df


def point_to_polyline(points, line):
    """Distance to finite line segments, not just to vertices; bounded memory."""
    out = np.full(len(points), np.nan)
    line = np.asarray(line, dtype=float)
    if len(line) == 0 or not np.isfinite(line).all():
        return out
    if len(line) == 1:
        return np.linalg.norm(points - line[0], axis=1)
    a, d = line[:-1], np.diff(line, axis=0)
    denom = np.einsum('ij,ij->i', d, d)
    safe = np.where(denom > 0, denom, 1.)
    # Limit pairwise allocations even for long replanned paths.
    block = max(1, min(128, 250000 // max(len(a), 1)))
    for i in range(0, len(points), block):
        p = points[i:i+block]
        diff = p[:, None, :] - a[None, :, :]
        tau = np.clip(np.einsum('ijk,jk->ij', diff, d) / safe, 0, 1)
        residual = diff - tau[:, :, None] * d[None, :, :]
        out[i:i+len(p)] = np.sqrt(np.min(np.einsum('ijk,ijk->ij', residual, residual), axis=1))
    return out


def path_distances(data, paths):
    result = np.full(len(data), np.nan)
    for key, part in data.groupby('path_id', sort=False):
        if key not in paths:
            continue
        p = part[['x', 'y']].to_numpy(dtype=float)
        valid = np.isfinite(p).all(axis=1)
        result[part.index.to_numpy()[valid]] = point_to_polyline(p[valid], paths[key])
    return result


def finite(v):
    v = np.asarray(v, dtype=float)
    return v[np.isfinite(v)]


def stat(name, v, unit, rms=False):
    v = finite(v)
    if not len(v):
        print(f'{name}: N/A')
        return
    val = np.sqrt(np.mean(v*v)) if rms else np.mean(v)
    print(f'{name}: {val:.4f} {unit} (n={len(v)})')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path, help='Directory containing the mission CSV files')
    p.add_argument('--timestamp', help='YYYYMMDD_HHMMSS; defaults to latest data file')
    p.add_argument('--figures', nargs='+', choices=['all','tracking','velocity','timing','adaptive'], default=['all'])
    p.add_argument('--plots', nargs='+', choices=list(PLOTS), help='Select specific subplots instead of --figures')
    p.add_argument('--save-dir', type=Path, help='Output directory for saved figures')
    p.add_argument('--save-mode', choices=['individual','grouped','both'], default='individual',
                   help='Export individual subplots (default), grouped figures, or both')
    p.add_argument('--save-format', choices=['png','svg'], default='png')
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--no-show', action='store_true')
    p.add_argument('--control-dt', type=float, default=.1, help='Nominal MPC period in seconds')
    args = p.parse_args()
    if args.no_show and args.save_dir is None:
        p.error('--no-show requires --save-dir')
    if args.dpi <= 0 or not np.isfinite(args.control_dt) or args.control_dt <= 0:
        p.error('--dpi and --control-dt must be positive')
    if args.no_show:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11, 'legend.fontsize': 9,
                         'svg.fonttype': 'none', 'figure.figsize': (7.2,4.2)})
    root = args.run_dir.expanduser()
    stamp = args.timestamp
    if stamp is None:
        candidates = sorted(f for f in root.glob('mpc_data_*.csv') if re.fullmatch(r'mpc_data_\d{8}_\d{6}\.csv', f.name))
        if not candidates:
            raise ValueError(f'No mission data files in {root}')
        stamp = candidates[-1].stem.removeprefix('mpc_data_')
    if not re.fullmatch(r'\d{8}_\d{6}', stamp):
        raise ValueError('Timestamp must be YYYYMMDD_HHMMSS')
    def file(kind): return root / f'mpc_{kind}_{stamp}.csv'
    d = read_csv(file('data'), DATA)
    path = read_csv(file('path'), PATH, allow_empty=True)
    timing = read_csv(file('timing'), TIMING, allow_empty=True)
    afile = file('adap_params')
    adap = read_csv(afile, ADAP, allow_empty=True) if afile.exists() else pd.DataFrame(columns=ADAP)
    if not adap.empty and not np.isfinite(adap[ADAP].to_numpy(dtype=float)).all():
        raise ValueError(f'{afile.name}: invalid adaptive sample')
    print(f'Mission: {stamp} | data={len(d)} path={len(path)} timing={len(timing)} adaptive={len(adap)}')
    if adap.empty: print('No adaptive feedback samples; adaptive plots will be skipped.')
    paths = {key: part.sort_values('point_index')[['x','y']].to_numpy(dtype=float)
             for key, part in path.groupby('path_id', sort=False)}
    err = np.hypot(d.x-d.x_ref, d.y-d.y_ref)
    pe = path_distances(d, paths)
    he = np.arctan2(np.sin(d.yaw-d.yaw_ref), np.cos(d.yaw-d.yaw_ref))
    ge = np.hypot(d.x-d.goal_x, d.y-d.goal_y)
    # Report solver time per executed control cycle; not repeated cached values in data.
    executed = timing.loc[(timing.solver_executed == 1) & (timing.solver_time >= 0)]
    solver_status = d.loc[d.solver_id > 0].drop_duplicates('solver_id', keep='first')
    print(f'Logged duration: {d.time.iloc[-1]-d.time.iloc[0]:.3f} s')
    stat('Reference position RMSE', err, 'm', True)
    stat('Logged path RMSE', pe, 'm', True)
    stat('Heading RMSE', np.rad2deg(he), 'deg', True)
    stat('Linear velocity tracking RMSE', d.v_actual-d.v_cmd, 'm/s', True)
    stat('Angular velocity tracking RMSE', d.w_actual-d.w_cmd, 'rad/s', True)
    if len(finite(d.min_laser_range)): print(f'Minimum logged LiDAR range: {finite(d.min_laser_range).min():.4f} m')
    print(f'Final logged goal distance: {ge.iloc[-1]:.4f} m')
    st = finite(1000*executed.solver_time)
    if len(st): print(f'Solver time (executed cycles): mean={st.mean():.3f}, P95={np.percentile(st,95):.3f}, max={st.max():.3f} ms (n={len(st)})')
    ss = finite(solver_status.solver_success)
    if len(ss): print(f'Sampled solver success: {100*np.mean(ss==1):.2f}% (n={len(ss)} distinct logged solver IDs)')
    out = args.save_dir.expanduser() if args.save_dir else None
    if out: out.mkdir(parents=True, exist_ok=True)
    wanted = set(args.plots or [name for name,group in PLOTS.items() if 'all' in args.figures or group in args.figures])
    specs = {}
    def emit(name, ylabel, series, *, xy=False, baseline=None, step=False):
        if name not in wanted: return
        if not any(len(finite(y)) for x,y,label in series):
            print(f'Skip {name}: no valid data'); return
        specs[name] = (ylabel, series, xy, baseline, step)

    def draw(ax, name):
        ylabel, series, xy, baseline, step = specs[name]
        for i,(x,y,label) in enumerate(series):
            color = ('black','red') [min(i,1)]
            if xy and i == 0:
                ax.plot(x,y,color=color,linestyle='--',linewidth=1.15,label=label)
            elif step:
                ax.step(x,y,where='post',color=color,linewidth=1.3,label=label)
            else:
                ax.plot(x,y,color=color,linewidth=1.25,label=label)
        if baseline is not None: ax.axhline(baseline, color='red', ls='--', lw=1, label='Nominal period')
        ax.set(xlabel='X (m)' if xy else 'Time (s)', ylabel=ylabel)
        if xy: ax.set_aspect('equal', adjustable='datalim')
        if name == 'solver_success': ax.set_yticks([0,1]); ax.set_ylim(-.1,1.1)
        ax.grid(True,alpha=.25)
        if any(label for _,_,label in series) or baseline is not None: ax.legend(loc='best')
    t=d.time
    # Concatenate paths with NaN separators so replans are not connected artificially.
    used = [paths[k] for k in pd.unique(d.path_id) if k in paths]
    xy = np.concatenate([np.vstack((line,[[np.nan,np.nan]])) for line in used]) if used else np.empty((0,2))
    emit('trajectory','Y (m)',[(xy[:,0],xy[:,1],'Logged paths'),(d.x,d.y,'Robot trajectory')],xy=True)
    emit('position_x','X (m)',[(t,d.x_ref,'Reference'),(t,d.x,'Actual')])
    emit('position_y','Y (m)',[(t,d.y_ref,'Reference'),(t,d.y,'Actual')])
    # Unwrap continuous runs for display only; use wrapped angular difference for RMSE.
    yaw = np.asarray(d.yaw,dtype=float)
    yaw_unwrap = yaw.copy()
    idx = np.flatnonzero(np.isfinite(yaw))
    for run in np.split(idx,np.where(np.diff(idx)!=1)[0]+1):
        if len(run): yaw_unwrap[run]=np.unwrap(yaw[run])
    emit('heading','Heading (deg)',[(t,np.rad2deg(yaw_unwrap-he),'Reference'),(t,np.rad2deg(yaw_unwrap),'Actual')])
    emit('reference_position_error','Reference position error (m)',[(t,err,'')])
    emit('path_error','Logged path error (m)',[(t,pe,'')])
    emit('heading_error','Heading error (deg)',[(t,np.rad2deg(he),'')])
    emit('goal_distance','Goal distance (m)',[(t,ge,'')])
    emit('linear_velocity','Linear velocity (m/s)',[(t,d.v_cmd,'Command'),(t,d.v_actual,'Actual')])
    emit('angular_velocity','Angular velocity (rad/s)',[(t,d.w_cmd,'Command'),(t,d.w_actual,'Actual')])
    emit('linear_velocity_error','Linear velocity error (m/s)',[(t,d.v_actual-d.v_cmd,'')])
    emit('angular_velocity_error','Angular velocity error (rad/s)',[(t,d.w_actual-d.w_cmd,'')])
    emit('min_lidar_range','Minimum LiDAR range (m)',[(t,d.min_laser_range,'')])
    emit('solver_time','Solver time (ms)',[(executed.time,1000*executed.solver_time,'')])
    emit('solver_success','Solver success (sampled)',[(solver_status.time,solver_status.solver_success,'')],step=True)
    emit('control_period_ros','Control period, ROS (ms)',[(timing.time,1000*timing.period_ros.where(timing.period_ros>0),'')],baseline=1000*args.control_dt)
    emit('control_period_wall','Control period, wall (ms)',[(timing.time,1000*timing.period_wall.where(timing.period_wall>0),'')])
    emit('control_execution_time','Control execution time (ms)',[(timing.time,1000*timing.execution_time.where(timing.execution_time>=0),'')],baseline=1000*args.control_dt)
    if not adap.empty:
        for key, label in [('alpha_Qxy',r'$\alpha_{Q_{xy}}$'),('alpha_Qyaw',r'$\alpha_{Q_\psi}$'),('alpha_Rv',r'$\alpha_{R_v}$'),('alpha_Rw',r'$\alpha_{R_\omega}$')]:
            emit(key,label,[(adap.time,adap[key],'')],step=True)
        # Keep original timestamps; no artificial resampling of the feedback.
        emit('v_ref','Reference velocity (m/s)',[(adap.time,adap.v_ref,'')],step=True)
    # Display the selected plots in groups; export each subplot using the
    # same drawing routine on an independent, report-sized figure.
    individual_count = grouped_count = 0
    if out and args.save_mode in ('individual', 'both'):
        for name in specs:
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            draw(ax, name)
            fig.tight_layout()
            fig.savefig(out / f'{name}.{args.save_format}', dpi=args.dpi,
                        bbox_inches='tight', facecolor='white')
            plt.close(fig)
            individual_count += 1

    save_groups = bool(out and args.save_mode in ('grouped', 'both'))
    if not args.no_show or save_groups:
        for group, title in GROUP_TITLES.items():
            names = [name for name in specs if PLOTS[name] == group]
            if not names:
                continue
            # 8 tracking plots: 3 x 3. Other full groups: 2 x 3.
            # Smaller selections compact automatically.
            ncols = min(3, len(names))
            nrows = (len(names) + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                     figsize=(5.1*ncols, 3.45*nrows),
                                     num=f'{title} | {stamp}')
            for ax, name in zip(axes.flat, names):
                draw(ax, name)
                ax.set_title(PLOT_TITLES[name])
            for ax in list(axes.flat)[len(names):]:
                ax.set_visible(False)
            fig.suptitle(title, fontsize=14)
            fig.tight_layout(rect=(0, 0, 1, .95))
            if save_groups:
                fig.savefig(out / f'group_{group}.{args.save_format}',
                            dpi=args.dpi, bbox_inches='tight', facecolor='white')
                grouped_count += 1
            if args.no_show:
                plt.close(fig)
    if out:
        print(f'Saved {individual_count} individual and {grouped_count} grouped figures to {out}')
    if not args.no_show and specs:
        plt.show()
    if not specs:
        print('No requested figures could be generated.')

if __name__ == '__main__':
    try: main()
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        sys.exit(f'Error: {exc}')
