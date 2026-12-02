"""Report, CSV files and figures for benchmark.py. No ROS imports."""
import csv
import json
import math

import numpy as np

LABELS = {'cpu_package': 'CPU package (RAPL)', 'cpu_cores': 'CPU cores (RAPL)',
          'integrated_gpu': 'Intel integrated GPU (RAPL)', 'dram': 'Memory (RAPL)',
          'platform': 'Platform, psys (RAPL)', 'nvidia_gpu': 'NVIDIA GPU (nvidia-smi)',
          'laptop_battery': 'Whole laptop (battery)'}
ORDER = ['cpu_package', 'cpu_cores', 'integrated_gpu', 'dram', 'platform', 'nvidia_gpu',
         'laptop_battery']
COLOURS = {'cpu_package': '#257de0', 'nvidia_gpu': '#f47230', 'platform': '#00b894',
           'laptop_battery': '#6a4ce2'}
INK, MUTED, GRID, GRAY = '#191919', '#666666', '#e6e6e6', '#b5b5b5'


def pct(x):
    return '–' if x is None else f'{100 * x:.1f} %'


def metres(x):
    return '–' if x is None else f'{x:.2f} m'


def watts(x, sign=False):
    return '–' if x is None else (f'{x:+.1f} W' if sign else f'{x:.1f} W')


def accuracy_rows(results):
    def get(r, *keys):
        v = r['accuracy']
        for k in keys:
            v = v.get(k) if isinstance(v, dict) else None
        return v

    def err(r, kind):
        e = r['accuracy'][kind]['error']
        return '–' if not e.get('n') else f"{e['median_m']:.2f} / {e['p95_m']:.2f} m"

    return [
        ('Person tracked while in camera view', [pct(get(r, 'tracking', 'recall')) for r in results]),
        ('Tracking accuracy, MOTA', [pct(get(r, 'tracking', 'mota')) for r in results]),
        ('Position error, median / 95th percentile', [err(r, 'tracking') for r in results]),
        ('False tracks (samples)', [str(get(r, 'tracking', 'false_tracks')) for r in results]),
        ('ID switches', [str(get(r, 'tracking', 'id_switches')) for r in results]),
        ('Warning zone correct', [pct(get(r, 'zone', 'accuracy')) for r in results]),
        ('STOP missed (person in STOP area, not reported)',
         [f"{get(r, 'zone', 'missed_stop_s'):.1f} s of {get(r, 'zone', 'stop_expected_s'):.1f} s"
          for r in results]),
        ('False STOP', [f"{get(r, 'zone', 'false_stop_s'):.1f} s" for r in results]),
        ('Camera: person found in view', [pct(get(r, 'camera', 'recall')) for r in results]),
        ('Camera: position error, median / 95th', [err(r, 'camera') for r in results]),
        ('Camera: false detections', [str(get(r, 'camera', 'false_detections')) for r in results]),
        ('Lidar: person cluster found in view', [pct(get(r, 'lidar', 'recall')) for r in results]),
        ('Lidar: position error, median / 95th', [err(r, 'lidar') for r in results]),
        ('Lidar: other person-sized clusters per scan',
         ['–' if get(r, 'lidar', 'false_per_frame') is None
          else f"{get(r, 'lidar', 'false_per_frame'):.2f}" for r in results]),
    ]


def short_name(phase_name):
    return (phase_name.replace('Simulation + perception (', 'Perception (')
            .replace('Simulation only', 'Sim only'))


def power_labels(report):
    """Power sources worth showing, and a note for each one left out."""
    phases = report['phases']
    shown, notes = [], []
    for k in ORDER:
        values = [p['power']['power_w'].get(k) for p in phases]
        values = [v for v in values if v is not None]
        if not values:
            continue
        if k == 'platform':
            pairs = [(p['power']['power_w'].get('platform'), p['power']['power_w'].get('cpu_package'))
                     for p in phases]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if pairs and all(a < b for a, b in pairs):
                notes.append(f'Platform power (psys) is left out: it read at most '
                             f'{max(a for a, _ in pairs):.1f} W, less than the CPU package alone, '
                             'so this laptop does not report it.')
                continue
        if max(values) < 0.3:
            notes.append(f'{LABELS[k]} is left out: it stayed below 0.3 W in every phase.')
            continue
        shown.append(k)
    return shown, notes


def power_table(report):
    phases = report['phases']
    labels, _ = power_labels(report)
    rows = [(LABELS.get(k, k), [watts(p['power']['power_w'].get(k)) for p in phases]) for k in labels]
    return [short_name(p['name']) for p in phases], rows


def other_programs(power, threads):
    """CPU threads used by programs outside the benchmark and the system under test."""
    if 'other_cores_total' in power:
        return power['other_cores_total'], power.get('other_cores', {})
    pct_ = power.get('machine_cpu_pct')
    if pct_ is None or not threads:
        return None, {}
    return max(0.0, pct_ / 100 * threads - sum(power.get('cpu_cores', {}).values())), {}


def cpu_rows(report):
    phases = report['phases']
    threads = report['machine'].get('cpu_threads')
    names = sorted({k for p in phases for k in p['power'].get('cpu_cores', {})})
    rows = [(n, ['–' if n not in p['power']['cpu_cores'] else f"{p['power']['cpu_cores'][n]:.2f}"
                 for p in phases]) for n in names]
    other = [other_programs(p['power'], threads)[0] for p in phases]
    if any(o is not None for o in other):
        rows.append(('Other programs', ['–' if o is None else f'{o:.2f}' for o in other]))
    rows.append(('Whole machine, % of all threads',
                 ['–' if p['power'].get('machine_cpu_pct') is None
                  else f"{p['power']['machine_cpu_pct']:.0f} %" for p in phases]))
    return rows


def sensor_lines(sensors):
    lines = []
    lidar, camera = (sensors or {}).get('lidar'), (sensors or {}).get('camera')

    def f0(x, unit=''):
        return '?' if x is None else f'{x:.0f}{unit}'
    if lidar:
        lines.append(f"- Simulated lidar: {f0(lidar.get('horizontal_samples'))} x "
                     f"{f0(lidar.get('vertical_samples'))} rays over "
                     f"{f0(lidar.get('horizontal_fov_deg'))} degrees, {f0(lidar.get('rate_hz'), ' Hz')}")
    if camera:
        lines.append(f"- Simulated RGB-D camera: {f0(camera.get('width'))} x {f0(camera.get('height'))}, "
                     f"{f0(camera.get('horizontal_fov_deg'))} degree horizontal view, "
                     f"{f0(camera.get('rate_hz'), ' Hz')}")
    return lines


def md_table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join([name] + list(values)) + ' |' for name, values in rows]
    return '\n'.join(lines)


def text_table(header, rows, first=52, width=None):
    width = width or max(16, 2 + max(len(h) for h in header[1:]))
    lines = [header[0].ljust(first) + ''.join(h.rjust(width) for h in header[1:])]
    lines += [name.ljust(first) + ''.join(v.rjust(width) for v in values) for name, values in rows]
    return '\n'.join(lines)


def added_rows(report):
    results = report['results']
    shown, _ = power_labels(report)
    keys = [k for k in ('cpu_package', 'nvidia_gpu', 'platform', 'laptop_battery')
            if k in shown and any(k in r['added_power_w'] for r in results)]
    rows = [(LABELS[k], [watts(r['added_power_w'].get(k), sign=True) for r in results]) for k in keys]
    rows.append(('CPU package + NVIDIA GPU', [watts(r['added_total_w'], sign=True) for r in results]))
    rows.append(('Energy per processed camera frame',
                 ['–' if r['energy_per_camera_frame_j'] is None
                  else 'within noise' if r['energy_per_camera_frame_j'] <= 0
                  else f"{r['energy_per_camera_frame_j']:.2f} J" for r in results]))
    return rows


def machine_line(m):
    gpu = f", {m['gpu']} (driver {m['gpu_driver']})" if m.get('gpu') else ''
    ac = {True: 'plugged in', False: 'on battery', None: 'power source unknown'}[m.get('on_ac_power')]
    return f"{m.get('cpu')}, {m.get('cpu_threads')} threads, {m.get('ram_gb')} GB RAM{gpu}; {ac}"


def summary_text(report):
    results = report['results']
    names = [r['name'] for r in results]
    sim = ', '.join(f"{r['accuracy']['sim_seconds']:.0f} s" for r in results)
    out = [f"Oseater perception benchmark   {report['created']}",
           f"Machine: {machine_line(report['machine'])}", '',
           f'ACCURACY  (simulation time scored per setting: {sim})',
           text_table(['', *names], accuracy_rows(results)), '']
    header, rows = power_table(report)
    power = text_table(['', *header], rows) if rows else 'Not measured on this machine (see warnings).'
    out += ['POWER  (average over each phase)', power, '']
    out += [f'  ({n})' for n in power_labels(report)[1]]
    out += ['', 'ADDED BY PERCEPTION  (setting minus simulation only)',
            text_table(['', *names], added_rows(report)), '',
            'CPU THREADS IN USE  (1.00 = one thread fully busy)',
            text_table(['', *header], cpu_rows(report)), '']
    for w in report['warnings']:
        out.append('WARNING: ' + w)
    return '\n'.join(out) + '\n'


def report_md(report, figures):
    results = report['results']
    names = [f"`{r['name']}`" for r in results]
    s = report['settings']
    header, rows = power_table(report)
    lines = [
        '# Person detection benchmark: accuracy and power', '',
        f"Measured on {report['created'][:10]}: {machine_line(report['machine'])}.", '',
        f"A simulated person walks a fixed path in front of the robot ({s['loop_seconds']:.0f} s "
        f"per loop, {s['loops']} loops scored per setting). Every "
        'output of the perception nodes is compared with the person\'s exact position, taken '
        'from the scripted path in the world file. Power is measured while the laptop runs '
        'the simulation alone and then with the perception nodes.', '',
    ]
    if 'summary' in figures:
        lines += [f"![Accuracy and power summary]({figures['summary']})", '']
    lines += ['## Accuracy', '', md_table(['', *names], accuracy_rows(results)), '',
              f"A track or detection counts when it is within {s['gate_m']:.1f} m of the person's "
              'centre. "In view" means inside the camera image (lidar: inside its '
              f"{2 * s['perception_params']['half_fov_deg']:.0f} degree field of view) and within "
              f"{s['perception_params']['max_range']:.0f} m. "
              'MOTA = 1 - (misses + false tracks + ID switches) / visible samples. Errors include the gap between the visible body surface and its centre '
              '(about 0.1 m). The warning zone is checked against the zone the true position falls '
              'in, also when the person is outside the camera view.', '']
    if 'tracking' in figures:
        lines += [f"![Tracking against the true path]({figures['tracking']})", '']
    lines += ['## Power', '',
              md_table(['', *header], rows) if rows else 'Not measured on this machine (see warnings).',
              '',
              '**Added by perception** (each setting minus the average of the two simulation-only '
              'phases):', '', md_table(['', *names], added_rows(report)), '',
              'CPU package power comes from Intel RAPL (cores, integrated GPU and memory controller '
              'on the CPU chip). NVIDIA GPU power is the board power reported by nvidia-smi. Battery '
              'power, when shown, is the whole laptop and is only available while unplugged. '
              'Screen, fans and other parts are not in the RAPL or GPU numbers.']
    lines += [' '.join(power_labels(report)[1]), '']
    if 'power' in figures:
        lines += [f"![Power over time]({figures['power']})", '']
    if any(p['power'].get('cpu_cores') for p in report['phases']):
        lines += ['### CPU use by component', '',
                  'Average CPU threads in use (1.00 = one thread fully busy). "Other programs" is '
                  'everything else running on the laptop at the time.', '',
                  md_table(['', *header], cpu_rows(report)), '']
    lines += ['## Setup', '',
              f"- World: `{s['world'].rsplit('/', 1)[-1]}`, actor `{s['actor']}`; "
              f"robot pose {s['robot_pose']}",
              f"- Lidar node: {s['lidar_impl']}; Gazebo window and RViz: "
              f"{'on' if s['gui'] else 'off'}",
              *sensor_lines(s.get('sensors')),
              "- Settings: " + ', '.join(f"`{r['name']}` = device {r['device']}, image size "
                                          f"{r['image_size']}" for r in results),
              "- Simulation speed while scoring (real-time factor): " + ', '.join(
                  f"`{r['name']}` {r['real_time_factor']:.2f}" for r in results
                  if r['real_time_factor'] is not None),
              f"- Software: ROS {report['machine'].get('ros_distro')}, Python "
              f"{report['machine'].get('python')}, PyTorch {report['machine'].get('torch')}, "
              f"Ultralytics {report['machine'].get('ultralytics')}", '',
              'Limits: one simulated person on flat, empty ground; a single run, so differences '
              'of a watt or two between settings can be noise; the laptop heats up during the run. '
              'These are simulation results, not real-world performance.', '']
    if report['warnings']:
        lines += ['## Warnings', ''] + [f'- {w}' for w in report['warnings']] + ['']
    return '\n'.join(lines)


# ------------------------------------------------------------------------------- figures
def _style(plt):
    plt.rcParams.update({
        'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
        'ytick.color': MUTED, 'axes.edgecolor': GRID, 'axes.spines.top': False,
        'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})


def fig_summary(plt, report, path):
    results = report['results']
    names = [r['name'] for r in results]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(results))
    mota = [100 * (r['accuracy']['tracking']['mota'] or 0) for r in results]
    a.bar(x, mota, color=GRAY, width=0.5)
    for xi, v, r in zip(x, mota, results):
        e = r['accuracy']['tracking']['error']
        note = f"\nmedian error {e['median_m']:.2f} m" if e.get('n') else ''
        a.text(xi, v + 1.5, f'{v:.1f} %{note}', ha='center', va='bottom', fontsize=9)
    a.set_xticks(x, names)
    a.set_ylim(0, 125)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_ylabel('Tracking accuracy, MOTA %')
    a.set_title('Accuracy', loc='left', fontweight='bold')
    a.grid(axis='x', visible=False)
    cpu = [r['added_power_w'].get('cpu_package') for r in results]
    gpu = [r['added_power_w'].get('nvidia_gpu') for r in results]
    if any(v is not None for v in cpu + gpu):
        c = np.array([v or 0.0 for v in cpu])
        g = np.array([v or 0.0 for v in gpu])
        if any(v is not None for v in cpu):
            b.bar(x, c, color=COLOURS['cpu_package'], width=0.5, label='CPU package',
                  edgecolor='white', linewidth=2)
        if any(v is not None for v in gpu):
            b.bar(x, g, bottom=np.where(c > 0, c, 0), color=COLOURS['nvidia_gpu'], width=0.5,
                  label='NVIDIA GPU', edgecolor='white', linewidth=2)
        for xi, total in zip(x, c + g):
            b.text(xi, max(total, 0) + 0.3, f'{total:+.1f} W', ha='center', va='bottom',
                   fontsize=10, fontweight='bold')
        b.axhline(0, color=MUTED, lw=0.8)
        b.legend(frameon=False, fontsize=8.5, loc='upper left')
        b.set_ylim(min(0, (c + g).min() * 1.3), max(1, (c + g).max() * 1.35))
    else:
        b.text(0.5, 0.5, 'Power not measured\n(see warnings in the report)', ha='center',
               va='center', transform=b.transAxes, color=MUTED)
        b.set_axis_off()
    b.set_xticks(x, names)
    b.set_ylabel('Watts added by perception')
    b.set_title('Power added by perception', loc='left', fontweight='bold')
    b.grid(axis='x', visible=False)
    fig.text(0.01, 0.01, 'Simulated walking person. Power = setting minus simulation only.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_power(plt, report, timeline, path):
    series = timeline
    t_start = report['phases'][0]['wall'][0] if report['phases'] else None
    if not series or t_start is None:
        return False
    fig, ax = plt.subplots(figsize=(10, 3.8))
    drawn = False
    shown, _ = power_labels(report)
    for label in [k for k in ('cpu_package', 'nvidia_gpu', 'platform', 'laptop_battery')
                  if k in shown]:
        pts = [(t, row[label]) for t, row in series if label in row]
        if len(pts) < 3:
            continue
        t = (np.array([p[0] for p in pts]) - t_start) / 60
        v = np.array([p[1] for p in pts])
        k = 5                                            # about 2.5 s moving average
        smooth = np.convolve(v, np.ones(k) / k, mode='same') if len(v) > k else v
        ax.plot(t, smooth, color=COLOURS[label], lw=1.6, label=LABELS[label])
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    top = ax.get_ylim()[1]
    for i, ph in enumerate(report['phases']):
        a, b = ((np.array(ph['wall']) - t_start) / 60)
        if i % 2 == 0:
            ax.axvspan(a, b, color='#f2f2f2', lw=0, zorder=0)
        short = ph['name'].replace('Simulation + perception', 'Sim + perception').replace(
            'Simulation only', 'Sim only')
        ax.text((a + b) / 2, top * 1.02, short, ha='center', va='bottom', fontsize=7.5,
                color=MUTED, rotation=0, wrap=True)
    ax.set_ylim(0, top * 1.12)
    ax.set_xlabel('Minutes since start')
    ax.set_ylabel('Watts (2.5 s average)')
    ax.legend(frameon=False, fontsize=8.5, loc='upper left', ncol=4, bbox_to_anchor=(0, -0.18))
    ax.set_title('Power over the benchmark', loc='left', fontweight='bold', pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def fig_tracking(plt, report, trajectory, robot_pose, path):
    results = report['results']
    p = report['settings']['perception_params']
    fig = plt.figure(figsize=(11, 4.2 + 1.6 * max(0, len(results) - 1)))
    gs = fig.add_gridspec(len(results), 2, width_ratios=[1, 1.5])
    top = fig.add_subplot(gs[:, 0])
    front, half = p['robot_front_x'], p['corridor_half_width']
    for length, colour, name in ((p['slow_distance'], '#f47230', 'SLOW'),
                                 (p['stop_distance'], '#d93a3a', 'STOP')):
        top.add_patch(plt.Rectangle((-half, front), 2 * half, length, color=colour, alpha=0.10, lw=0))
        top.text(half + 0.1, front + length, name, color=MUTED, fontsize=8, va='center')
    top.add_patch(plt.Rectangle((-0.37, -0.65), 0.74, 1.32, color=GRAY))
    top.text(0, 0, 'robot', ha='center', va='center', fontsize=8)
    rx, ry, ryaw = robot_pose
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    ts = np.linspace(0, trajectory.period, 400)
    path_xy = []
    for t in ts:
        x, y, _ = trajectory.position(t)
        path_xy.append((c * (x - rx) - s * (y - ry), s * (x - rx) + c * (y - ry)))
    path_xy = np.array(path_xy)
    top.plot(-path_xy[:, 1], path_xy[:, 0], color=GRAY, lw=5, alpha=0.7, solid_capstyle='round',
             label='True path')
    first = results[0]
    pts = np.array([row[4][1] for row in first['timeline'] if row[4] is not None])
    if len(pts):
        top.plot(-pts[:, 1], pts[:, 0], '.', color='#257de0', ms=3.5,
                 label=f"Tracked person ({first['name']})")
    top.set_aspect('equal')
    top.set_xlim(-3, 3)
    top.set_ylim(-0.9, 6.2)
    top.set_xlabel('Left - right, m')
    top.set_ylabel('Forward, m')
    top.set_title('Top view', loc='left', fontweight='bold')
    top.legend(frameon=False, fontsize=8.5, loc='upper left')
    gate = report['settings']['gate_m']
    for i, r in enumerate(results):
        ax = fig.add_subplot(gs[i, 1])
        t = np.array([row[0] for row in r['timeline']])
        e = np.array([np.nan if row[3] is None or not row[2] else min(row[3], gate * 1.6)
                      for row in r['timeline']])
        hidden = np.array([not row[2] for row in r['timeline']])
        if hidden.any():
            ax.fill_between(t, 0, gate * 1.6, where=hidden, color='#f2f2f2', lw=0,
                            label='Person outside camera view')
        ax.plot(t, e, color='#257de0', lw=1.2, label='Tracking error')
        ax.axhline(gate, color=MUTED, lw=0.8, ls='--')
        ax.text(t.max() if len(t) else 1, gate, ' match limit', va='bottom', ha='right',
                fontsize=7.5, color=MUTED)
        ax.set_ylim(0, gate * 1.6)
        ax.set_ylabel('Error, m')
        m = r['accuracy']['tracking']
        ax.set_title(f"Setting {r['name']}: MOTA {pct(m['mota'])}, median error "
                     f"{metres(m['error'].get('median_m'))}", loc='left', fontweight='bold',
                     fontsize=10)
        if i == len(results) - 1:
            ax.set_xlabel('Simulation time, s')
        if i == 0:
            ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(out, report, timeline, trajectory, robot_pose):
    files = []
    for r in report['results']:
        safe = r['name'].replace(':', '_')
        with open(out / f'tracking_{safe}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['sim_time_s', 'true_x', 'true_y', 'in_camera_view', 'error_m',
                        'track_id', 'track_x', 'track_y'])
            for t, xy, visible, err, track in r['timeline']:
                w.writerow([f'{t:.3f}', f'{xy[0]:.3f}', f'{xy[1]:.3f}', int(visible),
                            '' if err is None else f'{err:.3f}',
                            '' if track is None else track[0],
                            '' if track is None else f'{track[1][0]:.3f}',
                            '' if track is None else f'{track[1][1]:.3f}'])
        files.append(out / f'tracking_{safe}.csv')
        with open(out / f'zones_{safe}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['sim_time_s', 'expected', 'reported'])
            for t, (expected, reported) in r['zones']:
                w.writerow([f'{t:.3f}', expected, reported])
        files.append(out / f'zones_{safe}.csv')
    with open(out / 'power.csv', 'w', newline='') as f:
        w = csv.writer(f)
        labels = sorted({k for _, row in timeline for k in row})
        w.writerow(['unix_time', 'phase'] + [f'{k}_w' for k in labels])
        for t, row in timeline:
            phase = next((p['name'] for p in report['phases'] if p['wall'][0] <= t <= p['wall'][1]), '')
            w.writerow([f'{t:.2f}', phase] + ['' if k not in row else f'{row[k]:.2f}' for k in labels])
    files.append(out / 'power.csv')

    figures = {}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        _style(plt)
        (out / 'figures').mkdir(exist_ok=True)
        fig_summary(plt, report, out / 'figures' / 'summary.png')
        figures['summary'] = 'figures/summary.png'
        fig_tracking(plt, report, trajectory, robot_pose, out / 'figures' / 'tracking.png')
        figures['tracking'] = 'figures/tracking.png'
        if fig_power(plt, report, timeline, out / 'figures' / 'power.png'):
            figures['power'] = 'figures/power.png'
        files += [out / v for v in figures.values()]
    except ImportError:
        report['warnings'].append('matplotlib not installed: no figures.')

    slim = dict(report)
    slim['results'] = [{k: v for k, v in r.items() if k not in ('timeline', 'zones')}
                       for r in report['results']]
    with open(out / 'results.json', 'w') as f:
        json.dump(slim, f, indent=2, default=str)
    files.append(out / 'results.json')
    (out / 'summary.txt').write_text(summary_text(report))
    (out / 'report.md').write_text(report_md(report, figures))
    files += [out / 'summary.txt', out / 'report.md']
    return files


def load_folder(folder):
    """Read an earlier run back: (report, power timeline), as write_outputs takes them."""
    report = json.load(open(folder / 'results.json'))
    for r in report['results']:
        safe = r['name'].replace(':', '_')
        r['timeline'] = []
        for row in csv.DictReader(open(folder / f'tracking_{safe}.csv')):
            track = ((row['track_id'], (float(row['track_x']), float(row['track_y'])))
                     if row['track_x'] else None)
            r['timeline'].append((float(row['sim_time_s']),
                                  (float(row['true_x']), float(row['true_y'])),
                                  row['in_camera_view'] == '1',
                                  float(row['error_m']) if row['error_m'] else None, track))
        r['zones'] = [(float(z['sim_time_s']), (z['expected'], z['reported']))
                      for z in csv.DictReader(open(folder / f'zones_{safe}.csv'))]
    timeline = [(float(row['unix_time']),
                 {k[:-2]: float(v) for k, v in row.items() if k.endswith('_w') and v})
                for row in csv.DictReader(open(folder / 'power.csv'))]
    return report, timeline
