"""Accuracy and power benchmark for the person detection pipeline.

    ros2 run oseater_perception benchmark                  # GPU and CPU settings if CUDA works
    ros2 run oseater_perception benchmark --configs cpu --loops 3

Phases: idle, simulation only, simulation + perception (one phase per setting), simulation only
again. Accuracy is scored against the walking person's exact scripted path. Power comes from
Intel RAPL, nvidia-smi and the battery (see power.py). Results go to ~/oseater_benchmark/<time>/.
"""
import argparse
import datetime
import importlib.metadata
import math
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException
from vision_msgs.msg import Detection3DArray

from .core import quat_to_matrix, safety_zone
from .evaluation import (CameraModel, in_lidar_view, load_actor_trajectory, score_detections,
                         score_tracks, score_zones)
from .benchmark_report import other_programs
from .power import PowerSampler
from .ros_utils import detection_position, stamp_to_sec, transform_points


class Recorder(Node):
    """Collects perception outputs in the base frame, with simulation stamps.

    Uses no clock: simulation time comes from camera_info stamps. Gazebo publishes /clock
    about 1000 times per simulated second, and following it would cost this recorder
    CPU in every phase. Transforms come from /tf_static only; the sensor mounts are fixed.
    """

    def __init__(self, base_frame='base_link'):
        super().__init__('perception_benchmark')
        self.base = base_frame
        self.lock = threading.Lock()
        self.sim_time = None
        self.clock_wall = 0.0
        self.camera_info = None
        self.sensors = None
        self.data = {'people': [], 'camera': [], 'lidar': [], 'zone': [], 'odom': []}
        self.static = {}
        self.tf_buffer = Buffer()
        latched = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        best = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(TFMessage, '/tf_static', self.on_tf_static, latched)
        self.create_subscription(String, '/robot_description', self.on_description,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                            reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(Detection3DArray, '/perception/people', self.on_people, 50)
        self.create_subscription(Detection3DArray, '/perception/camera/detections',
                                 lambda m: self.on_detections('camera', m), 50)
        self.create_subscription(Detection3DArray, '/perception/lidar/candidates',
                                 lambda m: self.on_detections('lidar', m), 50)
        self.create_subscription(String, '/perception/zone', self.on_zone, 50)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, best)

    # ---- callbacks
    def on_tf_static(self, msg):
        for transform in msg.transforms:
            self.tf_buffer.set_transform_static(transform, 'tf_static')

    def on_description(self, msg):
        try:
            self.sensors = sensor_settings(msg.data)
        except ET.ParseError:
            pass

    def on_info(self, msg):
        if self.camera_info is None:
            self.camera_info = msg
        self.sim_time = stamp_to_sec(msg.header.stamp)
        self.clock_wall = time.time()

    def on_people(self, msg):
        tracks = [(getattr(d, 'id', ''), (d.bbox.center.position.x, d.bbox.center.position.y))
                  for d in msg.detections]
        with self.lock:
            self.data['people'].append((stamp_to_sec(msg.header.stamp), tracks, time.time()))

    def on_detections(self, kind, msg):
        points = self.to_base(msg.header.frame_id, [detection_position(d) for d in msg.detections])
        if points is not None:
            with self.lock:
                self.data[kind].append((stamp_to_sec(msg.header.stamp), points))

    def on_zone(self, msg):
        # a String has no stamp: paired later with the tracking output published with it
        with self.lock:
            self.data['zone'].append((time.time(), msg.data))

    def on_odom(self, msg):
        p = msg.pose.pose.position
        with self.lock:
            self.data['odom'].append((stamp_to_sec(msg.header.stamp), p.x, p.y))

    # ---- helpers
    def transform(self, target, source):
        key = (target, source)
        if key not in self.static:
            try:
                self.static[key] = self.tf_buffer.lookup_transform(target, source, Time())
            except TransformException:
                return None
        return self.static[key]

    def to_base(self, frame, points):
        if not points:
            return []
        if frame == self.base:
            return [tuple(p[:2]) for p in points]
        tf = self.transform(self.base, frame)
        return None if tf is None else [tuple(p[:2]) for p in transform_points(tf, points)]

    def clock_alive(self, seconds=3.0):
        return self.sim_time is not None and time.time() - self.clock_wall < seconds

    def count(self, kind):
        with self.lock:
            return len(self.data[kind])

    def camera_model(self):
        info = self.camera_info
        if info is None:
            return None
        tf = self.transform(info.header.frame_id, self.base)
        if tf is None:
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        return CameraModel(quat_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z], list(info.k),
                           info.width, info.height)

    def snapshot(self):
        with self.lock:
            data = {k: list(v) for k, v in self.data.items()}
        data['zone'] = pair_zones(data['zone'], data['people'])
        data['people'] = [(t, tracks) for t, tracks, _ in data['people']]
        return data


def pair_zones(zones, people, max_gap=0.05):
    """Give each zone message the stamp of the tracking output published just before it."""
    arrivals = np.array([p[2] for p in people])
    out = []
    for wall, zone in zones:
        if not len(arrivals):
            break
        i = int(np.argmin(np.abs(arrivals - wall)))
        if abs(arrivals[i] - wall) <= max_gap:
            out.append((people[i][0], zone))
    return out


def sensor_settings(urdf):
    """Lidar and camera settings from the robot description (Gazebo sensor tags)."""
    root = ET.fromstring(urdf)
    out = {}

    def num(node, path):
        text = node.findtext(path)
        try:
            return float(text)
        except (TypeError, ValueError):
            return None

    for sensor in root.iter('sensor'):
        kind = sensor.get('type')
        rate = num(sensor, 'update_rate')
        if kind in ('gpu_lidar', 'lidar', 'gpu_ray', 'ray'):
            scan = sensor.find('.//scan')
            if scan is None:
                continue
            h, v = scan.find('horizontal'), scan.find('vertical')
            lo, hi = num(h, 'min_angle'), num(h, 'max_angle')
            out['lidar'] = {'name': sensor.get('name'), 'rate_hz': rate,
                            'horizontal_samples': num(h, 'samples'),
                            'vertical_samples': num(v, 'samples') if v is not None else 1,
                            'horizontal_fov_deg': (math.degrees(hi - lo)
                                                   if lo is not None and hi is not None else None)}
        elif kind in ('camera', 'rgbd_camera', 'depth_camera'):
            out['camera'] = {'name': sensor.get('name'), 'type': kind, 'rate_hz': rate,
                             'width': num(sensor, './/image/width'),
                             'height': num(sensor, './/image/height'),
                             'horizontal_fov_deg': (math.degrees(num(sensor, './/horizontal_fov'))
                                                    if num(sensor, './/horizontal_fov') else None)}
    return out


# ------------------------------------------------------------------------------- processes
def start_process(cmd, log_path, env=None):
    log = open(log_path, 'w')
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)


def stop_process(proc, timeout=25):
    if proc is None or proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 8), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


def wait_until(condition, timeout, what, poll=0.25, alive=None):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return
        if alive is not None and alive.poll() is not None:
            raise RuntimeError(f'process exited while waiting for {what}; see the log')
        time.sleep(poll)
    raise RuntimeError(f'timed out after {timeout:.0f} s waiting for {what}')


def cuda_available():
    try:
        out = subprocess.run([sys.executable, '-c', 'import torch; print(torch.cuda.is_available())'],
                             capture_output=True, text=True, timeout=180)
        return out.stdout.strip().endswith('True')
    except (OSError, subprocess.TimeoutExpired):
        return False


def parse_configs(text):
    configs = []
    for item in [i.strip() for i in text.split(',') if i.strip()]:
        name, _, size = item.partition(':')
        if name not in ('gpu', 'cpu') or (size and not size.isdigit()):
            raise SystemExit(f'unknown setting {item!r}: use gpu or cpu, optionally with an '
                             'image size, for example gpu,cpu,gpu:640')
        configs.append({'name': item, 'device': 'cuda:0' if name == 'gpu' else 'cpu',
                        'image_size': int(size) if size else None})
    return configs


def machine_info(sampler):
    def first(path, key):
        try:
            for line in open(path):
                if line.startswith(key):
                    return line.split(':', 1)[1].strip()
        except OSError:
            pass
        return None

    mem = first('/proc/meminfo', 'MemTotal')
    info = {'cpu': first('/proc/cpuinfo', 'model name'), 'cpu_threads': os.cpu_count(),
            'ram_gb': round(int(mem.split()[0]) / 1024 ** 2, 1) if mem else None,
            'kernel': platform.release(), 'ros_distro': os.environ.get('ROS_DISTRO'),
            'python': platform.python_version(),
            'gpu': sampler.gpu.name if sampler.gpu and sampler.gpu.available else None,
            'gpu_driver': sampler.gpu.driver if sampler.gpu and sampler.gpu.available else None,
            'on_ac_power': sampler.battery.on_ac(), 'rapl_domains': sampler.rapl.labels}
    for package in ('torch', 'ultralytics', 'numpy'):
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = None
    return info


# ------------------------------------------------------------------------------- scoring
def evaluate(data, window, trajectory, camera, lidar_xy, params, robot_pose, gate):
    s0, s1 = window
    rx, ry, ryaw = robot_pose
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    ground_z = params['ground_z']

    def truth(t):
        x, y, z = trajectory.position(t)
        dx, dy = x - rx, y - ry
        bx, by = c * dx - s * dy, s * dx + c * dy
        return (bx, by), (bx, by, z + ground_z)

    def visible(point3):
        if camera is None:
            return in_lidar_view(point3[:2], lidar_xy, params['half_fov_deg'], params['max_range'])
        return camera.sees(point3, max_range=params['max_range'])

    def inside(rows):
        return [r for r in rows if s0 <= r[0] <= s1]

    fused, timeline = [], []
    for t, tracks in inside(data['people']):
        xy, p3 = truth(t)
        expected = visible(p3)
        fused.append((expected, xy, tracks))
        d = [math.dist(xy, p) for _, p in tracks]
        timeline.append((t - s0, xy, expected, min(d) if d else None,
                         tracks[int(np.argmin(d))] if d else None))
    camera_frames = [(visible(truth(t)[1]), truth(t)[0], pts) for t, pts in inside(data['camera'])]
    lidar_frames = []
    for t, pts in inside(data['lidar']):
        xy = truth(t)[0]
        lidar_frames.append((in_lidar_view(xy, lidar_xy, params['half_fov_deg'],
                                           params['max_range']), xy, pts))
    zones = inside(data['zone'])
    pairs = [(safety_zone([truth(t)[0]], params['robot_front_x'], params['corridor_half_width'],
                          params['stop_distance'], params['slow_distance'])[0], z) for t, z in zones]
    period = float(np.median(np.diff([t for t, _ in zones]))) if len(zones) > 2 else 0.1
    odom = inside(data['odom'])
    drift = math.dist(odom[0][1:], odom[-1][1:]) if len(odom) > 1 else None
    return {'sim_seconds': s1 - s0,
            'tracking': score_tracks(fused, gate),
            'camera': score_detections(camera_frames, gate),
            'lidar': score_detections(lidar_frames, gate),
            'zone': score_zones(pairs, period),
            'robot_odom_drift_m': drift,
            'camera_frames': len(camera_frames)}, timeline, list(zip([t - s0 for t, _ in zones], pairs))


def perception_params(path):
    p = yaml.safe_load(open(path))
    fusion = p.get('person_fusion', {}).get('ros__parameters', {})
    lidar = p.get('lidar_detector', {}).get('ros__parameters', {})
    return {'robot_front_x': fusion.get('robot_front_x', 0.67),
            'corridor_half_width': fusion.get('corridor_half_width', 1.0),
            'stop_distance': fusion.get('stop_distance', 1.5),
            'slow_distance': fusion.get('slow_distance', 3.0),
            'ground_z': fusion.get('ground_z', -0.213),
            'half_fov_deg': lidar.get('half_fov_deg', 82.0),
            'max_range': lidar.get('max_range', 8.0)}


def summarize_power(phases, sampler, warnings):
    """Average power per phase; returns the simulation-only baseline."""
    for ph in phases:
        ph['power'] = sampler.summary(*ph['wall'])
    sim_phases = [ph['power'] for ph in phases if ph['kind'] == 'sim']
    baseline = average_power(sim_phases)
    if len(sim_phases) == 2:
        for label in ('cpu_package', 'nvidia_gpu'):
            a, b = (s['power_w'].get(label) for s in sim_phases)
            if a is not None and b is not None and abs(a - b) > 2.0:
                warnings.append(f'Simulation-only {label} power changed by {abs(a - b):.1f} W between '
                                'the start and the end (heat, fans or background work). Treat '
                                'small differences between settings with care.')
    return baseline


def gazebo_on_gpu(process):
    if isinstance(process, dict):
        if process.get('component') == 'Gazebo server':
            return True
        name = process.get('name', '')
    else:                                    # results from older versions: [type, name, MiB]
        name = process[1]
    # nvidia-smi cuts long names from the left, so the server-only command line can show as
    # '...worlds/person.sdf -r -s'
    return 'gz sim' in name or '.sdf' in name


PHASE_WARNING_MARKERS = ('Gazebo was not', 'other programs used')


def phase_warnings(phases, gpu_available, threads):
    warnings = []
    if gpu_available:
        for ph in phases:
            if ph['kind'] != 'idle' and not any(gazebo_on_gpu(p) for p in ph['gpu_processes']):
                warnings.append(f"{ph['name']}: Gazebo was not found on the NVIDIA GPU, so it "
                                'probably rendered its sensors on the CPU.')
                break
    for ph in phases:
        cores, top = other_programs(ph['power'], threads)
        if cores is not None and cores > (0.25 if ph['kind'] == 'idle' else 0.5):
            names = ', '.join(f'{n} {c:.1f}' for n, c in top.items() if c >= 0.05)
            warnings.append(f"{ph['name']}: other programs used {cores:.1f} CPU threads"
                            + (f' ({names})' if names else '')
                            + '. Close them before the next run for cleaner power numbers.')
    return warnings


def phase_power(phase, baseline, camera_frames):
    power = phase['power']['power_w']
    added = {k: power[k] - baseline[k] for k in power if k in baseline}
    total = [added[k] for k in ('cpu_package', 'nvidia_gpu') if k in added]
    wall = phase['wall'][1] - phase['wall'][0]
    return {'power_w': power, 'added_power_w': added,
            'added_total_w': sum(total) if total else None,
            'energy_per_camera_frame_j': (sum(total) * wall / camera_frames
                                          if total and camera_frames else None),
            'real_time_factor': ((phase['sim'][1] - phase['sim'][0]) / wall
                                 if wall > 0 and phase.get('sim') else None),
            'cpu_cores': phase['power']['cpu_cores']}


def average_power(summaries):
    labels = {k for s in summaries for k in s['power_w']}
    out = {}
    for label in labels:
        values = [s['power_w'][label] for s in summaries if s['power_w'].get(label) is not None]
        if values:
            out[label] = sum(values) / len(values)
    return out


def rebuild(folder):
    from .benchmark_report import load_folder, write_outputs
    report, timeline = load_folder(folder)
    world = report['settings']['world']
    if not os.path.exists(world):
        world = os.path.join(get_package_share_directory('oseater_robot_des'), 'worlds',
                             'person.sdf')
    _, trajectory = load_actor_trajectory(world)
    report['warnings'] = (
        [w for w in report['warnings'] if not any(m in w for m in PHASE_WARNING_MARKERS)]
        + phase_warnings(report['phases'], bool(report['machine'].get('gpu')),
                         report['machine'].get('cpu_threads')))
    files = write_outputs(folder, report, timeline, trajectory, report['settings']['robot_pose'])
    print(open(folder / 'summary.txt').read())
    print('Rebuilt:', ', '.join(str(f.relative_to(folder)) for f in files))
    return 0


# ------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Measure accuracy and power of the person detection pipeline.')
    ap.add_argument('--configs', help='settings to compare: gpu, cpu, optionally with an image '
                    'size (gpu:640). Default: gpu,cpu when CUDA works, else cpu')
    ap.add_argument('--loops', type=int, default=2,
                    help='walking loops to score per setting (22 s of simulation each)')
    ap.add_argument('--idle', type=float, default=20, help='idle measurement, s')
    ap.add_argument('--sim-only', type=float, default=40, help='simulation-only measurement, s')
    ap.add_argument('--warmup', type=float, default=15, help='wait after the simulation starts, s')
    ap.add_argument('--gui', action='store_true', help='also run the Gazebo window and RViz')
    ap.add_argument('--attach', action='store_true',
                    help='use a simulation that is already running (no idle phase)')
    ap.add_argument('--no-offload', action='store_true',
                    help='do not ask for the NVIDIA GPU when starting the simulation')
    ap.add_argument('--lidar-impl', default='cpp', choices=['cpp', 'python'])
    ap.add_argument('--world', help='world file (default: worlds/person.sdf)')
    ap.add_argument('--robot-pose', type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    metavar=('X', 'Y', 'YAW'), help='robot spawn pose in the world')
    ap.add_argument('--gate', type=float, default=0.5,
                    help='a detection within this distance of the person counts, m')
    ap.add_argument('--max-wall', type=float, default=900,
                    help='longest wall time per setting before scoring a shorter window, s')
    ap.add_argument('--out', help='output folder (default: ~/oseater_benchmark/<date-time>)')
    ap.add_argument('--from', dest='from_dir', metavar='DIR',
                    help='rebuild the report, summary and figures of an earlier run from its '
                         'saved data, without running anything')
    args = ap.parse_args(argv)
    if args.from_dir:
        return rebuild(Path(args.from_dir).expanduser())

    robot_share = get_package_share_directory('oseater_robot_des')
    here = get_package_share_directory('oseater_perception')
    world = args.world or os.path.join(robot_share, 'worlds', 'person.sdf')
    actor, trajectory = load_actor_trajectory(world)
    out = Path(args.out or Path.home() / 'oseater_benchmark' /
               datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')).expanduser()
    (out / 'logs').mkdir(parents=True, exist_ok=True)

    sampler = PowerSampler()
    warnings = []
    if sampler.rapl.unreadable:
        warnings.append('CPU power not measured: RAPL needs read access. Run '
                        '`sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj` '
                        '(resets at reboot) and start again.')
    if not sampler.rapl.labels and not sampler.rapl.unreadable:
        warnings.append('No Intel RAPL power counters on this machine: CPU power not measured.')
    if not (sampler.gpu and sampler.gpu.available):
        warnings.append('nvidia-smi not available: GPU power not measured.')
    for w in warnings:
        print('WARNING:', w)

    cuda = cuda_available()
    configs = parse_configs(args.configs or ('gpu,cpu' if cuda else 'cpu'))
    if any(c['device'] != 'cpu' for c in configs) and not cuda:
        raise SystemExit('a gpu setting was requested but PyTorch cannot use CUDA here')
    params_file = os.path.join(here, 'config', 'perception.yaml')
    params = perception_params(params_file)

    env = dict(os.environ)
    if sampler.gpu and sampler.gpu.available and not args.no_offload:
        env.setdefault('__NV_PRIME_RENDER_OFFLOAD', '1')
        env.setdefault('__GLX_VENDOR_LIBRARY_NAME', 'nvidia')

    rclpy.init()
    rec = Recorder()
    executor = SingleThreadedExecutor()
    executor.add_node(rec)
    threading.Thread(target=executor.spin, daemon=True).start()

    sim = perception = None
    phases, results = [], []

    def phase(name, seconds, kind, config=None):
        t0 = time.time()
        if seconds > 2:
            time.sleep(seconds / 2)
            gpu_procs = sampler.gpu_processes()
            time.sleep(seconds / 2)
        else:
            gpu_procs = []
        t1 = time.time()
        phases.append({'name': name, 'kind': kind, 'config': config, 'wall': [t0, t1],
                       'gpu_processes': gpu_procs})
        print(f'  {name}: {t1 - t0:.0f} s')

    sampler.start()
    started = time.time()
    try:
        time.sleep(2.5)
        if rec.clock_alive() and not args.attach:
            raise SystemExit('a simulation is already running: close it, or use --attach')
        if args.attach and rec.count_publishers('/perception/people') > 0:
            raise SystemExit('perception nodes are already running: stop them first')

        print(f'Results will be written to {out}')
        if not args.attach:
            print('Phase 1: idle (keep the laptop untouched)')
            phase('Idle', args.idle, 'idle')
            print('Starting the simulation')
            sim = start_process(['ros2', 'launch', 'oseater_robot_des', 'ign.launch.py',
                                 f'world_file:={world}', f'gui:={str(args.gui).lower()}',
                                 f'rviz:={str(args.gui).lower()}'], out / 'logs' / 'sim.log', env)

        def sim_ready():
            return (rec.clock_alive() and rec.count_publishers('/lidar_points') > 0
                    and rec.camera_info is not None and rec.camera_model() is not None
                    and rec.transform(rec.base, 'lidar_link') is not None)
        wait_until(sim_ready, 240, 'the simulation, lidar, camera and TF', alive=sim)
        time.sleep(args.warmup if not args.attach else 2)
        camera = rec.camera_model()
        lt = rec.transform(rec.base, 'lidar_link').transform.translation
        lidar_xy = (lt.x, lt.y)
        print('Phase 2: simulation only')
        phase('Simulation only', args.sim_only, 'sim')

        for i, cfg in enumerate(configs):
            p = yaml.safe_load(open(params_file))
            cam = p.setdefault('camera_detector', {}).setdefault('ros__parameters', {})
            cam['device'] = cfg['device']
            if cfg['image_size']:
                cam['image_size'] = cfg['image_size']
            cfg_file = out / f"params_{cfg['name'].replace(':', '_')}.yaml"
            yaml.safe_dump(p, open(cfg_file, 'w'))
            print(f"Phase {3 + i}: simulation + perception, setting '{cfg['name']}'")
            before = rec.count('camera'), rec.count('people')
            perception = start_process(
                ['ros2', 'launch', 'oseater_perception', 'perception.launch.py',
                 f'params_file:={cfg_file}', f'lidar_impl:={args.lidar_impl}',
                 'use_sim_time:=true'],
                out / 'logs' / f"perception_{cfg['name'].replace(':', '_')}.log", env)
            wait_until(lambda: rec.count('camera') > before[0] + 3
                       and rec.count('people') > before[1] + 3,
                       300, 'the perception nodes (the first run downloads the model)',
                       alive=perception)
            time.sleep(5)
            s0, w0 = rec.sim_time, time.time()
            target = s0 + args.loops * trajectory.period
            short = False
            while rec.sim_time < target:
                if time.time() - w0 > args.max_wall:
                    short = True
                    break
                if not rec.clock_alive(30):
                    raise RuntimeError('the simulation stopped (no camera_info for 30 s)')
                time.sleep(0.5)
            s1, w1 = rec.sim_time, time.time()
            gpu_procs = sampler.gpu_processes()
            phases.append({'name': f"Simulation + perception ({cfg['name']})", 'kind': 'perception',
                           'config': cfg['name'], 'wall': [w0, w1], 'sim': [s0, s1],
                           'gpu_processes': gpu_procs})
            if short:
                warnings.append(f"Setting {cfg['name']}: stopped after {args.max_wall:.0f} s of wall "
                                f"time; scored {s1 - s0:.0f} s of simulation instead of "
                                f"{target - s0:.0f} s.")
            print(f'  scored {s1 - s0:.0f} s of simulation in {w1 - w0:.0f} s')
            stop_process(perception)
            perception = None
            time.sleep(8)

        print('Last phase: simulation only again (checks for drift)')
        phase('Simulation only (end)', max(20.0, args.sim_only / 2), 'sim')
    except KeyboardInterrupt:
        print('Stopped by user; no report written.')
        return 1
    except RuntimeError as exc:
        print(f'ERROR: {exc}. Logs are in {out / "logs"}')
        return 1
    finally:
        stop_process(perception)
        if not args.attach:
            stop_process(sim)
        sampler.stop()
        executor.shutdown()
        rec.destroy_node()
        rclpy.try_shutdown()

    data = rec.snapshot()
    baseline = summarize_power(phases, sampler, warnings)
    warnings += phase_warnings(phases, sampler.gpu is not None and sampler.gpu.available,
                               os.cpu_count())

    for cfg in configs:
        ph = next(p for p in phases if p.get('config') == cfg['name'] and p['kind'] == 'perception')
        accuracy, timeline, zones = evaluate(data, ph['sim'], trajectory, camera, lidar_xy, params,
                                             args.robot_pose, args.gate)
        result = {'name': cfg['name'], 'device': cfg['device'],
                  'image_size': cfg['image_size'] or yaml.safe_load(open(params_file))
                  .get('camera_detector', {}).get('ros__parameters', {}).get('image_size'),
                  'accuracy': accuracy, 'timeline': timeline, 'zones': zones}
        result.update(phase_power(ph, baseline, accuracy['camera_frames']))
        drift = accuracy['robot_odom_drift_m']
        if drift is not None and drift > 0.05:
            warnings.append(f"Setting {cfg['name']}: odometry moved {drift:.2f} m. Ground truth "
                            'assumes the robot stands still; check --robot-pose.')
        results.append(result)

    report = {'created': datetime.datetime.now().isoformat(timespec='seconds'),
              'duration_s': time.time() - started, 'machine': machine_info(sampler),
              'settings': {'world': world, 'actor': actor, 'loops': args.loops,
                           'loop_seconds': trajectory.period, 'gate_m': args.gate,
                           'gui': args.gui, 'attach': args.attach, 'lidar_impl': args.lidar_impl,
                           'robot_pose': args.robot_pose, 'perception_params': params,
                           'nvidia_offload_requested': '__NV_PRIME_RENDER_OFFLOAD' in env,
                           'sensors': rec.sensors},
              'phases': phases, 'baseline_power_w': baseline, 'results': results,
              'warnings': warnings}
    from .benchmark_report import write_outputs
    files = write_outputs(out, report, sampler.timeline(), trajectory, args.robot_pose)
    print()
    print(open(out / 'summary.txt').read())
    print('Files:', ', '.join(str(f.relative_to(out)) for f in files))
    return 0


if __name__ == '__main__':
    sys.exit(main())
