"""Power and CPU sampling on a Linux laptop. No ROS imports.

Sources, each optional:
  Intel RAPL  /sys/class/powercap/intel-rapl:*  CPU package, cores, integrated GPU, platform (psys)
  NVIDIA GPU  nvidia-smi                        board power of the discrete GPU
  Battery     /sys/class/power_supply/BAT*      whole-laptop power, only while unplugged
  /proc                                         CPU time per process and for the whole machine
"""
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

RAPL_LABELS = {'package-0': 'cpu_package', 'core': 'cpu_cores', 'uncore': 'integrated_gpu',
               'dram': 'dram', 'psys': 'platform'}

# (component, regex on the process command line); first match wins
COMPONENTS = [
    ('Gazebo server', r'gz sim server|gz sim .*-s\b|ign gazebo-server'),
    ('Gazebo GUI', r'gz sim gui|ign gazebo-gui'),
    ('RViz', r'rviz2'),
    ('Camera node', r'camera_detector'),
    ('Lidar node', r'lidar_detector'),
    ('Fusion node', r'person_fusion'),
    ('ROS-Gazebo bridge', r'parameter_bridge'),
    ('Robot state publisher', r'robot_state_publisher'),
    ('Benchmark recorder', r'nvidia-smi .*--query-gpu'),
    ('ROS launch', r'ros2 launch'),
]


class Rapl:
    def __init__(self, root='/sys/class/powercap'):
        self.zones, self.unreadable = [], []
        root = Path(root)
        if not root.is_dir():
            return
        used = set()
        for zone in sorted(root.iterdir()):
            if not zone.name.startswith('intel-rapl:'):
                continue                         # intel-rapl-mmio duplicates the package
            try:
                name = (zone / 'name').read_text().strip()
                max_range = int((zone / 'max_energy_range_uj').read_text())
            except OSError:
                continue
            energy = zone / 'energy_uj'
            readable = False
            for _ in range(3):
                try:
                    int(energy.read_text())
                    readable = True
                    break
                except PermissionError:
                    break
                except (OSError, ValueError):
                    time.sleep(0.05)
            if not readable:
                if not os.access(energy, os.R_OK):
                    self.unreadable.append(str(energy))
                continue
            label = RAPL_LABELS.get(name, name)
            if label in used:
                label = f'{label}_{zone.name}'
            used.add(label)
            self.zones.append((label, energy, max_range))

    @property
    def labels(self):
        return [z[0] for z in self.zones]

    def read(self):
        out = {}
        for label, path, _ in self.zones:
            try:
                out[label] = int(path.read_text())
            except (OSError, ValueError):
                pass
        return out

    def max_range(self, label):
        return next(z[2] for z in self.zones if z[0] == label)


class Battery:
    def __init__(self, root='/sys/class/power_supply'):
        self.path, self.mains = None, []
        root = Path(root)
        if not root.is_dir():
            return
        for supply in sorted(root.iterdir()):
            kind = _read(supply / 'type')
            if kind == 'Battery' and self.path is None:
                self.path = supply
            elif kind == 'Mains':
                self.mains.append(supply)

    def read(self):
        """(watts, status) or (None, None)."""
        if self.path is None:
            return None, None
        status = _read(self.path / 'status')
        power = _read(self.path / 'power_now')
        if power is not None:
            return int(power) / 1e6, status
        current, voltage = _read(self.path / 'current_now'), _read(self.path / 'voltage_now')
        if current is not None and voltage is not None:
            return int(current) * int(voltage) / 1e12, status
        return None, status

    def on_ac(self):
        states = [_read(m / 'online') for m in self.mains]
        return None if not states else any(s == '1' for s in states)


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None                               # '[N/A]', '[Not Supported]'


def parse_gpu_line(line):
    """'0, 16.32, 3, 194, 65' -> (index, watts, util_pct, mem_mib, temp_c)."""
    parts = [p.strip() for p in line.split(',')]
    if len(parts) != 5 or not parts[0].isdigit():
        return None
    return (int(parts[0]),) + tuple(_number(p) for p in parts[1:])


def parse_gpu_processes(text):
    """Process rows of plain `nvidia-smi` output -> [(type, name, mib, pid)].

    nvidia-smi cuts long names from the left ('...person.sdf -r -s'), so match processes by
    PID, not by name.
    """
    rows = []
    for line in text.splitlines():
        m = re.match(r'\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+([CG+]+)\s+(.+?)\s+(\d+)MiB\s+\|', line)
        if m:
            rows.append((m.group(2), m.group(3), int(m.group(4)), int(m.group(1))))
    return rows


class NvidiaGpu:
    QUERY = 'index,power.draw,utilization.gpu,memory.used,temperature.gpu'

    def __init__(self, interval_ms=500):
        self.interval_ms = interval_ms
        self.samples = []                         # (time, index, watts, util, mem, temp)
        self.name = self.driver = None
        self.proc = None
        self.available = shutil.which('nvidia-smi') is not None
        if self.available:
            try:
                out = subprocess.run(
                    ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                    capture_output=True, text=True, timeout=15)
                self.available = out.returncode == 0
                if self.available:
                    first = out.stdout.strip().splitlines()[0].split(',')
                    self.name, self.driver = first[0].strip(), first[-1].strip()
            except (OSError, subprocess.TimeoutExpired, IndexError):
                self.available = False

    def start(self):
        if not self.available:
            return
        self.proc = subprocess.Popen(
            ['nvidia-smi', f'--query-gpu={self.QUERY}', '--format=csv,noheader,nounits',
             '-lms', str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.proc.stdout:
            parsed = parse_gpu_line(line)
            if parsed:
                self.samples.append((time.time(),) + parsed)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def processes(self):
        if not self.available:
            return []
        try:
            out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
            return parse_gpu_processes(out.stdout)
        except (OSError, subprocess.TimeoutExpired):
            return []


class ProcessCpu:
    """CPU seconds per component (summed over its processes) and for the whole machine."""

    def __init__(self, proc_root='/proc', own_pid=None):
        self.root = Path(proc_root)
        self.own_pid = own_pid
        self.tick = os.sysconf('SC_CLK_TCK')
        self.last = {}                            # pid -> (component, ticks)
        self.total = {}                           # component -> cpu seconds
        self.other = {}                           # program name -> cpu seconds, unclassified

    def classify(self, pid, cmdline):
        if pid == self.own_pid:
            return 'Benchmark recorder'
        for name, pattern in COMPONENTS:
            if re.search(pattern, cmdline):
                return name
        return None

    def classify_pid(self, pid):
        try:
            cmd = (self.root / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ')
        except OSError:
            return None
        return self.classify(pid, cmd.decode(errors='replace'))

    def sample(self):
        for entry in self.root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat = (entry / 'stat').read_text()
                if pid not in self.last:
                    cmd = (entry / 'cmdline').read_bytes().replace(b'\0', b' ')
                    cmd = cmd.decode(errors='replace')
            except OSError:
                continue
            comm = stat[stat.find('(') + 1:stat.rfind(')')]
            fields = stat.rsplit(')', 1)[-1].split()
            ticks = int(fields[11]) + int(fields[12])
            if pid in self.last:
                component, before = self.last[pid]
            else:
                component, before = self.classify(pid, cmd), ticks   # first sight: no delta
            used = (ticks - before) / self.tick
            if component:
                self.total[component] = self.total.get(component, 0.0) + used
            elif used > 0:
                self.other[comm] = self.other.get(comm, 0.0) + used
            self.last[pid] = (component, ticks)
        return dict(self.total), dict(self.other)

    def machine(self):
        """(busy seconds, total seconds) summed over all CPUs since boot."""
        values = [int(v) for v in (self.root / 'stat').read_text().splitlines()[0].split()[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return (sum(values) - idle) / self.tick, sum(values) / self.tick


class PowerSampler:
    """Background sampling. `summary(t0, t1)` averages any wall-clock window."""

    def __init__(self, interval=0.5, powercap='/sys/class/powercap',
                 power_supply='/sys/class/power_supply', proc='/proc', gpu=True):
        self.interval = interval
        self.rapl = Rapl(powercap)
        self.battery = Battery(power_supply)
        self.gpu = NvidiaGpu(int(interval * 1000)) if gpu else None
        self.cpu = ProcessCpu(proc, own_pid=os.getpid())
        self.samples = []         # (time, rapl_uj, battery_w, battery_status, components, machine)
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self.gpu:
            self.gpu.start()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def gpu_processes(self):
        """Processes on the NVIDIA GPU, each with the component it belongs to (by PID)."""
        if not (self.gpu and self.gpu.available):
            return []
        return [{'type': kind, 'name': name, 'mib': mib, 'pid': pid,
                 'component': self.cpu.classify_pid(pid)}
                for kind, name, mib, pid in self.gpu.processes()]

    def _run(self):
        n = 0
        components, other, machine = {}, {}, None
        while not self._stop.is_set():
            t = time.time()
            if n % 2 == 0:                        # /proc scan once a second
                components, other = self.cpu.sample()
                machine = self.cpu.machine()
            watts, status = self.battery.read()
            self.samples.append((t, self.rapl.read(), watts, status, components, machine, other))
            n += 1
            self._stop.wait(max(0.0, self.interval - (time.time() - t)))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(5)
        if self.gpu:
            self.gpu.stop()

    def summary(self, t0, t1):
        rows = [s for s in self.samples if t0 <= s[0] <= t1]
        out = {'seconds': t1 - t0, 'power_w': {}, 'cpu_cores': {}}
        if len(rows) >= 2:
            span = rows[-1][0] - rows[0][0]
            for label in self.rapl.labels:
                joules, seconds, rng = 0.0, 0.0, self.rapl.max_range(label)
                for a, b in zip(rows, rows[1:]):
                    before, after = a[1].get(label), b[1].get(label)
                    if before is None or after is None or b[0] <= a[0]:
                        continue                  # missed reading: leave the interval out
                    diff = after - before
                    joules += (diff + rng if diff < 0 else diff) / 1e6   # counter wrap
                    seconds += b[0] - a[0]
                if seconds > 0.5 * span > 0:
                    out['power_w'][label] = joules / seconds
            first = next((r for r in rows if r[5]), None)
            last = next((r for r in reversed(rows) if r[5]), None)
            if first and last and last[5][1] > first[5][1]:
                out['machine_cpu_pct'] = (100 * (last[5][0] - first[5][0])
                                          / (last[5][1] - first[5][1]))
                cpu_span = last[0] - first[0]
                for name in set(first[4]) | set(last[4]):
                    used = last[4].get(name, 0.0) - first[4].get(name, 0.0)
                    if cpu_span > 0 and used > 0.01:
                        out['cpu_cores'][name] = used / cpu_span
                before = first[6] if len(first) > 6 else {}
                after = last[6] if len(last) > 6 else {}
                other = {name: (after.get(name, 0.0) - before.get(name, 0.0)) / cpu_span
                         for name in set(before) | set(after)} if cpu_span > 0 else {}
                other = {k: v for k, v in other.items() if v > 0}
                out['other_cores_total'] = sum(other.values())
                out['other_cores'] = dict(sorted(other.items(), key=lambda kv: -kv[1])[:5])
        discharging = [r[2] for r in rows if r[2] is not None and r[3] == 'Discharging']
        if discharging and len(discharging) >= 0.8 * len(rows):
            out['power_w']['laptop_battery'] = sum(discharging) / len(discharging)
        if self.gpu and self.gpu.available:
            gpu_rows = [g for g in self.gpu.samples if t0 <= g[0] <= t1 and g[2] is not None]
            for index in sorted({g[1] for g in gpu_rows}):
                watts = [g[2] for g in gpu_rows if g[1] == index]
                util = [g[3] for g in gpu_rows if g[1] == index and g[3] is not None]
                label = 'nvidia_gpu' if index == 0 else f'nvidia_gpu_{index}'
                out['power_w'][label] = sum(watts) / len(watts)
                if util:
                    out[f'{label}_util_pct'] = sum(util) / len(util)
        return out

    def timeline(self):
        """Per-interval watts for plotting: list of (time, {label: watts})."""
        series = []
        for a, b in zip(self.samples, self.samples[1:]):
            dt = b[0] - a[0]
            if dt <= 0:
                continue
            row = {}
            for label in self.rapl.labels:
                if label in a[1] and label in b[1]:
                    diff = b[1][label] - a[1][label]
                    if diff < 0:
                        diff += self.rapl.max_range(label)
                    row[label] = diff / 1e6 / dt
            if b[2] is not None and b[3] == 'Discharging':
                row['laptop_battery'] = b[2]
            series.append((b[0], row))
        if self.gpu and self.gpu.available:
            for t, index, watts, *_ in self.gpu.samples:
                if watts is not None and index == 0:
                    series.append((t, {'nvidia_gpu': watts}))
        return sorted(series, key=lambda r: r[0])
