import pytest

from oseater_perception.power import (Battery, PowerSampler, ProcessCpu, Rapl, parse_gpu_line,
                                      parse_gpu_processes)

NVIDIA_SMI = """
|=========================================================================================|
|    0   N/A  N/A            2189      G   /usr/bin/gnome-shell                      1MiB |
|    0   N/A  N/A          776967      G   /opt/ros/humble/lib/rviz2/rviz2         147MiB |
|    0   N/A  N/A          776971      C   /usr/bin/python3                        188MiB |
|    0   N/A  N/A          777054      G   gz sim server                           263MiB |
|    0   N/A  N/A          777062      G   gz sim gui                              487MiB |
+-----------------------------------------------------------------------------------------+
"""


def zone(root, name, label, energy, max_range=262143328850):
    d = root / name
    d.mkdir()
    (d / 'name').write_text(label + '\n')
    (d / 'energy_uj').write_text(f'{energy}\n')
    (d / 'max_energy_range_uj').write_text(f'{max_range}\n')


def test_rapl_labels(tmp_path):
    zone(tmp_path, 'intel-rapl:0', 'package-0', 1000)
    zone(tmp_path, 'intel-rapl:0:0', 'core', 500)
    zone(tmp_path, 'intel-rapl:1', 'psys', 2000)
    zone(tmp_path, 'intel-rapl-mmio:0', 'package-0', 1000)     # duplicate, ignored
    rapl = Rapl(tmp_path)
    assert rapl.labels == ['cpu_package', 'cpu_cores', 'platform']
    assert rapl.read()['platform'] == 2000


def test_power_from_energy_counters_with_wrap(tmp_path):
    zone(tmp_path, 'intel-rapl:0', 'package-0', 0, max_range=100_000_000)   # wraps at 100 J
    s = PowerSampler(powercap=tmp_path, power_supply=tmp_path / 'none', gpu=False)
    energy = 95_000_000
    for i in range(5):                       # 10 W for 4 s, wrapping past 100 J
        s.samples.append((100.0 + i, {'cpu_package': energy % 100_000_000}, None, None, {}, None))
        energy += 10_000_000
    assert s.summary(100, 104)['power_w']['cpu_package'] == pytest.approx(10.0)


def test_battery_only_counts_when_discharging(tmp_path):
    bat = tmp_path / 'BAT0'
    bat.mkdir()
    (bat / 'type').write_text('Battery\n')
    (bat / 'status').write_text('Discharging\n')
    (bat / 'power_now').write_text('23500000\n')
    ac = tmp_path / 'AC'
    ac.mkdir()
    (ac / 'type').write_text('Mains\n')
    (ac / 'online').write_text('0\n')
    b = Battery(tmp_path)
    assert b.read() == (23.5, 'Discharging')
    assert b.on_ac() is False
    s = PowerSampler(powercap=tmp_path / 'none', power_supply=tmp_path, gpu=False)
    for i in range(4):
        s.samples.append((10.0 + i, {}, 20.0 + i, 'Discharging', {}, None))
    assert s.summary(10, 13)['power_w']['laptop_battery'] == pytest.approx(21.5)
    s.samples = [(10.0 + i, {}, 20.0, 'Charging', {}, None) for i in range(4)]
    assert 'laptop_battery' not in s.summary(10, 13)['power_w']


def test_nvidia_smi_parsing():
    assert parse_gpu_line('0, 16.32, 3, 194, 65') == (0, 16.32, 3.0, 194.0, 65.0)
    assert parse_gpu_line('0, [N/A], 3, 194, 65')[1] is None
    assert parse_gpu_line('garbage') is None
    rows = parse_gpu_processes(NVIDIA_SMI)
    assert ('G', 'gz sim server', 263, 777054) in rows
    assert ('C', '/usr/bin/python3', 188, 776971) in rows
    # server-only Gazebo, as nvidia-smi shows it after cutting the name from the left
    line = '|    0   N/A  N/A          817002      G   ...t_des/worlds/person.sdf -r -s        263MiB |'
    assert parse_gpu_processes(line) == [('G', '...t_des/worlds/person.sdf -r -s', 263, 817002)]


def test_process_classification():
    cpu = ProcessCpu(own_pid=42)
    assert cpu.classify(1, 'gz sim server') == 'Gazebo server'
    assert cpu.classify(1, 'ruby /usr/bin/gz sim /w/person.sdf -r -s') == 'Gazebo server'
    assert cpu.classify(1, 'gz sim gui') == 'Gazebo GUI'
    assert cpu.classify(1, '/usr/bin/python3 /ws/lib/oseater_perception/camera_detector --ros-args') \
        == 'Camera node'
    assert cpu.classify(1, '/ws/lib/oseater_perception_cpp/lidar_detector --ros-args') == 'Lidar node'
    assert cpu.classify(42, 'anything') == 'Benchmark recorder'
    assert cpu.classify(1, 'firefox') is None


def test_other_programs_cpu(tmp_path):
    s = PowerSampler(powercap=tmp_path / 'none', power_supply=tmp_path / 'none', gpu=False)
    machine = [(100.0, 1000.0), (101.0, 1012.0), (102.5, 1024.0)]
    for i, (busy, total) in enumerate(machine):
        s.samples.append((10.0 + i * 2, {}, None, None, {'Gazebo server': 1.2 * i * 2},
                          (busy, total), {'code': 0.8 * i * 2, 'chrome': 0.1 * i * 2}))
    out = s.summary(10, 14)
    assert out['cpu_cores']['Gazebo server'] == pytest.approx(1.2)
    assert out['other_cores_total'] == pytest.approx(0.9)
    assert list(out['other_cores']) == ['code', 'chrome']


def test_process_cpu_counts_other_programs(tmp_path):
    proc = tmp_path / 'proc'
    proc.mkdir()
    (proc / 'stat').write_text('cpu  100 0 50 1000 0 0 0 0 0 0\n')

    def add(pid, comm, cmd, ticks):
        d = proc / str(pid)
        d.mkdir(exist_ok=True)
        (d / 'cmdline').write_bytes(cmd.replace(' ', '\0').encode())
        (d / 'stat').write_text(f'{pid} ({comm}) S ' + ' '.join(['0'] * 10) + f' {ticks} 0 0 0\n')
    add(10, 'ruby', 'gz sim /w/person.sdf -r -s', 100)
    add(11, 'code', '/usr/share/code/code --type=renderer', 100)
    cpu = ProcessCpu(proc_root=proc)
    cpu.sample()
    add(10, 'ruby', 'gz sim /w/person.sdf -r -s', 100 + cpu.tick)      # one CPU second each
    add(11, 'code', '/usr/share/code/code --type=renderer', 100 + cpu.tick)
    total, other = cpu.sample()
    assert total == {'Gazebo server': pytest.approx(1.0)}
    assert other == {'code': pytest.approx(1.0)}
    assert cpu.classify_pid(10) == 'Gazebo server'
