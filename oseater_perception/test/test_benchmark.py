import pytest

from oseater_perception.benchmark import (gazebo_on_gpu, pair_zones, phase_warnings,
                                          sensor_settings)
from oseater_perception.benchmark_report import other_programs, power_labels

URDF = """<robot name="r"><link name="base_link"/>
<gazebo reference="base_link">
  <sensor name="hesai_ot128" type="gpu_lidar"><update_rate>10</update_rate>
    <lidar><scan>
      <horizontal><samples>900</samples><min_angle>-1.57</min_angle><max_angle>1.57</max_angle></horizontal>
      <vertical><samples>128</samples><min_angle>-0.436</min_angle><max_angle>0.262</max_angle></vertical>
    </scan></lidar></sensor>
  <sensor name="front_rgbd" type="rgbd_camera"><update_rate>10</update_rate>
    <camera><horizontal_fov>1.5184</horizontal_fov><image><width>640</width><height>480</height></image></camera>
  </sensor>
</gazebo></robot>"""


def test_sensor_settings_from_robot_description():
    s = sensor_settings(URDF)
    assert s['lidar']['horizontal_samples'] == 900 and s['lidar']['vertical_samples'] == 128
    assert s['lidar']['horizontal_fov_deg'] == pytest.approx(179.9, abs=0.1)
    assert (s['camera']['width'], s['camera']['height'], s['camera']['rate_hz']) == (640, 480, 10)
    assert s['camera']['horizontal_fov_deg'] == pytest.approx(87.0, abs=0.1)


def test_zones_take_the_stamp_of_the_tracking_output_sent_with_them():
    people = [(50.0, [], 1000.000), (50.1, [], 1000.210), (50.2, [], 1000.420)]
    zones = [(1000.001, 'CLEAR'), (1000.209, 'SLOW'), (1000.900, 'STOP')]   # last one unpaired
    assert pair_zones(zones, people) == [(50.0, 'CLEAR'), (50.1, 'SLOW')]


def test_gazebo_found_on_gpu_by_component_or_cut_name():
    assert gazebo_on_gpu({'name': 'ruby', 'component': 'Gazebo server'})
    assert gazebo_on_gpu(['G', '...t_des/worlds/person.sdf -r -s', 263])   # older results
    assert not gazebo_on_gpu(['G', '/usr/bin/gnome-shell', 1])


def phase(name, kind, power, gpu):
    return {'name': name, 'kind': kind, 'power': power, 'gpu_processes': gpu}


def test_phase_warnings():
    gz = ['G', '...worlds/person.sdf -r -s', 263]
    phases = [phase('Idle', 'idle', {'machine_cpu_pct': 14, 'cpu_cores': {'Benchmark recorder': 0.02}}, []),
              phase('Simulation only', 'sim', {'machine_cpu_pct': 17, 'cpu_cores': {'Gazebo server': 1.7}}, [gz])]
    w = phase_warnings(phases, True, 12)
    assert len(w) == 1 and w[0].startswith('Idle: other programs used 1.7 CPU threads')
    phases[1]['gpu_processes'] = [['G', '/usr/bin/gnome-shell', 1]]
    assert any('Gazebo was not found' in x for x in phase_warnings(phases, True, 12))


def test_other_programs_from_older_results():
    cores, top = other_programs({'machine_cpu_pct': 17, 'cpu_cores': {'a': 1.29, 'b': 0.44}}, 12)
    assert cores == pytest.approx(0.31) and top == {}


def test_power_rows_this_laptop_does_not_measure_are_left_out():
    def p(pkg, psys, igpu):
        return {'power': {'power_w': {'cpu_package': pkg, 'platform': psys, 'integrated_gpu': igpu,
                                      'nvidia_gpu': 5.0}}}
    report = {'phases': [p(23.2, 0.1, 0.1), p(30.0, 0.1, 0.0)]}
    shown, notes = power_labels(report)
    assert shown == ['cpu_package', 'nvidia_gpu']
    assert len(notes) == 2 and any('psys' in n for n in notes)
    report = {'phases': [p(23.2, 31.0, 1.2)]}            # a laptop that does report psys
    assert power_labels(report)[0] == ['cpu_package', 'integrated_gpu', 'platform', 'nvidia_gpu']
