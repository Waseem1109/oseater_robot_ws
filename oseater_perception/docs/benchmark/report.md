# Person detection benchmark: accuracy and power

Measured on 2026-12-02: Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz, 12 threads, 31.2 GB RAM, Quadro T1000 (driver 580.178.04); plugged in.

A simulated person walks a fixed path in front of the robot (22 s per loop, 2 loops scored per setting). Every output of the perception nodes is compared with the person's exact position, taken from the scripted path in the world file. Power is measured while the laptop runs the simulation alone and then with the perception nodes.

![Accuracy and power summary](figures/summary.png)

## Accuracy

|  | `gpu` | `cpu` |
|---|---|---|
| Person tracked while in camera view | 100.0 % | 100.0 % |
| Tracking accuracy, MOTA | 100.0 % | 100.0 % |
| Position error, median / 95th percentile | 0.11 / 0.18 m | 0.11 / 0.17 m |
| False tracks (samples) | 0 | 0 |
| ID switches | 0 | 0 |
| Warning zone correct | 96.6 % | 98.0 % |
| STOP missed (person in STOP area, not reported) | 0.0 s of 4.8 s | 0.0 s of 4.8 s |
| False STOP | 0.6 s | 0.6 s |
| Camera: person found in view | 99.3 % | 98.6 % |
| Camera: position error, median / 95th | 0.11 / 0.14 m | 0.12 / 0.16 m |
| Camera: false detections | 0 | 0 |
| Lidar: person cluster found in view | 100.0 % | 100.0 % |
| Lidar: position error, median / 95th | 0.10 / 0.14 m | 0.12 / 0.15 m |
| Lidar: other person-sized clusters per scan | 0.98 | 0.98 |

A track or detection counts when it is within 0.5 m of the person's centre. "In view" means inside the camera image (lidar: inside its 164 degree field of view) and within 8 m. MOTA = 1 - (misses + false tracks + ID switches) / visible samples. Errors include the gap between the visible body surface and its centre (about 0.1 m). The warning zone is checked against the zone the true position falls in, also when the person is outside the camera view.

![Tracking against the true path](figures/tracking.png)

## Power

|  | Idle | Sim only | Perception (gpu) | Perception (cpu) | Sim only (end) |
|---|---|---|---|---|---|
| CPU package (RAPL) | 8.3 W | 27.9 W | 30.3 W | 33.2 W | 28.3 W |
| CPU cores (RAPL) | 7.0 W | 26.1 W | 28.0 W | 31.2 W | 26.4 W |
| Memory (RAPL) | 1.3 W | 1.4 W | 1.5 W | 1.8 W | 1.5 W |
| NVIDIA GPU (nvidia-smi) | 3.8 W | 4.8 W | 17.5 W | 5.5 W | 5.6 W |

**Added by perception** (each setting minus the average of the two simulation-only phases):

|  | `gpu` | `cpu` |
|---|---|---|
| CPU package (RAPL) | +2.2 W | +5.1 W |
| NVIDIA GPU (nvidia-smi) | +12.3 W | +0.3 W |
| CPU package + NVIDIA GPU | +14.5 W | +5.3 W |
| Energy per processed camera frame | 2.71 J | 1.05 J |

CPU package power comes from Intel RAPL (cores, integrated GPU and memory controller on the CPU chip). NVIDIA GPU power is the board power reported by nvidia-smi. Battery power, when shown, is the whole laptop and is only available while unplugged. Screen, fans and other parts are not in the RAPL or GPU numbers.
Intel integrated GPU (RAPL) is left out: it stayed below 0.3 W in every phase. Platform power (psys) is left out: it read at most 0.1 W, less than the CPU package alone, so this laptop does not report it.

![Power over time](figures/power.png)

### CPU use by component

Average CPU threads in use (1.00 = one thread fully busy). "Other programs" is everything else running on the laptop at the time.

|  | Idle | Sim only | Perception (gpu) | Perception (cpu) | Sim only (end) |
|---|---|---|---|---|---|
| Benchmark recorder | 0.03 | 0.05 | 0.06 | 0.07 | 0.05 |
| Camera node | – | – | 0.10 | 2.20 | – |
| Fusion node | – | – | 0.56 | 0.53 | – |
| Gazebo server | – | 1.30 | 1.21 | 1.32 | 1.40 |
| Lidar node | – | – | 0.04 | 0.05 | – |
| ROS-Gazebo bridge | – | 0.12 | 0.15 | 0.16 | 0.15 |
| Robot state publisher | – | 0.04 | 0.05 | 0.05 | 0.06 |
| Other programs | 0.17 | 0.12 | 0.11 | 0.12 | 0.29 |
| Whole machine, % of all threads | 3 % | 15 % | 21 % | 39 % | 18 % |

## Setup

- World: `person.sdf`, actor `walking_person`; robot pose [0.0, 0.0, 0.0]
- Lidar node: cpp; Gazebo window and RViz: off
- Simulated lidar: 900 x 128 rays over 180 degrees, 10 Hz
- Simulated RGB-D camera: 640 x 480, 87 degree horizontal view, 10 Hz
- Settings: `gpu` = device cuda:0, image size 480, `cpu` = device cpu, image size 480
- Simulation speed while scoring (real-time factor): `gpu` 0.53, `cpu` 0.51
- Software: ROS humble, Python 3.10.12, PyTorch 2.14.1, Ultralytics 8.3.196

Limits: one simulated person on flat, empty ground; a single run, so differences of a watt or two between settings can be noise; the laptop heats up during the run. These are simulation results, not real-world performance.
