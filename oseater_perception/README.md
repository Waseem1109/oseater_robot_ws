# oseater_perception

Person detection and tracking for a mobile robot in Gazebo Sim, using an RGB-D camera and a front
3D lidar (ROS 2 Humble). A walking person is detected by both sensors, tracked, and turned into a
CLEAR / SLOW / STOP zone in front of the robot. A benchmark measures how accurate this is and how
much power it costs on the machine it runs on.

![Demo: Gazebo Sim and RViz with the person tracked](../docs/demo.gif)

*Gazebo Sim (left) and RViz (right), played at 5x speed: the camera and lidar track the
walking person, and the label above the robot shows the CLEAR / SLOW / STOP zone.*

## Pipeline

```mermaid
flowchart LR
  RGB[Colour image] --> Y[YOLOv8n segmentation]
  D[Depth image] --> P[3D position from mask depth]
  Y --> P
  L[3D lidar cloud] --> G[Ground removal and clustering] --> S[Person-sized candidates]
  P --> F[Association and Kalman tracker]
  S --> F
  F --> O[Tracked people, distance, speed]
  F --> Z[CLEAR / SLOW / STOP / UNKNOWN]
```

| Node | Language | Method |
|---|---|---|
| `camera_detector` | Python | YOLOv8n-seg (pretrained on COCO, no extra training); median depth under the mask, back-projected with the camera intrinsics |
| `lidar_detector` | C++ (`oseater_perception_cpp`), Python fallback | flat-ground removal, 5 cm voxels, Euclidean clustering, size gate. Geometry only, so boxes of a similar size also become candidates |
| `person_fusion` | Python | nearest-neighbour camera/lidar matching, constant-velocity Kalman filter. The camera creates and confirms people; the lidar can only keep a confirmed person alive for up to about 2 s |

The camera and fusion nodes work on message timestamps and start without sim time. Gazebo
publishes `/clock` about 1000 times per simulated second; a Python node that follows it spends a
noticeable share of a CPU thread on that alone. Fusion reads the fixed sensor mounts from
`/tf_static` only.

## Results

Measured on an HP ZBook 15 G6 (Core i7-9850H, Quadro T1000) with Gazebo Sim 8 and ROS 2 Humble,
using the benchmark described below: a simulated person walks a fixed 22 s path in front of the
robot, and every output is compared with the person's exact position over two loops per setting.
Full report: [docs/benchmark/report.md](../docs/benchmark/report.md).

![Accuracy and power added by perception](../docs/benchmark/figures/summary.png)

| | YOLO on the GPU | YOLO on the CPU |
|---|---|---|
| Person tracked while in camera view | 100 % | 100 % |
| Tracking accuracy (MOTA) | 100 % | 100 % |
| Position error, median / 95th percentile | 0.11 / 0.18 m | 0.11 / 0.17 m |
| False tracks, ID switches | 0, 0 | 0, 0 |
| Warning zone correct | 96.6 % | 98.0 % |
| Person in the STOP area but STOP not reported | 0 of 4.8 s | 0 of 4.8 s |
| Power added by perception (CPU package + GPU) | +14.5 W | +5.3 W |
| Energy per processed camera frame | 2.71 J | 1.05 J |

- **Fusion prevents false alarms.** On its own, the lidar finds about one other person-sized
  object per scan (a test box in the world). None became a track, because the camera never
  confirmed it.
- **On this laptop, CPU inference was the efficient choice.** With the same accuracy, YOLO on the
  CPU added 5.3 W and on the GPU 14.5 W: about 2.6 times the energy per frame. The simulation ran
  at about half speed, so the camera node got about 5 frames per second. At that rate most of the
  GPU's extra 12.3 W is the cost of keeping it in its high-power state. A real camera at 30 frames
  per second may change the balance; that was not measured.
- **Measuring found waste.** The first run showed the Python nodes spending CPU on Gazebo's
  `/clock`. After switching them to message timestamps, the camera node with YOLO on the GPU went
  from 0.30 to 0.10 CPU threads on the same laptop. The lidar clustering runs in C++: 2.6 ms of CPU
  per scan against 9.2 ms for the Python version (measured on a 2-core cloud machine), with the
  same output.

![Tracking against the true path](../docs/benchmark/figures/tracking.png)

Position errors include the gap between the body surface the sensors see and the body centre.
One simulated person on flat, empty ground: these are simulation results, not real-world
performance.

## Benchmark: accuracy and power

```bash
ros2 run oseater_perception benchmark
```

It starts the simulation itself (server only, no window), so close any running simulation first.
It runs these phases and takes about 5 to 8 minutes, depending on how fast the simulation runs:

1. **Idle**, 20 s: the laptop's own power draw.
2. **Simulation only**, 40 s: Gazebo with the walking person, no perception.
3. **Simulation + perception**, one phase per setting (`gpu` and `cpu` by default when PyTorch
   can use CUDA): two walking loops (44 s of simulation) each.
4. **Simulation only** again, to check that the baseline did not drift as the laptop warmed up.

**Accuracy.** Every output is compared with the person's exact position. The benchmark computes it
from the scripted path in the world file, using the same spline Gazebo uses to move the actor.
Checked against recorded lidar returns from Gazebo Sim 8, this reference matches within 0.13 m
(95th percentile); the remaining gap is the body surface the lidar sees versus the body centre.

| Metric | Meaning |
|---|---|
| Person tracked while in camera view | share of outputs, while the person is in the camera image, with a track within 0.5 m |
| MOTA | 1 - (misses + false tracks + ID switches) / samples with the person in view |
| Position error | distance between the track and the true position (median and 95th percentile) |
| Warning zone correct | reported zone equals the zone of the true position |
| STOP missed / false STOP | seconds the person was in the STOP area but another zone was reported, and the reverse |
| Camera, lidar | the same checks for each sensor on its own |

**Power.**

| Source | What it covers | Needs |
|---|---|---|
| Intel RAPL | CPU package (cores, integrated GPU, memory controller), and the platform (psys) where the CPU has it | read access, see below |
| `nvidia-smi` | board power of the NVIDIA GPU | NVIDIA driver |
| Battery | the whole laptop | running on battery |

The report shows the average of each phase and the power **added by perception**: each setting
minus the simulation-only baseline. It also shows energy per processed camera frame and CPU use by
component.

### Before running

```bash
# CPU power: the RAPL counters are root-only by default. This allows reading them until reboot.
# It also exposes them to other local programs, a known side channel (CVE-2020-8694); undo with
# the same command and o-r, or reboot.
sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj
```

- Close other programs and leave the laptop alone while it runs.
- For whole-laptop numbers, run on battery. Keep the same power mode for every run you compare.
- The benchmark asks for the NVIDIA GPU (PRIME offload) when it starts Gazebo.

### Options

| Option | Default | |
|---|---|---|
| `--configs gpu,cpu,gpu:640` | `gpu,cpu` (`cpu` without CUDA) | camera inference device, optional YOLO input size |
| `--loops N` | 2 | walking loops scored per setting (22 s each) |
| `--gui` | off | also run the Gazebo window and RViz (adds their power to every phase) |
| `--attach` | off | use a simulation you started yourself (no idle phase) |
| `--out DIR` | `~/oseater_benchmark/<date-time>` | output folder |
| `--from DIR` | | rebuild the report, summary and figures of an earlier run from its saved data |

### Output

`report.md` (tables and figures, ready for GitHub), `summary.txt` (printed at the end),
`figures/summary.png`, `figures/tracking.png`, `figures/power.png`, `results.json`, per-sample CSV
files and the launch logs. To publish a run, copy `report.md` and `figures/` into this repository,
for example under `docs/benchmark/`, and link it from here.

The CPU table includes "Other programs": everything else running on the laptop during each phase.
Power sources a laptop does not really measure (for example a psys counter that reads near zero)
are left out of the tables, with a note saying why.

## Topics

| Topic | Type |
|---|---|
| `/perception/camera/image` | annotated image |
| `/perception/camera/detections` | `vision_msgs/Detection3DArray` |
| `/perception/lidar/obstacle_points` | `PointCloud2` without ground |
| `/perception/lidar/candidates` | `vision_msgs/Detection3DArray` |
| `/perception/people` | tracked people in `base_link` |
| `/perception/people_markers`, `/perception/lidar/markers` | RViz markers (people, labels, zone areas) |
| `/perception/zone` | `std_msgs/String` |

## Install

```bash
sudo apt install ros-humble-vision-msgs ros-humble-message-filters ros-humble-tf2-ros python3-scipy
# The pins keep NumPy 1.x, which ROS Humble's compiled Python packages expect
pip3 install --user "numpy<2" "opencv-python<4.11" ultralytics
```

The model weights (about 7 MB) download on the first run to `~/.cache/oseater_perception/`.

## Run

```bash
colcon build --packages-select oseater_robot_des oseater_perception_cpp oseater_perception
source install/setup.bash
ros2 launch oseater_perception demo.launch.py
```

With the simulation already running: `ros2 launch oseater_perception perception.launch.py`.
Add `lidar_impl:=python` to use the Python lidar node. Parameters are in `config/perception.yaml`;
`params_file:=<path>` uses another file.

### If the simulation is slow

- On a laptop with two GPUs, run on the NVIDIA one. Check with `nvidia-smi` that Gazebo and RViz
  are listed:
  `export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia`
- `gui:=false rviz:=false` runs without the Gazebo window and RViz.
- Fewer lidar rays, for example `lidar_h_samples:=450`.
- In a test without a GPU, most of the robot's simulation cost came from its 45 detailed collision
  meshes (base and 44 wheel rollers), not from the sensors. Simple shapes would be faster but change
  how the robot touches the ground, so the model is unchanged.

## Limitations

- **Not a safety system.** The zone topic is informational and does not command the robot. A real
  machine needs certified safety hardware.
- Flat-ground assumption; `sensor_height` must match the lidar mounting.
- Tested with one simulated person. Crowds, occlusion, poor light and real sensor noise are untested.
- New people need the camera, so there is no detection outside its horizontal field of view
  (87 degrees). Near the robot's front corners the STOP area is partly outside it.
- Track speed is relative to the robot (no ego-motion compensation).
- Camera pose and lidar model must be checked against the real hardware.

## Third-party

- Ultralytics YOLO is offered under AGPL-3.0 or a paid Enterprise licence. Check
  https://www.ultralytics.com/license before using it in closed-source or client work.
- The walking figure (`oseater_robot_des/meshes/walk080.dae`) is a resized copy of `walk.dae` from
  gazebosim/gazebo-classic (Apache-2.0).
