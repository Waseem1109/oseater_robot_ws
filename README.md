# Oseater robot: camera + lidar person tracking (ROS 2 Humble, Gazebo Sim 8)

![Gazebo Sim and RViz with the person tracked](docs/demo.gif)

The Oseater robot in simulation, with a front 3D lidar and an RGB-D camera. The perception stack
detects a person with both sensors, tracks them, and reports a CLEAR / SLOW / STOP zone ahead of
the robot. The GIF plays at 5x speed.

| Package | Contents |
|---|---|
| [`oseater_robot_des`](oseater_robot_des) | robot model, sensors, simulation worlds, launch files |
| [`oseater_perception`](oseater_perception) | YOLOv8 camera detection, lidar clustering, fusion and tracking, accuracy and power benchmark |
| [`oseater_perception_cpp`](oseater_perception_cpp) | the lidar clustering node in C++ |

**Results** (simulation, one walking person, HP ZBook 15 G6): 100 % tracking accuracy (MOTA),
0.11 m median position error, and no missed STOP. YOLO on the CPU used 2.6 times less energy per
frame than on the GPU, at the same accuracy. Details and method:
[oseater_perception](oseater_perception/README.md).

Install the dependencies listed in the
[perception README](oseater_perception/README.md), then:

~~~bash
mkdir -p ~/oseater_ws && cd ~/oseater_ws
git clone https://github.com/Waseem1109/oseater_robot_ws.git src
colcon build
source install/setup.bash
ros2 launch oseater_perception demo.launch.py
~~~

## The robot

Oseater combines front mecanum wheels, for some sideways motion, with a rear differential drive for
grip and steering. The rear wheels resist sliding sideways, so the robot is only partly
omnidirectional and needs custom inverse kinematics.

## Contact

Waseem Sajjad · waseemsajjad1109@gmail.com · linkedin.com/in/waseem-sajjad-762956133

---
© 2026 Waseem Sajjad. Licensed under the [Apache License 2.0](LICENSE). The YOLO model and the
walking-person mesh have their own licences, listed under
[Third-party](oseater_perception/README.md#third-party).
