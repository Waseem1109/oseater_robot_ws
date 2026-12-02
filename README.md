# Oseater robot: camera + lidar person tracking (ROS 2 Humble, Gazebo Sim 8)

![Gazebo Sim and RViz with the person tracked](oseater_perception/docs/figures/demo.gif)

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

This repository is the `src` folder of a ROS 2 workspace. Install the dependencies listed in the
[perception README](oseater_perception/README.md), then:

~~~bash
mkdir -p ~/oseater_ws && cd ~/oseater_ws
git clone https://github.com/Waseem1109/oseater_robot_ws.git src
colcon build
source install/setup.bash
ros2 launch oseater_perception demo.launch.py
~~~

## Oseater Robot Description

### Overview

The `oseater_robot_des` package provides a ROS-compatible description for a custom four-wheeled mobile robot named "Oseater." This robot employs a hybrid wheel configuration:

- **Front wheels**: Mecanum wheels, enabling components of lateral and diagonal motion.
- **Rear wheels**: Standard wheels configured for differential drive, providing primary forward/reverse movement and turning through speed differentiation.

This design represents a non-standard hybrid approach, distinct from conventional full-Mecanum omnidirectional platforms or pure differential-drive systems. The configuration seeks to combine partial omnidirectional capabilities with enhanced traction and stability, particularly in forward-directed tasks.

### Key Design Characteristics

#### Advantages
- Partial lateral maneuverability from front Mecanum wheels.
- Improved grip and pushing force from rear conventional wheels.
- Potential cost reduction compared to a full four-Mecanum setup.

#### Challenges
- Limited true omnidirectional movement due to rear wheel resistance to sideways sliding.
- Increased complexity in kinematic modeling and control algorithms.
- Requirement for custom inverse kinematics to coordinate front and rear wheel velocities effectively.
