# Note:: This file is need to be updated
# Oseater Robot Description

## Overview

The `oseater_robot_description` package provides a ROS-compatible description for a custom four-wheeled mobile robot named "Oseater." This robot employs a hybrid wheel configuration:

- **Front wheels**: Mecanum wheels, enabling components of lateral and diagonal motion.
- **Rear wheels**: Standard wheels configured for differential drive, providing primary forward/reverse movement and turning through speed differentiation.

This design represents a non-standard hybrid approach, distinct from conventional full-Mecanum omnidirectional platforms or pure differential-drive systems. The configuration seeks to combine partial omnidirectional capabilities with enhanced traction and stability, particularly in forward-directed tasks.

## Key Design Characteristics

### Advantages
- Partial lateral maneuverability from front Mecanum wheels.
- Improved grip and pushing force from rear conventional wheels.
- Potential cost reduction compared to a full four-Mecanum setup.

### Challenges
- Limited true omnidirectional movement due to rear wheel resistance to sideways sliding.
- Increased complexity in kinematic modeling and control algorithms.
- Requirement for custom inverse kinematics to coordinate front and rear wheel velocities effectively.

## Visual References

The following images depict standard four-Mecanum-wheel robot chassis for contextual reference. The Oseater robot modifies this layout by replacing the rear Mecanum wheels with conventional wheels.

*(Insert your actual robot images here once uploaded)*

### Example URDF Visualization in RViz
*(Insert screenshots of your robot model in RViz/Gazebo here)*

## Demonstration Videos

Please upload or provide links to your demonstration videos (e.g., hosted on YouTube, Google Drive, or similar platforms). Suggested video categories:

- Forward/reverse motion and basic turning.
- Attempted lateral and diagonal movement demonstrating hybrid behavior.
- Navigation in constrained environments.

## Package Usage

This package primarily contains:
- URDF/Xacro files defining the robot model.
- Mesh files for visual and collision geometry.
- Launch files for visualization in RViz and simulation in Gazebo.

For integration into navigation stacks or custom controllers, specialized velocity mapping may be required due to the hybrid kinematics.

## Contact

For additional details regarding the URDF structure, custom controllers, or kinematic derivations, please provide further specifications or share relevant files.

---
*Document created on December 21, 2025*
