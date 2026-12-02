#!/usr/bin/python3
"""Real OT128: Hesai driver + robot TF + RViz. Needs hesai_ros_driver built and sourced."""
from os.path import join
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share = get_package_share_directory('oseater_robot_des')
    description = ParameterValue(
        Command(['xacro ', join(share, 'urdf', 'Oseater_robot2.xacro')]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('config_path', default_value=join(share, 'config', 'hesai_ot128.yaml')),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': description, 'use_sim_time': False}]),
        Node(package='hesai_ros_driver', executable='hesai_ros_driver_node', output='screen',
             parameters=[{'config_path': LaunchConfiguration('config_path')}]),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', join(share, 'rviz', 'rviz.rviz')]),
    ])
