#!/usr/bin/python3

from os.path import join
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration,PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node
import os

def generate_launch_description():

    oseater_robot_des = get_package_share_directory("oseater_robot_des")
    world_file = LaunchConfiguration("world_file", default = join(oseater_robot_des, "worlds", "empty.sdf"))
    gz_sim_share = get_package_share_directory("ros_gz_sim")

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(gz_sim_share, "launch", "gz_sim.launch.py")),
        launch_arguments={
            # gui:=false runs the Gazebo server only (no window)
            "gz_args" : PythonExpression(["'", world_file, " -r' + ('' if '",
                                          LaunchConfiguration("gui", default="true"),
                                          "'.lower() == 'true' else ' -s')"])

        }.items()
    )
    rviz_config_path = os.path.join(
        get_package_share_directory('oseater_robot_des'),
        'rviz', 'rviz.rviz'
    )
    
    spawn_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(oseater_robot_des, "launch", "robot_spawn_ign.launch.py")),
        launch_arguments={
        }.items()
    )
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_path],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz', default='true'))
    )

    return LaunchDescription([
        gz_sim, spawn_robot, rviz
    ])
