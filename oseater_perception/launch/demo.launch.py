"""Simulation with the walking person, RViz and the perception nodes."""
from os.path import join

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    robot = get_package_share_directory('oseater_robot_des')
    here = get_package_share_directory('oseater_perception')
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(join(robot, 'launch', 'ign.launch.py')),
            launch_arguments={'world_file': join(robot, 'worlds', 'person.sdf')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(join(here, 'launch', 'perception.launch.py'))),
    ])
