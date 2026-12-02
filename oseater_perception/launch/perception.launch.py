from os.path import join

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = join(get_package_share_directory('oseater_perception'),
                          'config', 'perception.yaml')
    params = LaunchConfiguration('params_file')
    sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    # lidar_impl:=python switches back to the Python lidar node
    lidar_package = PythonExpression([
        "'oseater_perception_cpp' if '", LaunchConfiguration('lidar_impl'),
        "' == 'cpp' else 'oseater_perception'"])
    # The camera and fusion nodes work on message stamps and need no clock. Without sim time
    # they skip /clock, which Gazebo publishes about 1000 times per simulated second.
    nodes = [Node(package=package, executable=name, name=name, output='screen',
                  parameters=[params, {'use_sim_time': use_sim}])
             for name, package, use_sim in (('lidar_detector', lidar_package, sim_time),
                                            ('camera_detector', 'oseater_perception', False),
                                            ('person_fusion', 'oseater_perception', False))]
    return LaunchDescription(
        [DeclareLaunchArgument('use_sim_time', default_value='true'),
         DeclareLaunchArgument('params_file', default_value=default_params),
         DeclareLaunchArgument('lidar_impl', default_value='cpp', choices=['cpp', 'python'])]
        + nodes)
