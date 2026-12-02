#!/usr/bin/python3

from os.path import join
from xacro import parse, process_doc
from launch import LaunchDescription
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory

def get_xacro_to_doc(xacro_file_path, mappings):
    doc = parse(open(xacro_file_path))
    process_doc(doc, mappings=mappings)
    return doc

def generate_launch_description():
   
    oseater_robot_des = get_package_share_directory("oseater_robot_des")
    robot_description = ParameterValue(
        Command(['xacro ', join(oseater_robot_des, 'urdf/Oseater_robot2.xacro'),
                 ' lidar_h_samples:=', LaunchConfiguration('lidar_h_samples', default='900'),
                 ' lidar_visualize:=', LaunchConfiguration('lidar_visualize', default='false')]),
        value_type=str)

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}]
    )

    gz_spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-topic", "/robot_description",
            "-name", "oseater_robot",
            "-allow_renaming", "true",
            "-z", "2.0",
            "-x", "0.0",
            "-y", "0.0",
            "-Y", "0.0"
        ]
    )

    gz_ros2_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist@ignition.msgs.Twist",
            "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
            "/tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V",
            "/joint_states@sensor_msgs/msg/JointState[ignition.msgs.Model",
            "/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry",
            # gpu_lidar publishes the 3D cloud on <topic>/points
            "/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked",

            # front RGB-D camera
            "/camera/image@sensor_msgs/msg/Image[ignition.msgs.Image",
            "/camera/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo",
        ],
        # same topic name as the real Hesai driver
        remappings=[("/lidar/points", "/lidar_points")],
    )

    return LaunchDescription([
        robot_state_publisher,
        gz_spawn_entity,
        gz_ros2_bridge
    ])
