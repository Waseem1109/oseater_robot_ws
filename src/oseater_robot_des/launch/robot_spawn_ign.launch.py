#!/usr/bin/python3

from os.path import join
from xacro import parse, process_doc
from launch import LaunchDescription
from launch.substitutions import  Command
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def get_xacro_to_doc(xacro_file_path, mappings):
    doc = parse(open(xacro_file_path))
    process_doc(doc, mappings=mappings)
    return doc

def generate_launch_description():
   
    oseater_robot_des = get_package_share_directory("oseater_robot_des")
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[
                    {'robot_description': Command( \
                    ['xacro ', join(oseater_robot_des, 'urdf/Oseater_robot2.xacro'),
                    ])}]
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
            "/joint_state@sensor_msgs/msg/JointState[ignition.msgs.Model",
            "/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan",
            "/pc2@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked",
            
        ],
    )

    return LaunchDescription([
        robot_state_publisher,
        gz_spawn_entity,
        gz_ros2_bridge
    ])
