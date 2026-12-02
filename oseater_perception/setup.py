from glob import glob
from setuptools import setup

name = 'oseater_perception'

setup(
    name=name,
    version='0.1.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', glob('launch/*.launch.py')),
        ('share/' + name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Waseem Sajjad',
    maintainer_email='waseemsajjad1109@gmail.com',
    description='Camera + depth + lidar person detection and tracking',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'lidar_detector = oseater_perception.lidar_node:main',
        'camera_detector = oseater_perception.camera_node:main',
        'person_fusion = oseater_perception.fusion_node:main',
        'benchmark = oseater_perception.benchmark:main',
    ]},
)
