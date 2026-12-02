cmake_minimum_required(VERSION 3.16)
project(oseater_perception_cpp)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)    # an unoptimised build would lose most of the speed
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

add_executable(lidar_detector src/lidar_detector.cpp)
target_include_directories(lidar_detector PRIVATE include)
ament_target_dependencies(lidar_detector rclcpp sensor_msgs vision_msgs visualization_msgs)

install(TARGETS lidar_detector DESTINATION lib/${PROJECT_NAME})

ament_package()
