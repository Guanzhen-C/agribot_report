cmake_minimum_required(VERSION 3.16)
project(apple_research_wheel_brake LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(gazebo REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)

add_library(apple_research_wheel_brake SHARED wheel_brake.cpp)
target_compile_features(apple_research_wheel_brake PRIVATE cxx_std_17)
target_include_directories(apple_research_wheel_brake PRIVATE ${GAZEBO_INCLUDE_DIRS})
target_link_libraries(apple_research_wheel_brake ${GAZEBO_LIBRARIES})
ament_target_dependencies(apple_research_wheel_brake gazebo_ros geometry_msgs rclcpp)
