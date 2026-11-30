cmake_minimum_required(VERSION 3.16)
project(apple_research_fixed_parking LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(gazebo REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_srvs REQUIRED)

add_library(apple_research_fixed_parking SHARED fixed_parking.cpp)
target_compile_features(apple_research_fixed_parking PRIVATE cxx_std_17)
target_include_directories(apple_research_fixed_parking PRIVATE ${GAZEBO_INCLUDE_DIRS})
target_link_libraries(apple_research_fixed_parking ${GAZEBO_LIBRARIES})
ament_target_dependencies(apple_research_fixed_parking gazebo_ros rclcpp std_srvs)
