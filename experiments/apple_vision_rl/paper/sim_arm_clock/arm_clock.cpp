#include <cstdint>
#include <functional>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <rosgraph_msgs/msg/clock.hpp>

namespace {

class ArmClock final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr, sdf::ElementPtr config) override {
    node_ = gazebo_ros::Node::Get(config);
    publisher_ = node_->create_publisher<rosgraph_msgs::msg::Clock>(
        "/apple_rl/arm_clock", rclcpp::ClockQoS());
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        std::bind(&ArmClock::Publish, this, std::placeholders::_1));
  }

 private:
  void Publish(const gazebo::common::UpdateInfo & info) {
    const auto & sim = info.simTime;
    const int64_t ns = static_cast<int64_t>(sim.sec) * 1000000000LL + sim.nsec;
    if (ns < last_ns_) {
      last_ns_ = ns - kPeriodNs;
    }
    if (ns < 0 || ns - last_ns_ < kPeriodNs) {
      return;
    }
    last_ns_ = ns;
    rosgraph_msgs::msg::Clock message;
    message.clock.sec = sim.sec;
    message.clock.nanosec = sim.nsec;
    publisher_->publish(message);
  }

  static constexpr int64_t kPeriodNs = 10000000LL;
  int64_t last_ns_{-kPeriodNs};
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr publisher_;
  gazebo::event::ConnectionPtr update_;
};

GZ_REGISTER_WORLD_PLUGIN(ArmClock)

}  // namespace
