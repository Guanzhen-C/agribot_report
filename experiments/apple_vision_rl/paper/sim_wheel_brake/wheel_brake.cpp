#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/twist.hpp>

namespace {

class WheelBrake final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr world, sdf::ElementPtr config) override {
    world_ = world;
    enabled_ = config->Get<bool>("enabled");
    torque_ = config->Get<double>("front_torque_nm");
    auto topic = config->Get<std::string>("command_topic");
    if (topic != "/apple_rl/base/cmd_vel" || !std::isfinite(torque_) || torque_ <= 0. ||
        torque_ > 200. || world_->Physics()->GetType() != "ode") {
      throw std::invalid_argument("Expected the private ODE Ackermann scene");
    }
    trace_.open(config->Get<std::string>("trace_file"), std::ios::out | std::ios::trunc);
    if (!trace_) {
      throw std::runtime_error("Could not open the private wheel trace");
    }
    trace_ << std::boolalpha << std::setprecision(12);
    node_ = gazebo_ros::Node::Get(config);
    commands_ = node_->create_subscription<geometry_msgs::msg::Twist>(
        topic, 1, [this](const geometry_msgs::msg::Twist::SharedPtr msg) {
          if (!std::isfinite(msg->linear.x) || !std::isfinite(msg->angular.z)) {
            return;
          }
          std::lock_guard<std::mutex> lock(mutex_);
          command_ = msg->linear.x;
          zero_ = command_ == 0. && msg->angular.z == 0.;
          drove_ = drove_ || std::abs(command_) >= 1e-4;
          ++sequence_;
        });
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        std::bind(&WheelBrake::Update, this, std::placeholders::_1));
  }

 private:
  bool BindJoints() {
    const auto model = world_->ModelByName("hil_ackermann");
    if (!model) {
      return false;
    }
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      joints_[i] = model->GetJoint(kNames[i]);
      if (!joints_[i]) {
        return false;
      }
    }
    return true;
  }

  void Update(const gazebo::common::UpdateInfo& info) {
    if (!bound_ && !(bound_ = BindJoints())) {
      return;
    }
    bool requested, drove, zero;
    double command;
    unsigned long sequence;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      drove = drove_;
      zero = zero_;
      command = command_;
      sequence = sequence_;
    }
    requested = enabled_ && drove && zero;
    const bool changed = requested != active_;
    if (changed) {
      // Only the two previously passive front joints are owned by this plugin.
      for (std::size_t i = 0; i < 2; ++i) {
        if (requested) {
          motor_ok_ = joints_[i]->SetParam("vel", 0, 0.0) && motor_ok_;
        }
        motor_ok_ = joints_[i]->SetParam("fmax", 0, requested ? torque_ : 0.) && motor_ok_;
      }
      active_ = requested;
    }
    const double now = info.simTime.Double();
    if (!changed && now - last_ < .025) {
      return;
    }
    last_ = now;
    trace_ << "{\"sim_s\":" << now << ",\"enabled\":" << enabled_
           << ",\"front_brake\":" << active_ << ",\"motor_ok\":" << motor_ok_
           << ",\"drive_seen\":" << drove << ",\"zero_cmd\":" << zero
           << ",\"vx_cmd\":" << command << ",\"received\":" << sequence;
    WriteJointVector("\"fmax_nm\"", [](const auto& joint) { return joint->GetParam("fmax", 0); });
    WriteJointVector("\"target_radps\"", [](const auto& joint) { return joint->GetParam("vel", 0); });
    WriteJointVector("\"measured_radps\"", [](const auto& joint) { return joint->GetVelocity(0); });
    trace_ << "}" << std::endl;
  }

  template <class Read>
  void WriteJointVector(const char* key, Read read) {
    trace_ << "," << key << ":[";
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const double value = read(joints_[i]);
      if (i) {
        trace_ << ",";
      }
      if (std::isfinite(value)) {
        trace_ << value;
      } else {
        trace_ << "null";
      }
    }
    trace_ << "]";
  }

  static constexpr std::array<const char*, 4> kNames{
      "front_left_wheel_joint", "front_right_wheel_joint",
      "rear_left_wheel_joint", "rear_right_wheel_joint"};
  gazebo::physics::WorldPtr world_;
  std::array<gazebo::physics::JointPtr, 4> joints_;
  gazebo_ros::Node::SharedPtr node_;
  std::ofstream trace_;
  std::mutex mutex_;
  double torque_{0.}, last_{-1.}, command_{0.};
  unsigned long sequence_{0};
  bool enabled_{false}, active_{false}, bound_{false}, motor_ok_{true};
  bool drove_{false}, zero_{false};
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr commands_;
  gazebo::event::ConnectionPtr update_;
};

GZ_REGISTER_WORLD_PLUGIN(WheelBrake)
}  // namespace
