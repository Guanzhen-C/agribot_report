#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

namespace {
using Trajectory = trajectory_msgs::msg::JointTrajectory;

class FingerEffort : public gazebo::ModelPlugin {
 public:
  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override {
    node_ = gazebo_ros::Node::Get(sdf);
    grip_damping_ = sdf->Get<double>("extra_grip_damping_n_s_m", 0.).first;
    if (!std::isfinite(grip_damping_) || grip_damping_ < 0. || grip_damping_ > 24.) {
      throw std::runtime_error("Invalid Lite6 simulated finger damping");
    }
    for (size_t i = 0; i < fingers_.size(); ++i) {
      finger_names_[i] = "manipulator_finger_joint" + std::to_string(i + 1);
      fingers_[i] = model->GetJoint(finger_names_[i]);
      if (!fingers_[i] || fingers_[i]->UpperLimit(0) < kOpenM) {
        throw std::runtime_error("Expected both original Lite6 prismatic finger joints");
      }
    }
    for (size_t i = 0; i < arm_names_.size(); ++i) {
      arm_names_[i] = "manipulator_joint" + std::to_string(i + 1);
    }
    arm_pose_ = node_->create_publisher<Trajectory>("/apple_rl/arm_pose", 2);
    servo_ = node_->create_subscription<Trajectory>(
        "/manipulator/joint_trajectory", 2,
        [this](Trajectory::ConstSharedPtr message) { Receive(*message); });
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        [this](const gazebo::common::UpdateInfo&) { ApplyEffort(); });
  }

 private:
  void Receive(const Trajectory& input) {
    if (input.points.size() != 1 || input.joint_names.size() != 8 ||
        input.points[0].positions.size() != input.joint_names.size()) {
      return;
    }
    const auto& positions = input.points[0].positions;
    if (!std::equal(arm_names_.begin(), arm_names_.end(), input.joint_names.begin()) ||
        !std::equal(finger_names_.begin(), finger_names_.end(), input.joint_names.begin() + 6) ||
        !std::all_of(positions.begin(), positions.end(), [](double p) { return std::isfinite(p); })) {
      return;
    }
    {
      std::lock_guard<std::mutex> guard(mutex_);
      targets_ = {std::clamp(positions[6], 0., kOpenM), std::clamp(positions[7], 0., kOpenM)};
    }
    Trajectory output;
    output.header = input.header;
    output.joint_names.assign(arm_names_.begin(), arm_names_.end());
    auto& point = output.points.emplace_back();
    point.positions.assign(positions.begin(), positions.begin() + 6);
    arm_pose_->publish(output);
  }

  void ApplyEffort() {
    std::array<double, 2> targets;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      targets = targets_;
    }
    for (size_t i = 0; i < fingers_.size(); ++i) {
      const auto& joint = fingers_[i];
      const double damping = 8. + (targets[i] < .0028 ? grip_damping_ : 0.);
      const double force = 1800. * (targets[i] - joint->Position(0)) - damping * joint->GetVelocity(0);
      if (std::isfinite(force)) {
        joint->SetForce(0, std::clamp(force, -2., 2.));
      }
    }
  }

  static constexpr double kOpenM = .0089;
  double grip_damping_{0.};
  std::array<double, 2> targets_{kOpenM, kOpenM};
  std::array<gazebo::physics::JointPtr, 2> fingers_;
  std::array<std::string, 2> finger_names_;
  std::array<std::string, 6> arm_names_;
  std::mutex mutex_;
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Publisher<Trajectory>::SharedPtr arm_pose_;
  rclcpp::Subscription<Trajectory>::SharedPtr servo_;
  gazebo::event::ConnectionPtr update_;
};
GZ_REGISTER_MODEL_PLUGIN(FingerEffort)
}  // namespace
