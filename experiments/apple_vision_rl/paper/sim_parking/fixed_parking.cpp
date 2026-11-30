#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <std_srvs/srv/set_bool.hpp>

namespace {

class FixedParking final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr world, sdf::ElementPtr config) override {
    world_ = world;
    node_ = gazebo_ros::Node::Get(config);
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        std::bind(&FixedParking::Update, this));
    service_ = node_->create_service<std_srvs::srv::SetBool>(
        "/apple_rl/park_fixed",
        [this](const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
               std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
          std::unique_lock<std::mutex> lock(mutex_);
          if (pending_) {
            response->message = "Parking request already pending";
            return;
          }
          engage_ = request->data;
          pending_ = true;
          if (!done_.wait_for(lock, std::chrono::seconds(3), [this] { return !pending_; })) {
            pending_ = false;
            response->message = "No active Gazebo physics tick";
            return;
          }
          response->success = success_;
          response->message = message_;
        });
  }

 private:
  void Apply() {
    success_ = false;
    const auto orchard = world_->ModelByName("orchard_geometry");
    const auto vehicle = world_->ModelByName("hil_ackermann");
    if (!orchard || !vehicle) {
      message_ = "Research orchard and vehicle are required";
      return;
    }
    if (!engage_) {
      if (joint_) {
        joint_->Detach();
        if (!orchard->RemoveJoint(kJoint)) {
          message_ = "Unable to remove the parking joint";
          return;
        }
        joint_.reset();
      }
      success_ = true;
      message_ = "Parking joint released";
      return;
    }
    const auto base = vehicle->GetLink("base_link");
    const auto ground = orchard->GetLink("orchard_world_link");
    if (!base || !ground || joint_) {
      message_ = "Expected an unlocked registered chassis";
      return;
    }
    const auto v = base->WorldLinearVel();
    const auto w = base->WorldAngularVel();
    if (!v.IsFinite() || !w.IsFinite() || std::hypot(v.X(), v.Y()) > 0.035 ||
        std::abs(w.Z()) > 0.05) {
      message_ = "Vehicle is moving";
      return;
    }
    joint_ = orchard->CreateJoint(kJoint, "fixed", ground, base);
    if (!joint_) {
      message_ = "Physics engine did not create a fixed joint";
      return;
    }
    joint_->Attach(ground, base);
    joint_->Load(ground, base, ignition::math::Pose3d::Zero);
    joint_->Init();
    success_ = true;
    message_ = "Fixed joint set at the actual settled pose";
  }

  void Update() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_) {
      try {
        Apply();
      } catch (const std::exception& error) {
        success_ = false;
        message_ = error.what();
      }
      pending_ = false;
      done_.notify_one();
    }
  }

  static constexpr const char* kJoint = "apple_research_fixed_parking";
  gazebo::physics::WorldPtr world_;
  gazebo::physics::JointPtr joint_;
  gazebo_ros::Node::SharedPtr node_;
  gazebo::event::ConnectionPtr update_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr service_;
  std::mutex mutex_;
  std::condition_variable done_;
  bool pending_{false}, engage_{false}, success_{false};
  std::string message_;
};

GZ_REGISTER_WORLD_PLUGIN(FixedParking)
}  // namespace
