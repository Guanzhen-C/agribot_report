#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

namespace {
using ignition::math::Pose3d;
using ignition::math::Quaterniond;
using ignition::math::Vector3d;

// Prescribed finger motion is a bench input; the fruit is never commanded.
class StemBench final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr world, sdf::ElementPtr config) override {
    world_ = std::move(world);
    mode_ = config->Get<std::string>("case");
    if (mode_ != "single" && mode_ != "still" && mode_ != "pull" && mode_ != "push_up") {
      throw std::runtime_error("Unknown original stem bench experiment");
    }
    trace_.open(config->Get<std::string>("trace"));
    if (!trace_) {
      throw std::runtime_error("Cannot create a raw simulator bench trace");
    }
    trace_ << std::setprecision(12);
    step_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        [this](const gazebo::common::UpdateInfo& info) { Update(info.simTime.Double()); });
  }

 private:
  void Drive(const gazebo::physics::LinkPtr& link, Vector3d position, Vector3d velocity) {
    link->SetWorldPose(Pose3d(position, Quaterniond::Identity));
    link->SetLinearVel(velocity);
    link->SetAngularVel(Vector3d::Zero);
  }

  void Update(double t) {
    if (!fruit_) {
      const auto arm = world_->ModelByName("hil_ackermann");
      for (int i = 0; i < 2; ++i) {
        pads_[i] = arm->GetLink("manipulator_finger" + std::to_string(i + 1));
      }
      shell_ = arm->GetLink("manipulator_gripper_shell");
      fruit_ = world_->ModelByName("harvest_apple_1")->GetLink("fruit");
    }
    constexpr double open = .016, closed = .00065;
    const double closing = std::clamp((t - .20) / .24, 0., 1.);
    const double opening = std::clamp((t - 1.05) / .20, 0., 1.);
    const double half_gap = open - (open - closed) * (closing - opening);
    const double gap_rate = t > .20 && t < .44 ? -(open - closed) / .24 :
                            (t > 1.05 && t < 1.25 ? (open - closed) / .20 : 0.);
    const double travel = std::clamp((t - .58) / .16, 0., 1.) * .009;
    const double speed = t > .58 && t < .74 ? .009 / .16 : 0.;
    const double x = (mode_ == "pull" || mode_ == "single") ? travel : 0.;
    const double z = mode_ == "push_up" ? travel : 0.;
    const double vx = (mode_ == "pull" || mode_ == "single") ? speed : 0.;
    const double vz = mode_ == "push_up" ? speed : 0.;
    Drive(shell_, {x, 0., 1.0175 - .0723 + z}, {vx, 0., vz});
    for (int i = 0; i < 2; ++i) {
      const double sign = i == 0 ? 1. : -1.;
      const bool one = mode_ == "single" && i == 1;
      Drive(pads_[i], {x, sign * (one ? open : half_gap), .9995 + z},
            {vx, sign * (one ? 0. : gap_rate), vz});
    }
    if (t - last_ >= .020) {
      last_ = t;
      const auto p = fruit_->WorldPose().Pos();
      const auto v = fruit_->WorldLinearVel();
      trace_ << "{\"sim_s\":" << t << ",\"x_command_m\":" << x << ",\"z_command_m\":" << z
             << ",\"half_gap_m\":" << half_gap << ",\"fruit_xyz_m\":[" << p.X() << ',' << p.Y()
             << ',' << p.Z() << "],\"fruit_speed_m_s\":" << v.Length() << "}\n" << std::flush;
    }
  }

  gazebo::physics::WorldPtr world_;
  gazebo::physics::LinkPtr fruit_, shell_;
  std::array<gazebo::physics::LinkPtr, 2> pads_;
  gazebo::event::ConnectionPtr step_;
  std::string mode_;
  std::ofstream trace_;
  double last_{-1.};
};

GZ_REGISTER_WORLD_PLUGIN(StemBench)
}  // namespace
