#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <stdexcept>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

namespace {

class TractionWitness final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr world, sdf::ElementPtr config) override {
    world_ = world;
    if (!world_->Physics() || world_->Physics()->GetType() != "ode") {
      throw std::invalid_argument("The traction witness expects the private ODE world");
    }
    trace_.open(config->Get<std::string>("trace_file"));
    if (!trace_) {
      throw std::runtime_error("Cannot write the private tire-force stream");
    }
    trace_ << std::setprecision(12);
    update_ = gazebo::event::Events::ConnectWorldUpdateEnd(
        std::bind(&TractionWitness::ReadContacts, this));
  }

 private:
  using Vector = ignition::math::Vector3d;

  bool Bind() {
    auto model = world_->ModelByName("hil_ackermann");
    auto orchard = world_->ModelByName("orchard_geometry");
    if (!model || !orchard) {
      return false;
    }
    const auto terrain = orchard->GetLink("orchard_world_link");
    const auto ground = terrain ? terrain->GetCollision("ground_collision") : nullptr;
    ground_ = ground.get();
    base_ = model->GetLink("base_link");
    steering_[0] = model->GetJoint("front_left_steering_joint");
    steering_[1] = model->GetJoint("front_right_steering_joint");
    for (std::size_t i = 0; i < wheels_.size(); ++i) {
      wheels_[i] = model->GetLink(kWheelNames[i]);
      if (!wheels_[i] || !wheels_[i]->GetCollision("wheel_collision")) {
        return false;
      }
      tires_[i] = wheels_[i]->GetCollision("wheel_collision").get();
    }
    return ground_ && base_ && steering_[0] && steering_[1];
  }

  void Number(double v) {
    if (std::isfinite(v)) {
      trace_ << v;
    } else {
      trace_ << "null";
    }
  }

  void Axis(const Vector& v) {
    trace_ << '[';
    Number(v.X());
    trace_ << ',';
    Number(v.Y());
    trace_ << ',';
    Number(v.Z());
    trace_ << ']';
  }

  void ReadContacts() {
    if (!bound_ && !(bound_ = Bind())) {
      return;
    }
    const auto stamp = world_->SimTime();
    const auto ns = static_cast<std::int64_t>(stamp.sec) * 1000000000 + stamp.nsec;
    if (ns - last_ns_ < 20000000) {
      return;
    }
    last_ns_ = ns;
    const auto pose = base_->WorldPose();
    trace_ << "{\"sim_ns\":" << ns << ",\"base_xyz\":";
    Axis(pose.Pos());
    trace_ << ",\"base_rpy\":";
    Axis(pose.Rot().Euler());
    trace_ << ",\"steering_rad\":[";
    Number(steering_[0]->Position(0));
    trace_ << ',';
    Number(steering_[1]->Position(0));
    trace_ << "],\"contacts\":[";
    bool first = true;
    const auto manager = world_->Physics()->GetContactManager();
    for (unsigned i = 0; i < manager->GetContactCount(); ++i) {
      const auto* c = manager->GetContact(i);
      if (!c || (c->collision1 != ground_ && c->collision2 != ground_)) {
        continue;
      }
      const bool first_is_tire = c->collision2 == ground_;
      const auto* other = first_is_tire ? c->collision1 : c->collision2;
      for (std::size_t w = 0; w < tires_.size(); ++w) {
        if (other != tires_[w]) {
          continue;
        }
        const auto rotation = wheels_[w]->WorldPose().Rot();
        for (int j = 0; j < c->count; ++j) {
          // ODE feedback stores forces in the respective link frames but normals in world.
          const Vector local = first_is_tire ? c->wrench[j].body1Force : c->wrench[j].body2Force;
          const Vector normal = c->normals[j].Z() < 0 ? -c->normals[j] : c->normals[j];
          if (!first) {
            trace_ << ',';
          }
          first = false;
          trace_ << "{\"wheel\":" << w << ",\"position\":";
          Axis(c->positions[j]);
          trace_ << ",\"normal\":";
          Axis(normal);
          trace_ << ",\"force_on_tire_world_n\":";
          Axis(rotation.RotateVector(local));
          trace_ << ",\"depth_m\":";
          Number(c->depths[j]);
          trace_ << '}';
        }
        break;
      }
    }
    trace_ << "]}" << std::endl;
  }

  static constexpr std::array<const char*, 4> kWheelNames{
      "front_left_wheel_link", "front_right_wheel_link", "rear_left_wheel_link", "rear_right_wheel_link"};
  gazebo::physics::WorldPtr world_;
  gazebo::physics::LinkPtr base_;
  std::array<gazebo::physics::LinkPtr, 4> wheels_;
  std::array<gazebo::physics::Collision*, 4> tires_{};
  std::array<gazebo::physics::JointPtr, 2> steering_;
  gazebo::physics::Collision* ground_{nullptr};
  std::ofstream trace_;
  std::int64_t last_ns_{-20000000};
  bool bound_{false};
  gazebo::event::ConnectionPtr update_;
};

GZ_REGISTER_WORLD_PLUGIN(TractionWitness)
}  // namespace
