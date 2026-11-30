// Read native ODE contacts and finger positions without modifying the plant.
#include <array>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

namespace {
class GripperObserver final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr world, sdf::ElementPtr config) override {
    world_ = std::move(world);
    log_.open(config->Get<std::string>("trace"));
    if (!log_) {
      throw std::runtime_error("Cannot write private gripper observation");
    }
    step_ = gazebo::event::Events::ConnectWorldUpdateEnd([this]() { Observe(); });
  }

 private:
  void Observe() {
    if (!contacts_) {
      const auto vehicle = world_->ModelByName("hil_ackermann");
      if (!vehicle) {
        return;
      }
      for (unsigned i = 0; i < 2; ++i) {
        const auto name = std::to_string(i + 1);
        joints_[i] = vehicle->GetJoint("manipulator_finger_joint" + name);
        finger_[i] = vehicle->GetLink("manipulator_finger" + name);
      }
      finger_[2] = vehicle->GetLink("manipulator_gripper_shell");
      if (!joints_[0] || !joints_[1] || !finger_[0] || !finger_[1] || !finger_[2]) {
        throw std::runtime_error("The native gripper is missing from this capture");
      }
      contacts_ = world_->Physics()->GetContactManager();
    }
    const auto now = world_->SimTime();
    for (unsigned i = 0; i < contacts_->GetContactCount(); ++i) {
      const auto* c = contacts_->GetContact(i);
      if (!c || c->count == 0 || !c->collision1 || !c->collision2 ||
          (now - c->time).Double() < 0. || (now - c->time).Double() > .002) {
        continue;
      }
      Read(c->collision1, c->collision2, c->count);
      Read(c->collision2, c->collision1, c->count);
    }
    if ((now - previous_).Double() < .010) {
      return;
    }
    log_ << std::setprecision(12) << "{\"sim_s\":" << now.Double()
         << ",\"jaw_m\":[" << joints_[0]->Position(0) << ',' << joints_[1]->Position(0)
         << "],\"contacts\":[";
    bool first = true;
    for (const auto& [pair, count] : pairs_) {
      if (!first) {
        log_ << ',';
      }
      first = false;
      log_ << '[' << std::quoted(pair.first) << ',' << std::quoted(pair.second) << ',' << count << ']';
    }
    log_ << "]}\n";
    pairs_.clear();
    previous_ = now;
  }

  void Read(const gazebo::physics::Collision* jaw, const gazebo::physics::Collision* other,
            unsigned points) {
    for (const auto& link : finger_) {
      if (jaw->GetLink() == link) {
        pairs_[{jaw->GetScopedName(), other->GetScopedName()}] += points;
      }
    }
  }

  gazebo::physics::WorldPtr world_;
  gazebo::physics::ContactManager* contacts_ = nullptr;
  std::array<gazebo::physics::JointPtr, 2> joints_;
  std::array<gazebo::physics::LinkPtr, 3> finger_;
  gazebo::common::Time previous_;
  std::map<std::pair<std::string, std::string>, unsigned> pairs_;
  std::ofstream log_;
  gazebo::event::ConnectionPtr step_;
};
GZ_REGISTER_WORLD_PLUGIN(GripperObserver)
}  // namespace
