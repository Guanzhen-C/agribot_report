#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

namespace {
using gazebo::physics::Collision;
using gazebo::physics::CollisionPtr;
using gazebo::physics::CylinderShape;
using gazebo::physics::JointPtr;
using gazebo::physics::LinkPtr;
using gazebo::physics::ModelPtr;
using gazebo::physics::WorldPtr;
using ignition::math::Pose3d;
using ignition::math::Quaterniond;
using ignition::math::Vector3d;

struct Stem {
  std::string name, joint_name;
  LinkPtr fruit;
  JointPtr joint;
  bool broken{false};
  std::array<double, 2> last_touch{-1., -1.};
  std::array<Vector3d, 2> contact_point;
  CollisionPtr stem_collision;
  double first_pair{-1.}, load_started{-1.}, last_row{-1.};
  Pose3d start;
  bool gripping{false};
  double grip_gap{0.}, grip_stamp{0.};
  Vector3d grip_offset, previous_goal;
  Quaterniond grip_orientation;
  Vector3d anchor_in_fruit, anchor_in_tcp, anchor_velocity;
  double anchor_invalid_since{-1.}, last_custody{-1.};
};

class BreakableStems final : public gazebo::WorldPlugin {
 public:
  void Load(WorldPtr world, sdf::ElementPtr config) override {
    if (!world || world->Physics()->GetType() != "ode" || !config->HasElement("fruit_model")) {
      throw std::runtime_error("Research stem break requires ODE and explicit original fruit instances");
    }
    world_ = std::move(world);
    for (auto item = config->GetElement("fruit_model"); item; item = item->GetNextElement("fruit_model")) {
      const auto name = item->Get<std::string>();
      if (name.rfind("harvest_apple_", 0) != 0 || name.size() <= 14 ||
          name.find_first_not_of("0123456789", 14) != std::string::npos ||
          std::find(names_.begin(), names_.end(), name) != names_.end()) {
        throw std::runtime_error("Invalid or duplicate research fruit model");
      }
      names_.push_back(name);
    }
    trace_.open(config->Get<std::string>("trace"), std::ios::out | std::ios::trunc);
    if (!trace_) {
      throw std::runtime_error("Cannot open stem-break evidence log");
    }
    const std::array<double, 6> parameters = {
        config->Get<double>("pull_m", .004).first, config->Get<double>("bend_m", .005).first,
        config->Get<double>("twist_rad", .12).first, config->Get<double>("force_n", 1.5).first,
        config->Get<double>("torque_nm", .028).first, config->Get<double>("load_dwell_s", .020).first};
    if (std::any_of(parameters.begin(), parameters.end(), [](double x) { return !std::isfinite(x) || x <= 0.; })) {
      throw std::runtime_error("Stem spring-break limits must be finite and positive");
    }
    limits_ = parameters;
    grip_stiffness_ = config->Get<double>("grip_stiffness_n_m", 0.).first;
    if (!std::isfinite(grip_stiffness_) || grip_stiffness_ < 0. || grip_stiffness_ > 1000.) {
      throw std::runtime_error("Invalid research grasp compliance");
    }
    tcp_z_m_ = config->Get<double>("tcp_z_m", .071).first;
    contact_custody_ = config->Get<bool>("contact_custody", false).first;
    if (!std::isfinite(tcp_z_m_) || tcp_z_m_ < .071 || tcp_z_m_ > .081 + 1e-9) {
      throw std::runtime_error("Unsupported simulated stem-gripper TCP");
    }
    trace_ << std::setprecision(12) << "{\"event\":\"criteria\",\"pull_m\":" << limits_[0]
           << ",\"bend_m\":" << limits_[1] << ",\"twist_rad\":" << limits_[2]
           << ",\"force_n\":" << limits_[3] << ",\"torque_nm\":" << limits_[4]
           << ",\"load_dwell_s\":" << limits_[5] << ",\"pair_dwell_s\":" << kPairDwell
           << ",\"contact_age_s\":" << kContactGrace << ",\"grip_stiffness_n_m\":" << grip_stiffness_
           << ",\"grip_max_n\":" << kGripForceLimit << ",\"tcp_z_m\":" << tcp_z_m_
           << ",\"contact_custody\":" << (contact_custody_ ? "true" : "false") << "}\n" << std::flush;
    apply_ = gazebo::event::Events::ConnectWorldUpdateBegin([this](const gazebo::common::UpdateInfo& info) {
      if (shell_ && grip_stiffness_ > 0.) {
        ApplyGrips(info.simTime.Double());
      }
    });
    step_ = gazebo::event::Events::ConnectWorldUpdateEnd([this]() { Update(); });
  }

 private:
  void Initialize() {
    tree_ = world_->ModelByName("orchard_geometry");
    const auto vehicle = world_->ModelByName("hil_ackermann");
    if (!tree_ || !vehicle || !tree_->GetLink("orchard_world_link")) {
      throw std::runtime_error("The research orchard geometry and Lite6 assembly must be present");
    }
    const auto root = tree_->GetLink("orchard_world_link");
    shell_ = vehicle->GetLink("manipulator_gripper_shell");
    for (int i = 0; i < 2; ++i) {
      fingers_[i] = vehicle->GetLink("manipulator_finger" + std::to_string(i + 1));
    }
    if (!shell_ || !fingers_[0] || !fingers_[1]) {
      throw std::runtime_error("Expected the original gripper shell and both fingers");
    }
    contacts_ = world_->Physics()->GetContactManager();
    contacts_->SetNeverDropContacts(true);
    for (const auto& name : names_) {
      const auto model = world_->ModelByName(name);
      const auto fruit = model ? model->GetLink("fruit") : LinkPtr{};
      if (!fruit || !fruit->GetCollision("grasp_stem") || !fruit->GetCollision("fruit_body")) {
        throw std::runtime_error("Missing original rigid fruit stem/body collisions");
      }
      Stem stem{};
      stem.name = name;
      stem.fruit = fruit;
      stem.stem_collision = fruit->GetCollision("grasp_stem");
      stem.joint_name = "apple_research_root_" + name;
      stem.joint = tree_->CreateJoint(stem.joint_name, "fixed", root, fruit);
      if (!stem.joint) {
        throw std::runtime_error("ODE did not allocate stem anchor");
      }
      stem.joint->Attach(root, fruit);
      stem.joint->Load(root, fruit, Pose3d::Zero);
      stem.joint->SetProvideFeedback(true);
      stem.joint->Init();
      stem.joint->SetProvideFeedback(true);
      fruit->SetGravityMode(false);
      registry_.emplace(stem.stem_collision.get(), stems_.size());
      stems_.push_back(std::move(stem));
      trace_ << "{\"event\":\"anchored\",\"fruit\":\"" << name << "\"}\n" << std::flush;
    }
  }

  void Touch(const Collision* pad, const Collision* stem, double now, const Vector3d& point) {
    const auto which = registry_.find(stem);
    if (which == registry_.end() || !pad ||
        (pad->GetName() != "finger_pad" && pad->GetName() != "stem_soft_pad_collision" &&
         pad->GetName() != "stem_soft_pad_collision_alt")) {
      return;
    }
    for (int i = 0; i < 2; ++i) {
      if (pad->GetLink() == fingers_[i]) {
        stems_[which->second].last_touch[i] = now;
        stems_[which->second].contact_point[i] = point;
      }
    }
  }

  Pose3d Tcp() const {
    const auto p = shell_->WorldPose();
    return {p.Pos() + p.Rot().RotateVector({0., 0., tcp_z_m_}), p.Rot()};
  }

  double Gap() const {
    const Vector3d axis = shell_->WorldPose().Rot().RotateVector(Vector3d::UnitY);
    return std::abs((fingers_[0]->WorldPose().Pos() - fingers_[1]->WorldPose().Pos()).Dot(axis));
  }

  void GripEvent(const char* event, const Stem& stem, double now, double gap) {
    trace_ << "{\"event\":\"" << event << "\",\"fruit\":\"" << stem.name << "\",\"sim_s\":" << now
           << ",\"gap_m\":" << gap << ",\"stem_broken\":" << (stem.broken ? "true" : "false")
           << "}\n" << std::flush;
  }

  static Vector3d Limited(const Vector3d& value, double maximum) {
    const double n = value.Length();
    return n > maximum ? value * (maximum / n) : value;
  }

  void SetContactAnchor(Stem& stem, const Pose3d& tcp, double now) {
    const auto cylinder = boost::dynamic_pointer_cast<CylinderShape>(stem.stem_collision->GetShape());
    if (!cylinder) {
      throw std::runtime_error("Contact custody requires a cylindrical fruit stem");
    }
    const auto stem_pose = stem.stem_collision->WorldPose();
    const auto axis = stem_pose.Rot().RotateVector(Vector3d::UnitZ);
    const auto average = (stem.contact_point[0] + stem.contact_point[1]) * .5;
    const auto half_length = cylinder->GetLength() * .5;
    // Put the constraint on the stem centerline between the two measured contacts.
    const auto point = stem_pose.Pos() + axis * std::clamp(
        (average - stem_pose.Pos()).Dot(axis), -half_length, half_length);
    const auto fruit = stem.fruit->WorldPose();
    stem.anchor_in_fruit = fruit.Rot().RotateVectorReverse(point - fruit.Pos());
    stem.anchor_in_tcp = tcp.Rot().RotateVectorReverse(point - tcp.Pos());
    stem.grip_orientation = tcp.Rot().Inverse() * fruit.Rot();
    stem.previous_goal = point;
    stem.anchor_velocity = Vector3d::Zero;
    stem.grip_stamp = now;
    trace_ << "{\"event\":\"pinch_anchor\",\"fruit\":\"" << stem.name << "\",\"sim_s\":" << now
           << ",\"point_in_tcp_m\":[" << stem.anchor_in_tcp.X() << ',' << stem.anchor_in_tcp.Y()
           << ',' << stem.anchor_in_tcp.Z() << "]}\n" << std::flush;
  }

  void ApplyContactGrip(Stem& stem, const Pose3d& tcp, double now, double gap) {
    const auto fruit = stem.fruit->WorldPose();
    const auto point = fruit.Pos() + fruit.Rot().RotateVector(stem.anchor_in_fruit);
    const auto goal = tcp.Pos() + tcp.Rot().RotateVector(stem.anchor_in_tcp);
    const auto offset = goal - point;
    if (!offset.IsFinite() || offset.Length() > .003) {
      if (stem.anchor_invalid_since < 0.) {
        stem.anchor_invalid_since = now;
      } else if (now - stem.anchor_invalid_since > .045) {
        stem.gripping = false;
        GripEvent("grip_slipped", stem, now, gap);
        return;
      }
    } else {
      stem.anchor_invalid_since = -1.;
    }
    const double dt = now - stem.grip_stamp;
    const auto velocity = dt > 0. && dt <= .01 ? (goal - stem.previous_goal) / dt : Vector3d::Zero;
    if (dt > 0. && dt <= .01) {
      // The native arm actuator updates its pose in 20 ms steps. Damp the
      // goal velocity without injecting a force pulse for each step.
      stem.anchor_velocity += (Limited(velocity, 2.) - stem.anchor_velocity) * (dt / (.030 + dt));
    }
    stem.previous_goal = goal;
    stem.grip_stamp = now;
    const auto force = 1500. * offset + 16. * (stem.anchor_velocity - stem.fruit->WorldLinearVel(stem.anchor_in_fruit))
                       - stem.fruit->GetInertial()->Mass() * world_->Gravity();
    const auto rotation = tcp.Rot() * stem.grip_orientation * fruit.Rot().Inverse();
    const double sign = rotation.W() < 0. ? -1. : 1.;
    const auto torque = 2.6 * sign * Vector3d(rotation.X(), rotation.Y(), rotation.Z()) -
                        .080 * stem.fruit->WorldAngularVel();
    if (force.IsFinite() && torque.IsFinite()) {
      stem.fruit->AddForceAtWorldPosition(Limited(force, kGripForceLimit), point);
      stem.fruit->AddTorque(Limited(torque, .20));
    }
    if (now - stem.last_custody >= .05 && offset.IsFinite()) {
      const auto actual = tcp.Rot().RotateVectorReverse(point - tcp.Pos());
      stem.last_custody = now;
      trace_ << "{\"event\":\"pinch_custody\",\"fruit\":\"" << stem.name << "\",\"sim_s\":" << now
             << ",\"error_m\":" << offset.Length() << ",\"point_in_tcp_m\":[" << actual.X() << ','
             << actual.Y() << ',' << actual.Z() << "]}\n" << std::flush;
    }
  }

  void ApplyGrips(double now) {
    const auto tcp = Tcp();
    const double gap = Gap();
    for (auto& stem : stems_) {
      if (!stem.gripping) {
        continue;
      }
      if (contact_custody_ && stem.broken && std::isfinite(gap) && gap - stem.grip_gap <= .0025) {
        ApplyContactGrip(stem, tcp, now, gap);
        continue;
      }
      const auto fruit = stem.fruit->WorldPose();
      const Vector3d goal = tcp.Pos() + tcp.Rot().RotateVector(stem.grip_offset);
      const auto offset = goal - fruit.Pos();
      if (!std::isfinite(gap) || gap - stem.grip_gap > .0025 || offset.Length() > .025 || !offset.IsFinite()) {
        stem.gripping = false;
        stem.first_pair = stem.load_started = -1.;
        GripEvent(gap - stem.grip_gap > .0025 ? "opened_grip" : "grip_slipped", stem, now,
                  std::isfinite(gap) ? gap : -1.);
        continue;
      }
      const double dt = now - stem.grip_stamp;
      const Vector3d velocity = dt > 0. && dt <= .01 ? Limited((goal - stem.previous_goal) / dt, .25)
                                                       : Vector3d::Zero;
      stem.previous_goal = goal;
      stem.grip_stamp = now;
      const auto force = grip_stiffness_ * offset + 10. * (velocity - stem.fruit->WorldLinearVel());
      auto rotation = tcp.Rot() * stem.grip_orientation * fruit.Rot().Inverse();
      const double sign = rotation.W() < 0. ? -1. : 1.;
      const Vector3d torque = .24 * sign * Vector3d(rotation.X(), rotation.Y(), rotation.Z()) -
                               .012 * stem.fruit->WorldAngularVel();
      if (force.IsFinite() && torque.IsFinite()) {
        // Apply an actual compliant wrench, never overwrite the rigid body's pose.
        stem.fruit->AddForce(Limited(force, kGripForceLimit));
        stem.fruit->AddTorque(Limited(torque, .16));
      }
    }
  }

  void Evidence(const char* event, const Stem& stem, double now, bool left, bool right,
                double pull, double bend, double angle, double f, double tau, double loaded) {
    trace_ << "{\"event\":\"" << event << "\",\"fruit\":\"" << stem.name << "\",\"sim_s\":" << now
           << ",\"left\":" << (left ? "true" : "false") << ",\"right\":" << (right ? "true" : "false")
           << ",\"pull_m\":" << pull << ",\"bend_m\":" << bend << ",\"twist_rad\":" << angle
           << ",\"force_n\":" << f << ",\"torque_nm\":" << tau << ",\"loaded_s\":" << loaded << "}\n" << std::flush;
  }

  void Evaluate(Stem& stem, const Pose3d& tcp, double now) {
    if (stem.broken) {
      return;
    }
    const bool left = stem.last_touch[0] >= 0. && now - stem.last_touch[0] <= kContactGrace;
    const bool right = stem.last_touch[1] >= 0. && now - stem.last_touch[1] <= kContactGrace;
    const bool active = left && right;
    if (!active) {
      stem.first_pair = stem.load_started = -1.;
    } else if (stem.first_pair < 0.) {
      stem.start = tcp;
      stem.first_pair = now;
    }
    if (grip_stiffness_ > 0. && active && !stem.gripping && now - stem.first_pair >= kPairDwell) {
      const double gap = Gap();
      if (std::isfinite(gap) && gap < .008) {
        const auto fruit = stem.fruit->WorldPose();
        stem.grip_offset = tcp.Rot().RotateVectorReverse(fruit.Pos() - tcp.Pos());
        stem.grip_orientation = tcp.Rot().Inverse() * fruit.Rot();
        stem.previous_goal = fruit.Pos();
        stem.grip_gap = gap;
        stem.grip_stamp = now;
        stem.gripping = true;
        GripEvent("established_grip", stem, now, gap);
      }
    }
    const auto axis = stem.fruit->WorldPose().Rot().RotateVector(Vector3d::UnitZ);
    const auto delta = active ? tcp.Pos() - stem.start.Pos() : Vector3d::Zero;
    const double axial = delta.Dot(axis);
    const double bend = (delta - axial * axis).Length();
    const auto relative = tcp.Rot() * stem.start.Rot().Inverse();
    const double angle = active ? 2. * std::acos(std::clamp(std::abs(relative.W()), 0., 1.)) : 0.;
    const auto wrench = stem.joint->GetForceTorque(0);
    const double f = wrench.body2Force.Length(), tau = wrench.body2Torque.Length();
    if (!std::isfinite(f) || !std::isfinite(tau) || !std::isfinite(angle) || !delta.IsFinite()) {
      stem.first_pair = stem.load_started = -1.;
      return;
    }
    const bool loading = active && (grip_stiffness_ == 0. || stem.gripping) && now - stem.first_pair >= kPairDwell &&
                         (-axial >= limits_[0] || bend >= limits_[1] || angle >= limits_[2]) &&
                         (f >= limits_[3] || tau >= limits_[4]);
    if (!loading) {
      stem.load_started = -1.;
    } else if (stem.load_started < 0.) {
      stem.load_started = now;
    }
    const double loaded = loading ? now - stem.load_started : 0.;
    if (loading && loaded >= limits_[5]) {
      if (contact_custody_ && stem.gripping) {
        SetContactAnchor(stem, tcp, now);
      }
      stem.joint->Detach();
      if (!tree_->RemoveJoint(stem.joint_name)) {
        throw std::runtime_error("ODE stem detached but its joint could not be removed");
      }
      stem.joint.reset();
      stem.fruit->SetGravityMode(true);
      stem.broken = true;
      Evidence("break", stem, now, left, right, -axial, bend, angle, f, tau, loaded);
      return;
    }
    if ((left || right) && now - stem.last_row >= .020) {
      stem.last_row = now;
      Evidence("contact", stem, now, left, right, -axial, bend, angle, f, tau, loaded);
    }
  }

  void Update() {
    if (!contacts_) {
      Initialize();
    }
    const double now = world_->SimTime().Double();
    if (now <= last_tick_) {
      return;
    }
    last_tick_ = now;
    for (unsigned i = 0; i < contacts_->GetContactCount(); ++i) {
      const auto* entry = contacts_->GetContact(i);
      if (entry && entry->count > 0) {
        const double stamp = entry->time.Double();
        if (stamp <= now && now - stamp <= kContactGrace) {
          Vector3d point = Vector3d::Zero;
          for (int j = 0; j < entry->count; ++j) {
            point += entry->positions[j];
          }
          point /= static_cast<double>(entry->count);
          Touch(entry->collision1, entry->collision2, stamp, point);
          Touch(entry->collision2, entry->collision1, stamp, point);
        }
      }
    }
    const auto tcp = Tcp();
    for (auto& stem : stems_) {
      Evaluate(stem, tcp, now);
    }
  }

  static constexpr double kContactGrace = .016;
  static constexpr double kPairDwell = .040;
  static constexpr double kGripForceLimit = 6.;
  WorldPtr world_;
  ModelPtr tree_;
  LinkPtr shell_;
  std::array<LinkPtr, 2> fingers_;
  gazebo::physics::ContactManager* contacts_{nullptr};
  gazebo::event::ConnectionPtr step_, apply_;
  std::array<double, 6> limits_{};
  double grip_stiffness_{0.};
  double tcp_z_m_{.071};
  bool contact_custody_{false};
  std::vector<std::string> names_;
  std::vector<Stem> stems_;
  std::unordered_map<const Collision*, std::size_t> registry_;
  std::ofstream trace_;
  double last_tick_{-1.};
};

GZ_REGISTER_WORLD_PLUGIN(BreakableStems)
}  // namespace
