#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/transport/transport.hh>

namespace gazebo
{
class FuxiFieldSpray final : public ModelPlugin
{
public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    model_ = model;
    min_x_ = sdf->Get<double>("min_x");
    max_x_ = sdf->Get<double>("max_x");
    min_y_ = sdf->Get<double>("min_y");
    max_y_ = sdf->Get<double>("max_y");
    if (!std::isfinite(min_x_) || !std::isfinite(max_x_) ||
      !std::isfinite(min_y_) || !std::isfinite(max_y_) ||
      min_x_ >= max_x_ || min_y_ >= max_y_)
    {
      throw std::runtime_error("Invalid Fuxi spray work area");
    }

    if (sdf->HasElement("event_log")) {
      log_.open(sdf->Get<std::string>("event_log"));
      if (!log_) {throw std::runtime_error("Cannot record Fuxi spray transitions");}
      log_ << "sim_time,x,y,speed_mps,spraying\n" << std::flush;
    }
    node_ = transport::NodePtr(new transport::Node());
    node_->Init(model_->GetWorld()->Name());
    publisher_ = node_->Advertise<msgs::Vector3d>("~/hil/work/spray");
    update_ = event::Events::ConnectWorldUpdateBegin(
      [this](const common::UpdateInfo & info) {OnUpdate(info);});
  }

private:
  void OnUpdate(const common::UpdateInfo & info)
  {
    const double now = info.simTime.Double();
    const auto p = model_->WorldPose().Pos();
    const auto velocity = model_->WorldLinearVel();
    const double speed = std::hypot(velocity.X(), velocity.Y());
    // Require a small entry margin, but never hold the output outside the field.
    const double margin = active_ ? 0.0 : 0.10;
    const bool next = p.X() >= min_x_ + margin && p.X() <= max_x_ - margin &&
      p.Y() >= min_y_ + margin && p.Y() <= max_y_ - margin &&
      std::isfinite(speed) && speed >= (active_ ? 0.025 : 0.04);
    if (!initialized_ || next != active_) {
      if (log_) {
        log_ << now << ',' << p.X() << ',' << p.Y() << ',' << speed << ',' << next << '\n'
             << std::flush;
      }
      active_ = next;
      initialized_ = true;
    } else if (now >= last_publish_ && now - last_publish_ < 0.05) {
      return;
    }
    last_publish_ = now;
    msgs::Vector3d spray;
    spray.set_x(active_ ? 0.5 : 0.0);
    spray.set_y(active_ ? 0.375 : 0.0);
    spray.set_z(now);
    publisher_->Publish(spray);
  }

  physics::ModelPtr model_;
  transport::NodePtr node_;
  transport::PublisherPtr publisher_;
  std::ofstream log_;
  double min_x_{0.0}, max_x_{0.0}, min_y_{0.0}, max_y_{0.0};
  double last_publish_{0.0};
  bool initialized_{false}, active_{false};
  event::ConnectionPtr update_;
};
GZ_REGISTER_MODEL_PLUGIN(FuxiFieldSpray)
}  // namespace gazebo
