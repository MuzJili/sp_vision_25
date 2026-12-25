#include "camera.hpp"

#include <stdexcept>

#include "hikrobot/hikrobot.hpp"
#include "mindvision/mindvision.hpp"
#include "tools/yaml.hpp"

namespace io
{
Camera::Camera(const std::string & config_path, const std::string & section)
{
  auto root = tools::load(config_path);
  YAML::Node yaml = root;

  if(!section.empty()){
    if(!root[section]) throw std::runtime_error("Camera section not found: "+ section);
    yaml = root[section];
  }

  auto camera_name = tools::read<std::string>(yaml, "camera_name");
  auto exposure_ms = tools::read<double>(yaml, "exposure_ms");

  if(yaml["device_name"]) device_name = yaml["device_name"].as<std::string>();
  else if (section == "usb_left") device_name = "left";
  else if (section == "usb_right") device_name = "right";

  if (camera_name == "mindvision") {
    auto gamma = tools::read<double>(yaml, "gamma");
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid");
    camera_ = std::make_unique<MindVision>(exposure_ms, gamma, vid_pid);
  }

  else if (camera_name == "hikrobot") {
    auto gain = tools::read<double>(yaml, "gain");
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid");
    
    std::string camera_serial;
    if (yaml["camera_serial"] && yaml["camera_serial"].IsScalar()){
      camera_serial = yaml["camera_serial"].as<std::string>();
    }
    camera_ = std::make_unique<HikRobot>(exposure_ms, gain, vid_pid, camera_serial);
  }

  else {
    throw std::runtime_error("Unknow camera_name: " + camera_name + "!");
  }
}

void Camera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  camera_->read(img, timestamp);
}

}  // namespace io