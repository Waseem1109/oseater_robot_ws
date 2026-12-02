// C++ version of oseater_perception/lidar_node.py: same node name, topics and parameters.
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "vision_msgs/msg/detection3_d_array.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

#include "oseater_perception_cpp/clustering.hpp"

using sensor_msgs::msg::PointCloud2;
using vision_msgs::msg::Detection3DArray;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

class LidarDetector : public rclcpp::Node
{
public:
  LidarDetector()
  : Node("lidar_detector")
  {
    p_.sensor_height = declare_parameter("sensor_height", p_.sensor_height);
    p_.max_range = declare_parameter("max_range", p_.max_range);
    p_.half_fov_deg = declare_parameter("half_fov_deg", p_.half_fov_deg);
    p_.radius = declare_parameter("cluster_radius", p_.radius);
    p_.min_points = declare_parameter("min_points", p_.min_points);
    if (p_.radius <= 0.0) {throw std::invalid_argument("cluster_radius must be positive");}

    // newest cloud only; set reliable_input false for a best-effort driver
    rclcpp::QoS qos(1);
    if (!declare_parameter("reliable_input", true)) {qos.best_effort();}

    pub_ = create_publisher<Detection3DArray>("/perception/lidar/candidates", 10);
    marker_pub_ = create_publisher<MarkerArray>("/perception/lidar/markers", 10);
    cloud_pub_ = create_publisher<PointCloud2>(
      "/perception/lidar/obstacle_points", rclcpp::SensorDataQoS());
    sub_ = create_subscription<PointCloud2>(
      "/lidar_points", qos,
      [this](PointCloud2::ConstSharedPtr msg) {on_cloud(*msg);});
  }

private:
  void on_cloud(const PointCloud2 & msg)
  {
    std::vector<oseater::Point3> kept;
    sensor_msgs::PointCloud2ConstIterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
    for (; x != x.end(); ++x, ++y, ++z) {
      const oseater::Point3 point{*x, *y, *z};
      if (oseater::keep_point(point, p_)) {kept.push_back(point);}
    }
    const auto found = oseater::person_candidates(kept, p_);

    Detection3DArray out;
    out.header = msg.header;
    MarkerArray markers;
    Marker clear;
    clear.header = msg.header;
    clear.action = Marker::DELETEALL;
    markers.markers.push_back(clear);

    int id = 0;
    for (const auto & c : found) {
      vision_msgs::msg::Detection3D det;
      det.header = msg.header;
      vision_msgs::msg::ObjectHypothesisWithPose hyp;
      hyp.hypothesis.class_id = "candidate";
      hyp.hypothesis.score = 1.0;
      det.bbox.center.position.x = c.centre[0];
      det.bbox.center.position.y = c.centre[1];
      det.bbox.center.position.z = c.centre[2];
      det.bbox.center.orientation.w = 1.0;
      hyp.pose.pose = det.bbox.center;
      det.bbox.size.x = c.size[0];
      det.bbox.size.y = c.size[1];
      det.bbox.size.z = c.size[2];
      det.results.push_back(hyp);
      out.detections.push_back(det);

      Marker m;
      m.header = msg.header;
      m.ns = "candidate";
      m.id = id++;
      m.type = Marker::CUBE;
      m.action = Marker::ADD;
      m.pose.position.x = c.box_centre[0];
      m.pose.position.y = c.box_centre[1];
      m.pose.position.z = c.box_centre[2];
      m.pose.orientation.w = 1.0;
      m.scale.x = std::max(c.size[0], 0.05);
      m.scale.y = std::max(c.size[1], 0.05);
      m.scale.z = std::max(c.size[2], 0.05);
      m.color.r = 1.0f;
      m.color.g = 0.8f;
      m.color.a = 0.25f;
      m.lifetime.nanosec = 600000000u;
      markers.markers.push_back(m);
    }
    pub_->publish(out);
    marker_pub_->publish(markers);

    PointCloud2 cloud;
    cloud.header = msg.header;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(kept.size());
    sensor_msgs::PointCloud2Iterator<float> ox(cloud, "x"), oy(cloud, "y"), oz(cloud, "z");
    for (const auto & k : kept) {
      *ox = k.x; *oy = k.y; *oz = k.z;
      ++ox; ++oy; ++oz;
    }
    cloud.is_dense = true;
    cloud_pub_->publish(cloud);
  }

  oseater::Params p_;
  rclcpp::Publisher<Detection3DArray>::SharedPtr pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LidarDetector>());
  rclcpp::shutdown();
  return 0;
}
