#pragma once
#include <hccore/Export.h>
// 位姿格式转换: RPY(deg/rad, 多旋转序)、四元数、4x4齐次矩阵 互转
// 内部统一: 4x4 齐次矩阵, 平移单位米
#include <Eigen/Dense>
#include <string>

namespace hc {

enum class EulerOrder { XYZ, ZYX, ZXZ };   // 应用顺序见 toRotation 的实现约定
enum class AxisFrame { Intrinsic, Extrinsic }; // 动轴/静轴

struct PoseFormat {
    enum class Type { RpyDeg, RpyRad, Quat, Matrix } type = Type::RpyDeg;
    EulerOrder order = EulerOrder::XYZ;
    AxisFrame frame = AxisFrame::Extrinsic;
    bool quatWFirst = true; // true: (qw,qx,qy,qz) false: (qx,qy,qz,qw)
};

HCCORE_API Eigen::Matrix3d rpyToRotation(double a, double b, double c, EulerOrder order, AxisFrame frame);
HCCORE_API Eigen::Vector3d rotationToRpy(const Eigen::Matrix3d& R, EulerOrder order, AxisFrame frame);

// 平移单位: 输入 unitScale=0.001 表示输入为 mm, 1.0 表示 m
HCCORE_API Eigen::Matrix4d poseToMatrix(const std::vector<double>& v, const PoseFormat& fmt, double unitScale);
// 矩阵 -> 7 元 (x,y,z,qw,qx,qy,qz), 平移按 unitScale 缩放输出
HCCORE_API std::vector<double> matrixToPose(const Eigen::Matrix4d& T, const PoseFormat& fmt, double unitScale);

HCCORE_API Eigen::Quaterniond matrixToQuat(const Eigen::Matrix4d& T);
HCCORE_API std::string matrixToString(const Eigen::Matrix4d& T, int precision = 6);

} // namespace hc
