#define _USE_MATH_DEFINES
#include <hccore/PoseConvert.h>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace hc {

Eigen::Matrix3d rpyToRotation(double a, double b, double c, EulerOrder order, AxisFrame frame)
{
    // 动轴(intrinsic): 按同一轴序依次绕"当前"轴旋转, 等价于矩阵右乘: 如 Intrinsic XYZ = Rx(a)*Ry(b)*Rz(c)。
    // 恒等式: Rx(a)Ry(b)Rz(c) = [Rz(-c)Ry(-b)Rx(-a)]^T, 即 Intrinsic(v) = Extrinsic(-v)^T。
    // (旧实现直接取 Extrinsic(v)^T, 得到的是逆旋转, 对 SCARA 表现为 Rz 符号反转)
    if (frame == AxisFrame::Intrinsic)
        return rpyToRotation(-a, -b, -c, order, AxisFrame::Extrinsic).transpose();

    const auto Rx = [](double t) { Eigen::Matrix3d m; m << 1,0,0, 0,cos(t),-sin(t), 0,sin(t),cos(t); return m; };
    const auto Ry = [](double t) { Eigen::Matrix3d m; m << cos(t),0,sin(t), 0,1,0, -sin(t),0,cos(t); return m; };
    const auto Rz = [](double t) { Eigen::Matrix3d m; m << cos(t),-sin(t),0, sin(t),cos(t),0, 0,0,1; return m; };
    Eigen::Matrix3d R;
    switch (order) {
    case EulerOrder::XYZ: R = Rz(c) * Ry(b) * Rx(a); break;   // 绕X转a、再绕Y转b、再绕Z转c (extrinsic 静轴)
    case EulerOrder::ZYX: R = Rx(c) * Ry(b) * Rz(a); break;
    case EulerOrder::ZXZ: R = Rz(c) * Rx(b) * Rz(a); break;
    }
    return R;
}

Eigen::Vector3d rotationToRpy(const Eigen::Matrix3d& R, EulerOrder order, AxisFrame frame)
{
    // 与 rpyToRotation 互逆: R = Extrinsic(-v)^T  =>  v = -rpy_ext(R^T)
    if (frame == AxisFrame::Intrinsic)
        return -rotationToRpy(Eigen::Matrix3d(R.transpose()), order, AxisFrame::Extrinsic);
    Eigen::Vector3d r(0, 0, 0);
    if (order == EulerOrder::XYZ) {
        // R = Rz(c)*Ry(b)*Rx(a): 直接元素
        // R = | cb*ca,  -sb*sa*ca + cb*sa... 用标准公式:
        const double sb = -R(2, 0);
        if (fabs(fabs(sb) - 1.0) < 1e-9) { // 万向锁
            r(0) = atan2(-R(1, 2), R(1, 1)); r(1) = asin(sb); r(2) = 0;
        } else {
            r(0) = atan2(R(2, 1), R(2, 2));
            r(1) = asin(sb);
            r(2) = atan2(R(1, 0), R(0, 0));
        }
    } else if (order == EulerOrder::ZYX) {
        // rpyToRotation ZYX 分支: R = Rx(c)*Ry(b)*Rz(a)
        // b = asin(R(0,2)), a = atan2(-R(0,1), R(0,0)), c = atan2(-R(1,2), R(2,2))
        const double sb = R(0, 2);
        if (fabs(fabs(sb) - 1.0) < 1e-9) {
            r(0) = atan2(-R(1, 0), R(1, 1)); r(1) = asin(sb); r(2) = 0;
        } else {
            r(0) = atan2(-R(0, 1), R(0, 0));
            r(1) = asin(sb);
            r(2) = atan2(-R(1, 2), R(2, 2));
        }
    } else { // ZXZ: R = Rz(c)*Rx(b)*Rz(a)
        // 标准公式(数值验证): b=acos(R(2,2)), a=atan2(R(2,0),R(2,1)), c=atan2(R(0,2),-R(1,2))
        r(1) = acos(std::min(1.0, std::max(-1.0, R(2, 2))));
        const double s = sin(r(1));
        if (fabs(s) < 1e-9) { r(0) = atan2(-R(0, 1), R(0, 0)); r(2) = 0; }
        else {
            r(0) = atan2(R(2, 0), R(2, 1));
            r(2) = atan2(R(0, 2), -R(1, 2));
        }
    }
    return r;
}

Eigen::Quaterniond matrixToQuat(const Eigen::Matrix4d& T)
{
    Eigen::Quaterniond q(T.block<3, 3>(0, 0));
    if (q.w() < 0) q.coeffs() *= -1; // 统一 q/-q
    return q;
}

Eigen::Matrix4d poseToMatrix(const std::vector<double>& v, const PoseFormat& fmt, double unitScale)
{
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    const double k = fmt.type == PoseFormat::Type::RpyDeg ? M_PI / 180.0 : 1.0;
    switch (fmt.type) {
    case PoseFormat::Type::RpyDeg:
    case PoseFormat::Type::RpyRad: {
        if (v.size() != 6) throw std::invalid_argument("RPY 需要 6 个数");
        T.block<3, 3>(0, 0) = rpyToRotation(v[3] * k, v[4] * k, v[5] * k, fmt.order, fmt.frame);
        T(0, 3) = v[0] * unitScale; T(1, 3) = v[1] * unitScale; T(2, 3) = v[2] * unitScale;
        break;
    }
    case PoseFormat::Type::Quat: {
        if (v.size() != 7) throw std::invalid_argument("四元数需要 7 个数");
        double qw, qx, qy, qz;
        if (fmt.quatWFirst) { qw = v[3]; qx = v[4]; qy = v[5]; qz = v[6]; }
        else                { qx = v[3]; qy = v[4]; qz = v[5]; qw = v[6]; }
        Eigen::Quaterniond q(qw, qx, qy, qz);
        q.normalize();
        T.block<3, 3>(0, 0) = q.toRotationMatrix();
        T(0, 3) = v[0] * unitScale; T(1, 3) = v[1] * unitScale; T(2, 3) = v[2] * unitScale;
        break;
    }
    case PoseFormat::Type::Matrix: {
        if (v.size() != 12) throw std::invalid_argument("矩阵需要 12 个数(每行前3列)");
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                T(r, c) = v[r * 4 + c] * (c == 3 ? unitScale : 1.0);
        Eigen::Quaterniond q(T.block<3, 3>(0, 0));
        T.block<3, 3>(0, 0) = q.normalized().toRotationMatrix(); // 正交化
        break;
    }
    }
    return T;
}

std::vector<double> matrixToPose(const Eigen::Matrix4d& T, const PoseFormat& fmt, double unitScale)
{
    std::vector<double> v;
    const double x = T(0, 3) * unitScale, y = T(1, 3) * unitScale, z = T(2, 3) * unitScale;
    if (fmt.type == PoseFormat::Type::Quat) {
        Eigen::Quaterniond q = matrixToQuat(T);
        if (fmt.quatWFirst) v = { x, y, z, q.w(), q.x(), q.y(), q.z() };
        else                v = { x, y, z, q.x(), q.y(), q.z(), q.w() };
    } else if (fmt.type == PoseFormat::Type::Matrix) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                v.push_back(T(r, c) * (c == 3 ? unitScale : 1.0));
    } else {
        const double k = fmt.type == PoseFormat::Type::RpyDeg ? 180.0 / M_PI : 1.0;
        Eigen::Vector3d r = rotationToRpy(T.block<3, 3>(0, 0), fmt.order, fmt.frame);
        v = { x, y, z, r(0) * k, r(1) * k, r(2) * k };
    }
    return v;
}

std::string matrixToString(const Eigen::Matrix4d& T, int precision)
{
    std::ostringstream os;
    os.precision(precision);
    os << std::fixed;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) os << (c ? " " : "") << T(r, c);
        os << "\n";
    }
    return os.str();
}

} // namespace hc
