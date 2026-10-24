// Pn->Rx: Rodrigues with theta,Pn vs 真值
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

int main()
{
    Eigen::Matrix3d R =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::AngleAxisd aa(R);
    // Pn = 2 sin(θ/2) axis
    Eigen::Vector3d Pn = 2 * std::sin(aa.angle() / 2) * aa.axis();
    const double theta = 2 * std::asin(std::min(1.0, 0.5 * Pn.norm()));
    Eigen::Matrix3d K = skew(Pn.normalized());
    Eigen::Matrix3d Rx = Eigen::Matrix3d::Identity() + std::sin(theta) * K + (1 - std::cos(theta)) * (K * K);
    printf("|Rx - R| = %.6e\n", (Rx - R).norm());
    return 0;
}
