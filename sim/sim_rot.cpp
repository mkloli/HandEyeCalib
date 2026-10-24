// 检查 Tsai 旋转正交化公式: Rx 构造是否精确
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <random>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

int main()
{
    // 用真值旋转直接构造 Pn: R -> Pn = 2 sin(theta/2) axis
    Eigen::Matrix3d R =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::AngleAxisd aa(R);
    const Eigen::Vector3d Pn = 2 * std::sin(aa.angle() / 2) * aa.axis();
    const double pn2 = Pn.squaredNorm();
    Eigen::Matrix3d Rx = (1 - pn2 / 2) * Eigen::Matrix3d::Identity() + 0.5 * (skew(Pn) * skew(Pn)
                          + std::sqrt(4 - 2 * pn2) * skew(Pn));
    printf("before ortho: |Rx-R| = %.3e  det=%.6f\n", (Rx - R).norm(), Rx.determinant());
    Eigen::Matrix3d Rx2 = Rx / std::cbrt(Rx.determinant());
    printf("after  ortho: |Rx-R| = %.3e  det=%.6f\n", (Rx2 - R).norm(), Rx2.determinant());
    // 正确的 Rodrigues: R = I + sin θ K + (1-cos θ) K²
    Eigen::Matrix3d K = skew(aa.axis());
    Eigen::Matrix3d R3 = Eigen::Matrix3d::Identity() + std::sin(aa.angle()) * K
                         + (1 - std::cos(aa.angle())) * (K * K);
    printf("rodrigues   : |R3-R| = %.3e\n", (R3 - R).norm());
    return 0;
}
