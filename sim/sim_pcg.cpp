// 检查 Pcg->Pn->Rx 转换链
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

int main()
{
    // Tsai: Pcg = sin(θ/2)·axis = Pn/2
    // 上面输出 Pcg=[0.1411, -0.0815, 0.1641], |Pcg| = 0.2313
    // true Pcg=[0.1375, -0.0794, 0.1598] |true| = 0.2263
    // 方向差多少度?
    Eigen::Vector3d p(0.141088, -0.081499, 0.164055);
    Eigen::Vector3d q(0.137461, -0.079404, 0.159838);
    const double d = std::acos(p.normalized().dot(q.normalized())) * 180.0 / M_PI;
    printf("axis angle diff = %.4f deg, |p|=%f |q|=%f\n", d, p.norm(), q.norm());
    // Tsai 修正: Pn = 2*Pcg/sqrt(1+|Pcg|^2)  <- 这个修正对吗?
    Eigen::Vector3d Pn = 2 * p / std::sqrt(1.0 + p.squaredNorm());
    printf("Pn = [%f %f %f] |Pn|=%f (should be <= 2)\n", Pn(0), Pn(1), Pn(2), Pn.norm());
    // |Pn| = 2 sin(θ/2) <= 2, θ = 2 asin(|Pn|/2)
    const double theta = 2 * std::asin(std::min(1.0, 0.5 * Pn.norm()));
    printf("theta = %.4f deg (true?)\n", theta * 180 / M_PI);
    // 真值 theta
    Eigen::Matrix3d R =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::AngleAxisd aa(R);
    printf("true theta = %.4f deg\n", aa.angle() * 180 / M_PI);
    return 0;
}
