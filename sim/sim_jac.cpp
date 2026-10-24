// 检查 makeResidual 的数值导数一致性: 解析导数 vs 数值导数
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

int main()
{
    // 单对增量: A=[Ra|a], B=[Rb|b]
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);

    Eigen::Matrix4d A = Eigen::Matrix4d::Identity(), B = Eigen::Matrix4d::Identity();
    A.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()) *
                               Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY())).toRotationMatrix();
    A.block<3, 1>(0, 3) = Eigen::Vector3d(0.01, -0.02, 0.03);
    B.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(-0.25, Eigen::Vector3d::UnitY())).toRotationMatrix();
    B.block<3, 1>(0, 3) = Eigen::Vector3d(0.02, 0.01, -0.02);

    // 残差 f(X): rot part = vec(Ra R - R Rb)*180/pi, tr = (Ra - I)t - R tb + a (mm)
    auto f = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, Eigen::VectorXd& r) {
        Eigen::Matrix3d E = A.topLeftCorner<3, 3>() * R - R * B.topLeftCorner<3, 3>();
        r.resize(6);
        r.segment<3>(0) = Eigen::Vector3d((E(2, 1) - E(1, 2)) / 2, (E(0, 2) - E(2, 0)) / 2, (E(1, 0) - E(0, 1)) / 2) * 180.0 / M_PI;
        r.segment<3>(3) = ((A.topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity()) * t
                           - R * B.block<3, 1>(0, 3) + A.block<3, 1>(0, 3)) * 1000.0;
    };
    // 用一个明显不是解的 X
    Eigen::Matrix3d R = (Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()) *
                         Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitY()) *
                         Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::Vector3d t(0.06, -0.05, 0.10);

    Eigen::VectorXd r;
    f(R, t, r);
    printf("r = [%f %f %f | %f %f %f]\n", r(0), r(1), r(2), r(3), r(4), r(5));

    // 数值雅可比
    Eigen::MatrixXd J(6, 6);
    const double eps = 1e-6;
    for (int k = 0; k < 6; ++k) {
        Eigen::Matrix3d R2 = R;
        Eigen::Vector3d t2 = t;
        if (k < 3) R2 = (Eigen::Matrix3d::Identity() + skew(Eigen::Vector3d::Unit(k) * eps)) * R;
        else t2[k - 3] += eps;
        Eigen::VectorXd r2;
        f(R2, t2, r2);
        J.col(k) = (r2 - r) / eps;
    }
    printf("J =\n");
    for (int i = 0; i < 6; ++i)
        printf("  %12.3f %12.3f %12.3f | %12.3f %12.3f %12.3f\n",
               J(i, 0), J(i, 1), J(i, 2), J(i, 3), J(i, 4), J(i, 5));

    // 一步 GN + 线搜索
    Eigen::Matrix<double, 6, 1> dx = (J.transpose() * J).ldlt().solve(-J.transpose() * r);
    double best = 1.0, bestC = (r.dot(r));
    for (double s : { 1.0, 0.5, 0.25, 0.125 }) {
        Eigen::Vector3d t2 = t + dx.head<3>() * s;
        const double wn = dx.tail<3>().norm() * s;
        Eigen::Matrix3d R2 = R;
        if (wn > 1e-15) R2 = Eigen::AngleAxisd(wn, dx.tail<3>() / dx.tail<3>().norm()).toRotationMatrix() * R;
        Eigen::VectorXd r2;
        f(R2, t2, r2);
        const double c2 = r2.dot(r2);
        printf("  step %.4f: |r2|=%.6f (cand cost %.6f vs %.6f)\n", s, r2.norm(), c2, bestC);
        if (c2 < bestC) { bestC = c2; best = s; }
    }
    printf("best step = %f\n", best);
    return 0;
}
