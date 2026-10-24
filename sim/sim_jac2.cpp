// 检查解析导数 vs 数值导数: 用中心差分更准; 同时检查 GN 大残差时的正确步向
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
    Eigen::Matrix4d A = Eigen::Matrix4d::Identity(), B = Eigen::Matrix4d::Identity();
    A.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()) *
                               Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY())).toRotationMatrix();
    A.block<3, 1>(0, 3) = Eigen::Vector3d(0.01, -0.02, 0.03);
    B.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(-0.25, Eigen::Vector3d::UnitY())).toRotationMatrix();
    B.block<3, 1>(0, 3) = Eigen::Vector3d(0.02, 0.01, -0.02);

    auto f = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, Eigen::VectorXd& r) {
        Eigen::Matrix3d E = A.topLeftCorner<3, 3>() * R - R * B.topLeftCorner<3, 3>();
        r.resize(6);
        r.segment<3>(0) = Eigen::Vector3d((E(2, 1) - E(1, 2)) / 2, (E(0, 2) - E(2, 0)) / 2, (E(1, 0) - E(0, 1)) / 2) * 180.0 / M_PI;
        r.segment<3>(3) = ((A.topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity()) * t
                           - R * B.block<3, 1>(0, 3) + A.block<3, 1>(0, 3)) * 1000.0;
    };
    Eigen::Matrix3d R = (Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()) *
                         Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitY()) *
                         Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::Vector3d t(0.06, -0.05, 0.10);

    Eigen::VectorXd r;
    f(R, t, r);
    // 中心差分
    Eigen::MatrixXd J(6, 6);
    const double eps = 1e-6;
    for (int k = 0; k < 6; ++k) {
        Eigen::Matrix3d Rp = R, Rm = R;
        Eigen::Vector3d tp = t, tm = t;
        if (k < 3) {
            const Eigen::Vector3d w = Eigen::Vector3d::Unit(k) * eps;
            Rp = (Eigen::Matrix3d::Identity() + skew(w)) * R;
            Rm = (Eigen::Matrix3d::Identity() - skew(w)) * R;
        } else {
            tp[k - 3] += eps;
            tm[k - 3] -= eps;
        }
        Eigen::VectorXd rp, rm;
        f(Rp, tp, rp);
        f(Rm, tm, rm);
        J.col(k) = (rp - rm) / (2 * eps);
    }
    // 多步 GN 迭代(中心差分雅可比)看是否收敛到解
    for (int it = 0; it < 20; ++it) {
        f(R, t, r);
        printf("it=%2d cost=%.6f\n", it, r.dot(r));
        for (int k = 0; k < 6; ++k) {
            Eigen::Matrix3d Rp = R, Rm = R;
            Eigen::Vector3d tp = t, tm = t;
            if (k < 3) {
                const Eigen::Vector3d w = Eigen::Vector3d::Unit(k) * eps;
                Rp = (Eigen::Matrix3d::Identity() + skew(w)) * R;
                Rm = (Eigen::Matrix3d::Identity() - skew(w)) * R;
            } else {
                tp[k - 3] += eps;
                tm[k - 3] -= eps;
            }
            Eigen::VectorXd rp, rm;
            f(Rp, tp, rp);
            f(Rm, tm, rm);
            J.col(k) = (rp - rm) / (2 * eps);
        }
        Eigen::Matrix<double, 6, 1> dx = (J.transpose() * J).ldlt().solve(-J.transpose() * r);
        t = t + dx.head<3>();
        const double wn = dx.tail<3>().norm();
        if (wn > 1e-15)
            R = Eigen::AngleAxisd(wn, dx.tail<3>().normalized()).toRotationMatrix() * R;
        if (dx.norm() < 1e-10) break;
    }
    return 0;
}
