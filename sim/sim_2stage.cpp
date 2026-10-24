// 用 Log 残差 + 平移旋转分离线性解: 已知 R(旋转), 平移是线性最小二乘
// 两阶段: 1) 只解旋转(Log 残差 GN) 2) 线性解平移 3) 联合微调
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
    Eigen::Matrix4d Xs = Eigen::Matrix4d::Identity();
    Xs.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xs.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
    const int nP = 3;
    std::vector<Eigen::Matrix4d> A(nP), B(nP);
    for (int i = 0; i < nP; ++i) {
        A[i] = Eigen::Matrix4d::Identity();
        A[i].topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4 - i * 0.1, Eigen::Vector3d::UnitX()) *
                                      Eigen::AngleAxisd(-0.3 + i * 0.2, Eigen::Vector3d::UnitY()) *
                                      Eigen::AngleAxisd(0.2 + i * 0.15, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        A[i].block<3, 1>(0, 3) = Eigen::Vector3d(0.01 + i * 0.01, -0.02, 0.03 + i * 0.005);
        B[i] = Xs.inverse() * A[i] * Xs;
    }
    // 阶段1: 只解旋转, 残差 = Log(Rb^T R^T Ra R) (deg), 3维/对
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    for (int it = 0; it < 40; ++it) {
        Eigen::VectorXd r(nP * 3);
        r.setZero();
        for (int i = 0; i < nP; ++i) {
            Eigen::Matrix3d E = B[i].topLeftCorner<3, 3>().transpose() * R.transpose() * A[i].topLeftCorner<3, 3>() * R;
            Eigen::AngleAxisd aa(E);
            r.segment<3>(i * 3) = aa.angle() * aa.axis() * 180.0 / M_PI;
        }
        printf("rot it=%2d cost=%.8f\n", it, r.dot(r));
        Eigen::MatrixXd J(nP * 3, 3);
        const double eps = 1e-7;
        for (int k = 0; k < 3; ++k) {
            Eigen::Vector3d w = Eigen::Vector3d::Unit(k) * eps;
            Eigen::Matrix3d Rp = (Eigen::Matrix3d::Identity() + skew(w)) * R;
            Eigen::Matrix3d Rm = (Eigen::Matrix3d::Identity() - skew(w)) * R;
            for (int i = 0; i < nP; ++i) {
                Eigen::Matrix3d Ep = B[i].topLeftCorner<3, 3>().transpose() * Rp.transpose() * A[i].topLeftCorner<3, 3>() * Rp;
                Eigen::Matrix3d Em = B[i].topLeftCorner<3, 3>().transpose() * Rm.transpose() * A[i].topLeftCorner<3, 3>() * Rm;
                Eigen::AngleAxisd ap(Ep), am(Em);
                r.segment<3>(i * 3) = ap.angle() * ap.axis() * 180.0 / M_PI; // 临时覆盖
                // 中心差分
                Eigen::Vector3d vp = ap.angle() * ap.axis() * 180.0 / M_PI;
                Eigen::Vector3d vm = am.angle() * am.axis() * 180.0 / M_PI;
                J.middleRows<3>(i * 3).col(k) = (vp - vm) / (2 * eps);
            }
            // 恢复 r
            for (int i = 0; i < nP; ++i) {
                Eigen::Matrix3d E = B[i].topLeftCorner<3, 3>().transpose() * R.transpose() * A[i].topLeftCorner<3, 3>() * R;
                Eigen::AngleAxisd aa(E);
                r.segment<3>(i * 3) = aa.angle() * aa.axis() * 180.0 / M_PI;
            }
        }
        Eigen::Vector3d dx = (J.transpose() * J).ldlt().solve(-(J.transpose() * r));
        const double wn = dx.norm();
        if (wn > 1e-15)
            R = Eigen::AngleAxisd(wn, dx.normalized()).toRotationMatrix() * R;
        if (wn < 1e-12) break;
    }
    // 阶段2: 线性解平移: 每对 (Ra - I) t = R tb - a
    Eigen::MatrixXd M(nP * 3, 3);
    Eigen::VectorXd b(nP * 3);
    for (int i = 0; i < nP; ++i) {
        M.middleRows<3>(i * 3) = A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity();
        b.segment<3>(i * 3) = R * B[i].block<3, 1>(0, 3) - A[i].block<3, 1>(0, 3);
    }
    Eigen::Vector3d t = M.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() = R;
    X.block<3, 1>(0, 3) = t;
    printf("final: dR=%.6f deg dT=%.4f mm\n",
           std::acos(std::min(1.0, std::max(-1.0, ((R.transpose() * Xs.topLeftCorner<3, 3>()).trace() - 1) / 2))) * 180 / M_PI,
           (t - Xs.block<3, 1>(0, 3)).norm() * 1000);
    return 0;
}
