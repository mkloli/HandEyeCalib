// 单步 GN 检查: 干净小噪声数据, 残差/雅可比/一步解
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
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);
    std::normal_distribution<double> nR(0, 0.0003), nT(0, 0.0001);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    std::vector<Eigen::Matrix4d> A, B;
    Eigen::Matrix4d Gprev, Cprev;
    bool first = true;
    for (int i = 0; i < 15; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse();
        Eigen::Vector3d w1(nR(rng), nR(rng), nR(rng));
        const double a1 = w1.norm();
        if (a1 > 1e-15) G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a1, w1 / a1).toRotationMatrix() * G.topLeftCorner<3, 3>();
        G.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
        Eigen::Vector3d w2(nR(rng), nR(rng), nR(rng));
        const double a2 = w2.norm();
        if (a2 > 1e-15) C.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a2, w2 / a2).toRotationMatrix() * C.topLeftCorner<3, 3>();
        C.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
        if (!first) {
            A.push_back(Gprev.inverse() * G);
            B.push_back(Cprev * C.inverse());
        }
        Gprev = G;
        Cprev = C;
        first = false;
    }
    // 打印每对残差范数
    const int n = (int)A.size();
    double maxR = 0, maxT = 0;
    for (int i = 0; i < n; ++i) {
        Eigen::Matrix3d E = A[i].topLeftCorner<3, 3>() * X.topLeftCorner<3, 3>() - X.topLeftCorner<3, 3>() * B[i].topLeftCorner<3, 3>();
        Eigen::Vector3d rot((E(2, 1) - E(1, 2)) / 2, (E(0, 2) - E(2, 0)) / 2, (E(1, 0) - E(0, 1)) / 2);
        Eigen::Vector3d trE = (A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity()) * X.block<3, 1>(0, 3)
                              - X.topLeftCorner<3, 3>() * B[i].block<3, 1>(0, 3) + A[i].block<3, 1>(0, 3);
        maxR = std::max(maxR, rot.norm());
        maxT = std::max(maxT, trE.norm());
    }
    printf("max rot residual = %.6e rad, max trans residual = %.6e m\n", maxR, maxT);
    // 噪声水平: sigma_rot ~ 3e-4 rad(增量里可能加倍), sigma_trans ~ 2e-4 m
    printf("noise scale: rot %.2e rad (0.03deg), trans %.2e m (0.2mm)\n", 0.0003, 0.0002);
    return 0;
}
