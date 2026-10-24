// 逐步打印 Horaud GN 的残差范数, 看是否雅可比或残差本身有误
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
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.1, 0.1);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
    const Eigen::Matrix4d Z = Eigen::Matrix4d::Identity();

    std::vector<Eigen::Matrix4d> A, B;
    Eigen::Matrix4d Gprev, Cprev;
    bool first = true;
    for (int i = 0; i < 10; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse() * Z;
        if (!first) { A.push_back(Gprev.inverse() * G); B.push_back(Cprev * C.inverse()); }
        Gprev = G; Cprev = C; first = false;
    }

    const int nA = (int)A.size();
    auto residual = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, Eigen::VectorXd& r) {
        r.setZero();
        for (int i = 0; i < nA; ++i) {
            const Eigen::Matrix3d Ra = A[i].topLeftCorner<3, 3>();
            const Eigen::Matrix3d Rb = B[i].topLeftCorner<3, 3>();
            const Eigen::Vector3d tb = B[i].block<3, 1>(0, 3);
            const Eigen::Matrix3d dRot = Ra * R - R * Rb;
            for (int rr = 0; rr < 3; ++rr)
                for (int cc = 0; cc < 3; ++cc)
                    r(i * 12 + rr * 3 + cc) = dRot(rr, cc);
            r.segment<3>(i * 12 + 9) = (Ra - Eigen::Matrix3d::Identity()) * t + R * tb - t;
        }
    };

    // 从真值出发打印前几步
    Eigen::Matrix3d R = X.topLeftCorner<3, 3>();
    Eigen::Vector3d t = X.block<3, 1>(0, 3);
    Eigen::VectorXd r(nA * 12);
    residual(R, t, r);
    printf("truth |r| = %.6e (expect 0)\n", r.norm());
    // 打印残差分量
    for (int i = 0; i < 12 && i < r.size(); ++i) printf("  r[%d]=%.6e\n", i, r(i));
    return 0;
}
