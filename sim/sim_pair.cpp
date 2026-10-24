// scale=1e-4 时逐对检查: 噪声后增量是否仍近似满足 AX=XB
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

int main()
{
    const double scale = 1e-4;
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);
    std::normal_distribution<double> nPoseR(0, 0.0005 * scale);
    std::normal_distribution<double> nPoseT(0, 0.0001 * scale);
    std::normal_distribution<double> nCamR(0, 0.0002 * scale);
    std::normal_distribution<double> nCamT(0, 0.0002 * scale);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    std::vector<Eigen::Matrix4d> Gs, Cs;
    for (int i = 0; i < 15; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse();
        Eigen::Vector3d w1(nPoseR(rng), nPoseR(rng), nPoseR(rng));
        Eigen::Vector3d w2(nCamR(rng), nCamR(rng), nCamR(rng));
        const double a1 = w1.norm(), a2 = w2.norm();
        if (a1 > 1e-15) G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a1, w1 / a1).toRotationMatrix() * G.topLeftCorner<3, 3>();
        if (a2 > 1e-15) C.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a2, w2 / a2).toRotationMatrix() * C.topLeftCorner<3, 3>();
        G.block<3, 1>(0, 3) += Eigen::Vector3d(nPoseT(rng), nPoseT(rng), nPoseT(rng));
        C.block<3, 1>(0, 3) += Eigen::Vector3d(nCamT(rng), nCamT(rng), nCamT(rng));
        Gs.push_back(G);
        Cs.push_back(C);
    }
    for (size_t i = 1; i < Gs.size(); ++i) {
        Eigen::Matrix4d Ai = Gs[i - 1].inverse() * Gs[i];
        Eigen::Matrix4d Bi = Cs[i - 1] * Cs[i].inverse();
        Eigen::Matrix4d E = Ai * X - X * Bi;
        if (i < 6) printf("i=%zu |A X - X B| = %.6e\n", i, E.cwiseAbs().maxCoeff());
    }
    return 0;
}
