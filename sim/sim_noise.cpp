// 加噪 + 眼在手外 验证
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

static Eigen::Matrix4d toE(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}
static cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}

int main()
{
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);
    std::normal_distribution<double> nPoseR(0, 0.0005); // 位姿旋转噪声 ~0.03deg
    std::normal_distribution<double> nPoseT(0, 0.0001); // 位姿平移噪声 0.1mm
    std::normal_distribution<double> nCamR(0, 0.0002);  // 板位姿旋转噪声 ~0.01deg
    std::normal_distribution<double> nCamT(0, 0.0002);  // 板位姿平移噪声 0.2mm

    auto addNoise = [](Eigen::Matrix4d& T, std::mt19937& g,
                       std::normal_distribution<double>& nr, std::normal_distribution<double>& nt) {
        Eigen::Vector3d w(nr(g), nr(g), nr(g));
        const double an = w.norm();
        if (an > 1e-15)
            T.topLeftCorner<3, 3>() =
                Eigen::AngleAxisd(an, w / an).toRotationMatrix() * T.topLeftCorner<3, 3>();
        T.block<3, 1>(0, 3) += Eigen::Vector3d(nt(g), nt(g), nt(g));
    };

    printf("== 眼在手上 + 噪声 ==\n");
    for (int trial = 0; trial < 5; ++trial) {
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
        X.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX())).toRotationMatrix();
        X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
        HandEyeInput in;
        for (int i = 0; i < 15; ++i) {
            Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
            G.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
            Eigen::Matrix4d C = (G * X).inverse();
            addNoise(G, rng, nPoseR, nPoseT);
            addNoise(C, rng, nCamR, nCamT);
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        const auto rep = solveHandEye(in, true);
        const Eigen::Matrix4d Xe = toE(rep.T);
        const double dR = std::acos(std::min(1.0, std::max(-1.0,
            (Xe.topLeftCorner<3, 3>().transpose() * X.topLeftCorner<3, 3>()).trace() / 2 - 1 - 1e-15))) * 180 / M_PI;
        printf("trial %d: dRot=%.4f deg dTrans=%.3f mm spread=%.4f/%.3f\n",
               trial, dR, (Xe.block<3, 1>(0, 3) - X.block<3, 1>(0, 3)).norm() * 1000,
               rep.spreadRotDeg, rep.spreadTransMm);
    }

    printf("== 眼在手外 (板固定, 相机固定看末端板) ==\n");
    // EtH: X = cam->base 常量; G_i = base->flange; 板装法兰上: base->board_i = G_i * Xboard
    // cam->board_i = X^-1 * base->board_i = X^-1 * G_i * Xb, 其中 Xb = cam->?  用仿真: C_i = Xc * G_i * Xb
    for (int trial = 0; trial < 5; ++trial) {
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity(); // cam->base
        X.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitX())).toRotationMatrix();
        X.block<3, 1>(0, 3) = Eigen::Vector3d(0.6, 0.1, 0.7);
        Eigen::Matrix4d Xb = Eigen::Matrix4d::Identity(); // flange->board
        Xb.block<3, 1>(0, 3) = Eigen::Vector3d(0.02, 0.03, 0.15);
        HandEyeInput in;
        for (int i = 0; i < 15; ++i) {
            Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
            G.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
            // cam->board = X^-1 * G * Xb
            Eigen::Matrix4d C = X.inverse() * G * Xb;
            addNoise(G, rng, nPoseR, nPoseT);
            addNoise(C, rng, nCamR, nCamT);
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        const auto rep = solveHandEye(in, false);
        const Eigen::Matrix4d Xe = toE(rep.T);
        const double dR = std::acos(std::min(1.0, std::max(-1.0,
            (Xe.topLeftCorner<3, 3>().transpose() * X.topLeftCorner<3, 3>()).trace() / 2 - 1 - 1e-15))) * 180 / M_PI;
        printf("trial %d: dRot=%.4f deg dTrans=%.3f mm\n",
               trial, dR, (Xe.block<3, 1>(0, 3) - X.block<3, 1>(0, 3)).norm() * 1000);
    }
    return 0;
}
