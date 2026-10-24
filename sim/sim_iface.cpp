// 完整 solveHandEye 接口 (含眼在手外对偶) 噪声验证, 排查 sim_sweep 巨大误差根因
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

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
    for (double scale : { 0.0, 1e-4, 1e-2, 1.0 }) {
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

        HandEyeInput in;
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
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        const auto rep = solveHandEye(in, true);
        const Eigen::Matrix4d Xe = toE(rep.T);
        const double cs = (Xe.topLeftCorner<3, 3>().transpose() * X.topLeftCorner<3, 3>()).trace();
        const double dR = std::acos(std::min(1.0, std::max(-1.0, (cs - 1) / 2))) * 180 / M_PI;
        const double dT = (Xe.block<3, 1>(0, 3) - X.block<3, 1>(0, 3)).norm() * 1000;
        printf("scale=%.4f dRot=%.6f deg dTrans=%.4f mm rmsRot=%.6f rmsTrans=%.4f\n",
               scale, dR, dT, rep.rmsRotDeg, rep.rmsTransMm);
    }
    return 0;
}
