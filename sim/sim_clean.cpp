// 平差精度验证: 无粗差时 refine 是否提升/保持精度
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include "HandEyeRefiner.h"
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
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);
    std::normal_distribution<double> nR(0, 0.0003), nT(0, 0.0001);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    for (int trial = 0; trial < 5; ++trial) {
        HandEyeInput in;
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
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        const auto closed = solveHandEye(in, true);
        const auto ref = hc::refineHandEye(in, true, closed.T, 0.0);
        auto errOf = [&](const cv::Matx44d& T, double* dR, double* dT) {
            Eigen::Matrix4d Xe = toE(T);
            *dR = std::acos(std::min(1.0, std::max(-1.0,
                ((Xe.topLeftCorner<3, 3>().transpose() * X.topLeftCorner<3, 3>()).trace() - 1.0) / 2.0))) * 180 / M_PI;
            *dT = (Xe.block<3, 1>(0, 3) - X.block<3, 1>(0, 3)).norm() * 1000;
        };
        double r1, t1, r2, t2;
        errOf(closed.T, &r1, &t1);
        errOf(ref.T, &r2, &t2);
        printf("trial %d: closed %.5f deg/%.4f mm -> refine %.5f deg/%.4f mm (rms %.6f/%.4f, outliers %d)\n",
               trial, r1, t1, r2, t2, ref.rmsRotDeg, ref.rmsTransMm, ref.nOutliers);
    }
    return 0;
}
