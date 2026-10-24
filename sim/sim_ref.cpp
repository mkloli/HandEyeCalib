// 检查 refineHandEye 在干净数据上的行为: 初值=真值, 迭代后残差应下降而非上升
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include "HandEyeRefiner.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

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
    // 从真值出发 refine (cauchyParam=0.05 固定小核)
    const auto r1 = hc::refineHandEye(in, true, toC(X), 0.05);
    printf("from truth, c=0.05: rmsRot=%.6f rmsTrans=%.4f outliers=%d nIter=%d\n",
           r1.rmsRotDeg, r1.rmsTransMm, r1.nOutliers, r1.nIter);
    // 大核
    const auto r2 = hc::refineHandEye(in, true, toC(X), 50.0);
    printf("from truth, c=50  : rmsRot=%.6f rmsTrans=%.4f outliers=%d nIter=%d\n",
           r2.rmsRotDeg, r2.rmsTransMm, r2.nOutliers, r2.nIter);
    // 从闭式解出发
    const auto closed = solveHandEye(in, true);
    const auto r3 = hc::refineHandEye(in, true, closed.T, 50.0);
    printf("from closed, c=50 : rmsRot=%.6f rmsTrans=%.4f outliers=%d nIter=%d\n",
           r3.rmsRotDeg, r3.rmsTransMm, r3.nOutliers, r3.nIter);
    return 0;
}
