// 手眼求解精度仿真验证: 随机真值 X + N 站位, 合成 A/B 对, 检查解误差
// 编译: cl /std:c++17 /EHsc /I D:\lmk\software\eigen3 /I ../core sim_handeye.cpp ..\core\HandEyeSolvers.cpp
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

static cv::Matx44d toCv(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            m(r, c) = e(r, c);
    return m;
}
static Eigen::Matrix4d toE(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            e(r, c) = m(r, c);
    return e;
}

int main()
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15), noiseRot(0, 0), noiseTr(-0, 0);

    for (int trial = 0; trial < 5; ++trial) {
        // 真值手眼 X (平移 ~100mm)
        Eigen::Matrix4d Xtrue = Eigen::Matrix4d::Identity();
        Xtrue.topLeftCorner<3, 3>() =
            Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Xtrue.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng), tr(rng), tr(rng) + 0.3);

        HandEyeInput in;
        const int N = 12;
        Eigen::Matrix4d Bprev = Eigen::Matrix4d::Identity(); // base->board 固定(眼在手上): B_i = T_bc_i
        for (int i = 0; i < N; ++i) {
            // 随机机器人位姿 T_g2b_i
            Eigen::Matrix4d Tgb = Eigen::Matrix4d::Identity();
            Tgb.topLeftCorner<3, 3>() =
                Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            Tgb.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
            // 相机系看板: T_cb_i = (T_gb_i * X)^-1 * T_base_board (板固定于外部)
            const Eigen::Matrix4d Tbw = Eigen::Matrix4d::Identity();
            Eigen::Matrix4d Tcb = (Tgb * Xtrue).inverse() * Tbw;
            in.gripper2base.push_back(toCv(Tgb));
            in.target2cam.push_back(toCv(Tcb));
        }
        const auto rep = solveHandEye(in, true);
        if (!rep.ok) { printf("trial %d FAIL: %s\n", trial, rep.error.c_str()); return 1; }
        const Eigen::Matrix4d Xest = toE(rep.T);
        const double dR = std::acos(std::min(1.0, std::max(-1.0,
            (Xest.topLeftCorner<3, 3>().transpose() * Xtrue.topLeftCorner<3, 3>()).trace() / 2 - 1 - 1e-15)));
        const double dt = (Xest.block<3, 1>(0, 3) - Xtrue.block<3, 1>(0, 3)).norm();
        printf("trial %d: dRot=%.5f deg  dTrans=%.4f mm  spread=%.4f deg/%.3f mm  rms=%.4f deg/%.3f mm\n",
               trial, dR * 180 / M_PI, dt * 1000, rep.spreadRotDeg, rep.spreadTransMm,
               rep.rmsRotDeg, rep.rmsTransMm);
    }
    printf("done\n");
    return 0;
}
