// 全连接增量对 vs 链式增量对 精度对比
// 场景A: 6轴常规姿态 (15站, 位姿噪声 σ0.1mm/0.03°)
// 场景B: 4轴 SCARA (只有 Rz 旋转) — 退化构型
// 场景C: 少站位 (6站)
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include "HandEyeRefiner.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

using namespace hc;

static cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}
static Eigen::Matrix4d toE2(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}

struct Case { const char* name; int N; bool scara; };

int main()
{
    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> ang(-35, 35), tr(-0.10, 0.10);
    std::uniform_real_distribution<double> u01(0, 1);
    std::normal_distribution<double> nPoseT(0, 0.0001);   // 0.1mm
    std::normal_distribution<double> nPoseR(0, 0.0005);   // ~0.03deg
    std::normal_distribution<double> nCamR(0, 0.0002);
    std::normal_distribution<double> nCamT(0, 0.0002);

    Eigen::Matrix4d Xt = Eigen::Matrix4d::Identity();
    Xt.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xt.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    Case cases[] = {
        { "6轴 15站 ", 15, false },
        { "4轴SCARA 15站", 15, true },
        { "6轴 6站  ", 6, false },
        { "4轴SCARA 8站", 8, true },
    };

    for (const auto& cs : cases) {
        printf("\n=== %s ===\n", cs.name);
        const int TRIALS = 40;
        double chainedT = 0, allT = 0, chainedR = 0, allR = 0;
        int chainedFail = 0, allFail = 0;
        for (int trial = 0; trial < TRIALS; ++trial) {
            HandEyeInput in;
            for (int i = 0; i < cs.N; ++i) {
                Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
                if (cs.scara) {
                    // SCARA: 只有绕 Z 旋转 + XYZ 平移
                    const double rz = (u01(rng) * 2 - 1) * 60 * M_PI / 180;
                    G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(rz, Eigen::Vector3d::UnitZ()).toRotationMatrix();
                } else {
                    G.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                                               Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                                               Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
                }
                G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
                Eigen::Matrix4d C = (G * Xt).inverse();
                // 位姿噪声
                Eigen::Vector3d w1(nPoseR(rng), nPoseR(rng), nPoseR(rng));
                if (w1.norm() > 1e-15)
                    G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(w1.norm(), w1.normalized()).toRotationMatrix() * G.topLeftCorner<3, 3>();
                G.block<3, 1>(0, 3) += Eigen::Vector3d(nPoseT(rng), nPoseT(rng), nPoseT(rng));
                // 板位姿噪声(相机侧)
                Eigen::Vector3d w2(nCamR(rng), nCamR(rng), nCamR(rng));
                if (w2.norm() > 1e-15)
                    C.topLeftCorner<3, 3>() = Eigen::AngleAxisd(w2.norm(), w2.normalized()).toRotationMatrix() * C.topLeftCorner<3, 3>();
                C.block<3, 1>(0, 3) += Eigen::Vector3d(nCamT(rng), nCamT(rng), nCamT(rng));
                in.gripper2base.push_back(toC(G));
                in.target2cam.push_back(toC(C));
            }
            auto errOf = [&](const cv::Matx44d& T, double* dR, double* dT) {
                Eigen::Matrix4d Xe = toE2(T);
                *dR = std::acos(std::min(1.0, std::max(-1.0,
                    ((Xe.topLeftCorner<3, 3>().transpose() * Xt.topLeftCorner<3, 3>()).trace() - 1) / 2))) * 180 / M_PI;
                *dT = (Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3)).norm() * 1000;
            };
            // 链式
            {
                const auto c = solveHandEye(in, true, false);
                const auto r = refineHandEye(in, true, c.T, 0.0, false);
                if (!c.ok || !r.ok) ++chainedFail;
                double dr, dt;
                errOf(r.ok ? r.T : c.T, &dr, &dt);
                chainedR += dr; chainedT += dt;
            }
            // 全对
            {
                const auto c = solveHandEye(in, true, true);
                const auto r = refineHandEye(in, true, c.T, 0.0, true);
                if (!c.ok || !r.ok) ++allFail;
                double dr, dt;
                errOf(r.ok ? r.T : c.T, &dr, &dt);
                allR += dr; allT += dt;
            }
        }
        printf("  链式:  旋转 %.5f deg  平移 %.4f mm  (失败 %d)\n", chainedR / TRIALS, chainedT / TRIALS, chainedFail);
        printf("  全连接: 旋转 %.5f deg  平移 %.4f mm  (失败 %d)\n", allR / TRIALS, allT / TRIALS, allFail);
        const double imp = (chainedT - allT) / std::max(1e-9, chainedT) * 100;
        printf("  平移改善: %+.1f%%\n", imp);
        fflush(stdout);
    }
    return 0;
}
