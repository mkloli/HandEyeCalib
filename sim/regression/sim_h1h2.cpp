// H1+H2 回归: 锁定旋转模式的粗差剔除 + 位姿-图像错位自检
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

int main()
{
    std::mt19937 rng(4242);
    bool pass = true;

    // ================= H2: 位姿-图像错位自检 =================
    // 6 轴场景: 12 站, 合成正确数据后把位姿整体错开 +1 站, 自检应报 bestDelta=+1
    {
        const int N = 12;
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
        X.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
        X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
        std::uniform_real_distribution<double> ang(-35, 35), tr(-0.10, 0.10);
        std::normal_distribution<double> nT(0, 0.0001), nR(0, 0.0005);
        std::vector<cv::Matx44d> G(N), C(N);
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix4d Ci = Eigen::Matrix4d::Identity();
            Ci.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            Ci.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng), tr(rng), 0.6);
            Eigen::Matrix4d Gi = (X * Ci).inverse();
            Eigen::Matrix4d dR = Eigen::Matrix4d::Identity();
            dR.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(nR(rng), Eigen::Vector3d::UnitZ())).toRotationMatrix();
            G[i] = toC(dR * Gi);
            C[i] = toC(Ci);
        }
        // 正确配对: 不应告警
        HandEyeInput ok;
        ok.gripper2base = G;
        ok.target2cam = C;
        const auto a0 = checkPoseAlignment(ok, true, true);
        printf("[H2] 正确配对: delta=%d rms=%.3f (best %.3f) suspicious=%d\n",
               a0.bestDelta, a0.baseRms, a0.bestRms, (int)a0.suspicious());
        if (a0.suspicious()) { printf("[FAIL] 正确配对被误报警\n"); pass = false; }

        // 错位 +1: 位姿整体滞后一站 (站位 i 配位姿 i+1)
        HandEyeInput bad;
        for (int i = 0; i + 1 < N; ++i) {
            bad.gripper2base.push_back(G[i + 1]);
            bad.target2cam.push_back(C[i]);
        }
        const auto a1 = checkPoseAlignment(bad, true, true);
        printf("[H2] 错位+1 配对: delta=%d base=%.3f best=%.3f suspicious=%d\n",
               a1.bestDelta, a1.baseRms, a1.bestRms, (int)a1.suspicious());
        if (!a1.suspicious()) { printf("[FAIL] 错位+1 没有被检出\n"); pass = false; }
        if (a1.bestDelta != -1) {
            // 位姿整体滞后一站 → 把位姿"回退"一站(delta=-1)应残差最小;
            // 若方向约定与实测不符, 按实测修 UI 文案前必须先在这里钉住
            printf("[FAIL] bestDelta=%d (期望 -1)\n", a1.bestDelta);
            pass = false;
        }
    }

    // ================= H1: 锁定旋转模式的粗差剔除 =================
    // 4 轴 SCARA: 只有 Rz, 锁定旋转解平移; 注入 1 个平移粗差站, 应被剔除
    {
        const int N = 12;
        const int badIdx = 6;
        Eigen::Matrix3d Rx = Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        Eigen::Vector3d tx(0.03, -0.02, 0.09);
        std::uniform_real_distribution<double> rz(-60, 60), pxy(-0.15, 0.15);
        std::normal_distribution<double> nT(0, 0.0001);
        HandEyeInput in;
        for (int i = 0; i < N; ++i) {
            // 法兰位姿: 平移 + Rz
            Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
            G.topLeftCorner<3, 3>() =
                Eigen::AngleAxisd(rz(rng) * M_PI / 180, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            G.block<3, 1>(0, 3) = Eigen::Vector3d(pxy(rng), pxy(rng), 0.5) +
                                  Eigen::Vector3d(nT(rng), nT(rng), 0);
            // cam->board: C = (X_flangeCam)^-1 ... 由 G*X = W*C^-1 反推, 板世界位姿固定 W
            // EiH: board_base = G * X * C  =>  C = X^-1 * G^-1 * W
            Eigen::Matrix4d W = Eigen::Matrix4d::Identity();
            W.block<3, 1>(0, 3) = Eigen::Vector3d(0.4, 0.2, 0.1);
            Eigen::Matrix4d Xf = Eigen::Matrix4d::Identity();
            Xf.topLeftCorner<3, 3>() = Rx;
            Xf.block<3, 1>(0, 3) = tx;
            Eigen::Matrix4d C = Xf.inverse() * G.inverse() * W;
            if (i == badIdx)
                C.block<3, 1>(0, 3) += Eigen::Vector3d(0.008, -0.006, 0); // 10mm 级粗差
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        cv::Matx33d Rf;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rf(r, c) = Rx(r, c);
        const Eigen::Vector3d priorT(0, 0, 0.09); // Z 不可观, 先验给对
        const auto rej = rejectOutliersFixedRotation(in, true, Rf, priorT, 0.0, true);
        printf("[H1] 锁定旋转剔除: %d 个粗差站(索引:", (int)rej.outlierIdx.size());
        for (int v : rej.outlierIdx) printf(" %d", v);
        printf(")  final rms=%.3fmm\n", rej.final.rmsTransMm);
        if (rej.outlierIdx.size() != 1 || rej.outlierIdx[0] != badIdx) {
            printf("[FAIL] 粗差站没有精确命中(期望只剔除 %d)\n", badIdx);
            pass = false;
        }
        if (!rej.final.ok || rej.final.rmsTransMm > 0.5) {
            printf("[FAIL] 剔除后残差未恢复(%s, %.3fmm)\n",
                   rej.final.ok ? "ok" : "fail", rej.final.rmsTransMm);
            pass = false;
        }
        // final 的旋转必须仍是 Rfixed, 平移应接近真值(平面内)
        Eigen::Matrix3d Rf2;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rf2(r, c) = rej.final.T(r, c);
        if (!Rf2.isApprox(Rx, 1e-9)) { printf("[FAIL] final 旋转偏离 Rfixed\n"); pass = false; }
        Eigen::Vector3d tF(rej.final.T(0, 3), rej.final.T(1, 3), rej.final.T(2, 3));
        const Eigen::Vector3d dxy(tF[0] - tx[0], tF[1] - tx[1], 0);
        printf("[H1] final 平移误差(平面内) = %.3f mm\n", dxy.norm() * 1000);
        if (dxy.norm() * 1000 > 0.3) { printf("[FAIL] 平移误差过大\n"); pass = false; }
    }

    printf(pass ? "PASS sim_h1h2\n" : "FAIL sim_h1h2\n");
    return pass ? 0 : 1;
}
