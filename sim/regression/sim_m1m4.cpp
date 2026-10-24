// M1+M4 回归: 第4步鲁棒平差收益 + LOO 不确定度输出
// M1: 带一个坏站时, "闭式+鲁棒平差+站位级剔除"链路的最终解应恢复到正常精度
// M4: looEstimateSigma 输出应为正、与真值误差同数量级(0.3x~50x), 站多 sigma 小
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

struct Scene {
    HandEyeInput in;
    Eigen::Matrix4d Xtrue;
};

static Scene makeScene(int N, int badIdx, double badMag, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ang(-35, 35), tr(-0.10, 0.10);
    std::normal_distribution<double> nT(0, 0.0001), nR(0, 0.0005);
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
    Scene sc;
    sc.Xtrue = X;
    for (int i = 0; i < N; ++i) {
        Eigen::Matrix4d C = Eigen::Matrix4d::Identity();
        C.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        C.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng), tr(rng), 0.6);
        Eigen::Matrix4d G = (X * C).inverse();
        Eigen::Matrix4d dR = Eigen::Matrix4d::Identity();
        dR.topLeftCorner<3, 3>() = Eigen::AngleAxisd(nR(rng), Eigen::Vector3d::UnitZ()).toRotationMatrix();
        G = dR * G;
        G.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
        if (i == badIdx)
            G.block<3, 1>(0, 3) += Eigen::Vector3d(badMag, -badMag * 0.7, 0);
        sc.in.gripper2base.push_back(toC(G));
        sc.in.target2cam.push_back(toC(C));
    }
    return sc;
}

static double transErrMm(const cv::Matx44d& T, const Eigen::Matrix4d& Xt)
{
    return std::sqrt(std::pow(T(0, 3) - Xt(0, 3), 2) + std::pow(T(1, 3) - Xt(1, 3), 2)
                     + std::pow(T(2, 3) - Xt(2, 3), 2)) * 1000;
}

int main()
{
    bool pass = true;

    // ---------- M1: 坏站场景, 完整链路(闭式 -> 鲁棒平差 -> 剔除重解)应恢复精度 ----------
    {
        auto sc = makeScene(12, 5, 0.008, 123);
        const auto closed = solveHandEye(sc.in, true, true);            // 第4步闭式(被坏站污染)
        const auto rej = rejectOutliers(sc.in, true, closed.T, 0.0, 0.0, true); // 站位级剔除
        const double eC = transErrMm(closed.T, sc.Xtrue);
        const double eFinal = rej.final.ok ? transErrMm(rej.final.T, sc.Xtrue) : 1e9;
        printf("[M1] bad station: closed %.3fmm -> pipeline(with rejection) %.3fmm, rejected %d\n",
               eC, eFinal, (int)rej.outlierIdx.size());
        if (!(eFinal < eC)) { printf("[FAIL] pipeline did not improve\n"); pass = false; }
        if (!(eFinal < 1.0)) { printf("[FAIL] final error still large\n"); pass = false; }
        if (rej.outlierIdx.size() != 1 || rej.outlierIdx[0] != 5) {
            printf("[FAIL] bad station not hit exactly\n"); pass = false;
        }
        // 干净数据上, 纯鲁棒平差不应劣化
        auto clean = makeScene(12, -1, 0, 123);
        const auto cc = solveHandEye(clean.in, true, true);
        const auto rfClean = refineHandEye(clean.in, true, cc.T, 0.0, true);
        const double eClean = transErrMm(rfClean.T, clean.Xtrue);
        printf("[M1] clean refine: %.3fmm\n", eClean);
        if (!(eClean < 0.6)) { printf("[FAIL] clean refine degraded\n"); pass = false; }
    }

    // ---------- M4: LOO 不确定度 ----------
    {
        auto sc12 = makeScene(12, -1, 0, 77);
        double sT = -1, sR = -1;
        looEstimateSigma(sc12.in, true, true, sT, sR);
        const auto cc = solveHandEye(sc12.in, true, true);
        const auto rf = refineHandEye(sc12.in, true, cc.T, 0.0, true);
        const double e12 = transErrMm(rf.T, sc12.Xtrue);
        const double loo95 = 2.795 * sT;
        printf("[M4] 12 stations: true err %.3fmm, LOO 1sd %.4fmm -> 95%% +/- %.3fmm, rot +/- %.4fdeg\n",
               e12, sT, loo95, 2.795 * sR);
        if (!(sT > 0 && sR > 0)) { printf("[FAIL] LOO sigma not produced\n"); pass = false; }
        // 95% 区间应覆盖真值误差量级: [0.3x, 50x]
        if (!(loo95 > 0.3 * e12 && loo95 < 50 * e12)) {
            printf("[FAIL] LOO 95%% interval (%.3f) inconsistent with true err (%.3f)\n", loo95, e12);
            pass = false;
        }
        // 30 站比 6 站 sigma 小
        auto sc6 = makeScene(6, -1, 0, 78);
        auto sc30 = makeScene(30, -1, 0, 79);
        double t6, r6, t30, r30;
        looEstimateSigma(sc6.in, true, true, t6, r6);
        looEstimateSigma(sc30.in, true, true, t30, r30);
        printf("[M4] LOO 1sd: 6 stations %.4fmm, 30 stations %.4fmm\n", t6, t30);
        if (!(t30 < t6)) { printf("[FAIL] more stations did not reduce sigma\n"); pass = false; }
        // 站位 <6 不给估计
        auto sc5 = makeScene(5, -1, 0, 80);
        double t5, r5;
        looEstimateSigma(sc5.in, true, true, t5, r5);
        if (t5 > 0) { printf("[FAIL] <6 stations should return -1\n"); pass = false; }
    }

    printf(pass ? "PASS sim_m1m4\n" : "FAIL sim_m1m4\n");
    return pass ? 0 : 1;
}
