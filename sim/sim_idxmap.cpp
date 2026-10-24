// 站位索引映射回归(粗差剔除 / 残差表)
// 场景: 12 个站位, 其中 1 个检测失败(被过滤), 1 个有粗差
// 校验: 过滤后下标 -> 原始站位下标的映射(srcIdx)能把粗差站位还原对;
//       残差表里的增量对经 finalSrcIdx + srcIdx 还原后是真实站位号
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
    std::mt19937 rng(31337);
    std::uniform_real_distribution<double> ang(-35, 35), tr(-0.10, 0.10);
    std::normal_distribution<double> nPoseT(0, 0.0001);   // 0.1mm
    std::normal_distribution<double> nPoseR(0, 0.0005);   // ~0.03deg

    const int N = 12;
    const int badOrig = 5;   // 有粗差的原始站位号
    const int failOrig = 2;  // 检测失败(被过滤)的原始站位号

    // 真值手眼 X (flange <- cam)
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    // 构造: C_i 板位姿(cam<-board), G_i = (X*C_i)^-1 使板在世界系固定
    std::vector<cv::Matx44d> g2b(N), t2c(N);
    std::vector<bool> valid(N, true);
    for (int i = 0; i < N; ++i) {
        Eigen::Matrix4d C = Eigen::Matrix4d::Identity();
        C.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        C.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng), tr(rng), 0.6);
        // 位姿噪声
        Eigen::Matrix4d G = (X * C).inverse();
        Eigen::Matrix4d dR = Eigen::Matrix4d::Identity();
        dR.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(nPoseR(rng), Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(nPoseR(rng), Eigen::Vector3d::UnitY())).toRotationMatrix();
        G = dR * G;
        G.block<3, 1>(0, 3) += Eigen::Vector3d(nPoseT(rng), nPoseT(rng), nPoseT(rng));
        if (i == badOrig) { // 注入粗差: 10mm / 5°
            Eigen::Matrix4d bad = Eigen::Matrix4d::Identity();
            bad.topLeftCorner<3, 3>() = Eigen::AngleAxisd(5.0 * M_PI / 180, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            bad.block<3, 1>(0, 3) = Eigen::Vector3d(0.010, 0.0, 0.0);
            G = bad * G;
        }
        g2b[i] = toC(G);
        t2c[i] = toC(C);
        if (i == failOrig) valid[i] = false; // 检测失败
    }

    // 筛选 + 映射
    std::vector<int> srcIdx;
    HandEyeInput in = pickStations(g2b, t2c, valid, srcIdx);
    printf("筛选后 %d 站, 原始下标:", (int)srcIdx.size());
    for (int v : srcIdx) printf(" %d", v);
    printf("\n");
    bool pass = true;
    if ((int)srcIdx.size() != N - 1) { printf("[FAIL] 筛选后站位数不对\n"); pass = false; }
    for (size_t k = 0; k < srcIdx.size(); ++k) {
        if (srcIdx[k] == failOrig) { printf("[FAIL] 映射里出现了被过滤的站位 %d\n", failOrig); pass = false; }
        if (!valid[srcIdx[k]]) { printf("[FAIL] 映射指向无效站位\n"); pass = false; }
    }
    if ((int)srcIdx.size() > badOrig) {
        // 粗差站位在"筛选后"列表里的位置应比原始号小(前面被挖掉一站)
        int filteredPos = -1;
        for (size_t k = 0; k < srcIdx.size(); ++k)
            if (srcIdx[k] == badOrig) filteredPos = (int)k;
        printf("粗差站位: 原始 %d -> 筛选后 %d (差 %d, 不加映射就会删错站)\n",
               badOrig, filteredPos, badOrig - filteredPos);
        if (filteredPos < 0 || filteredPos == badOrig) {
            printf("[FAIL] 用例无效: 过滤站必须排在粗差站之前\n"); pass = false;
        }
    }

    // 粗差剔除
    const auto rej = hc::rejectOutliers(in, true, toC(X), 0.0, 0.0, true);
    printf("剔除的站位(筛选后下标):");
    for (int v : rej.outlierIdx) printf(" %d", v);
    printf("\n");
    if (rej.outlierIdx.empty()) { printf("[FAIL] 没有识别出粗差站位\n"); pass = false; }

    // 映射回原始站位
    bool hitBad = false, hitNaiveWrong = false;
    for (int v : rej.outlierIdx) {
        const int orig = (v >= 0 && v < (int)srcIdx.size()) ? srcIdx[v] : v;
        printf("  筛选后 %d -> 原始 %d %s\n", v, orig, orig == badOrig ? "(= 粗差站位 ✓)" : "");
        if (orig == badOrig) hitBad = true;
        if (v != orig) hitNaiveWrong = true; // 不加映射就会删错站
    }
    if (!hitBad) { printf("[FAIL] 映射后没有命中粗差站位 %d\n", badOrig); pass = false; }
    if (!hitNaiveWrong) { printf("[FAIL] 本用例无法区分映射前后的差异(请把 failOrig 放在 badOrig 之前)\n"); pass = false; }

    // 残差表映射: final 子集下标 -> 原始站位
    int nPair = 0;
    for (size_t k = 0; k < rej.final.pairI.size(); ++k) {
        const int ai = rej.final.pairI[k], bi = rej.final.pairJ[k];
        if (ai >= (int)rej.finalSrcIdx.size() || bi >= (int)rej.finalSrcIdx.size()) {
            printf("[FAIL] finalSrcIdx 越界\n"); pass = false; break;
        }
        const int fa = rej.finalSrcIdx[ai], fb = rej.finalSrcIdx[bi];
        const int oa = srcIdx[fa], ob = srcIdx[fb];
        if (!(oa < ob)) { printf("[FAIL] 映射后站位对顺序错: %d,%d\n", oa, ob); pass = false; break; }
        if (oa == failOrig || ob == failOrig) { printf("[FAIL] 映射后出现被过滤的站位\n"); pass = false; break; }
        ++nPair;
    }
    const int nKeep = (int)srcIdx.size() - (int)rej.outlierIdx.size();
    printf("残差表 %d 对 (保留 %d 站, 全连接应为 %d 对)\n", nPair, nKeep, nKeep * (nKeep - 1) / 2);
    if (nPair != nKeep * (nKeep - 1) / 2) { printf("[FAIL] 增量对数量不对\n"); pass = false; }

    printf(pass ? "PASS sim_idxmap\n" : "FAIL sim_idxmap\n");
    return pass ? 0 : 1;
}
