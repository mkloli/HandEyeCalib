// 同站多帧平均的端到端收益: 特征噪声 σ/√N 对手眼精度的影响
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include "HandEyeRefiner.h"
#include <opencv2/calib3d.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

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

int main()
{
    const double fx = 2900, fy = 2910, cx = 1215, cy = 1032;
    cv::Mat K = (cv::Mat_<double>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
    cv::Mat dist = cv::Mat::zeros(1, 5, CV_64F);

    Eigen::Matrix4d Xt = Eigen::Matrix4d::Identity();
    Xt.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xt.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> ang(-35, 35), tr(-0.12, 0.12);
    std::normal_distribution<double> nPoseT(0, 0.0001);
    std::normal_distribution<double> nPoseR(0, 0.0005);
    std::normal_distribution<double> nPix(0, 0.10);

    const int N = 12;
    const int NP = 54;
    std::vector<cv::Point3f> boardPts;
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 9; ++c)
            boardPts.emplace_back(c * 0.02f - 0.08f, r * 0.02f - 0.05f, 0.f);

    printf("同站多帧平均 -> 手眼精度 (12站, 单帧特征噪声0.1px, 每种N跑30次)\n");
    const double poseSigmas[] = { 0.0001, 0.00003 }; // 位姿平移噪声: 0.1mm / 0.03mm
    const char* sigmaNames[] = { "位姿噪声 0.1mm/0.03deg (一般机器人)", "位姿噪声 0.03mm/0.01deg (高重复定位)" };
    for (int sc = 0; sc < 2; ++sc) {
        const double sigT = poseSigmas[sc];
        const double sigR = sigT * 5.0; // 约 0.03deg / 0.01deg
        std::normal_distribution<double> npT(0, sigT);
        std::normal_distribution<double> npR(0, sigR);
        printf("\n=== %s ===\n", sigmaNames[sc]);
        printf("%-6s %-14s %-14s %-10s\n", "帧数N", "平移误差mm", "旋转误差deg", "相对单帧");
        double baseT = 0;
        const int frames[] = { 1, 3, 5, 10 };
        for (int fi = 0; fi < 4; ++fi) {
        const int NF = frames[fi];
        const int TRIALS = 30;
        double sumT = 0, sumR = 0;
        for (int trial = 0; trial < TRIALS; ++trial) {
            HandEyeInput in;
            for (int i = 0; i < N; ++i) {
                // 先构造合理的 cam->board (板在相机前方 z≈0.55), 再反推机器人位姿 G = W·C⁻¹·Xt⁻¹
                Eigen::Matrix4d C = Eigen::Matrix4d::Identity();
                C.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitX()) *
                                           Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitY()) *
                                           Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
                C.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) * 0.3, tr(rng) * 0.3, 0.55 + tr(rng) * 0.3);
                const Eigen::Matrix4d W = Eigen::Matrix4d::Identity();
                Eigen::Matrix4d G = W * C.inverse() * Xt.inverse();
                std::vector<cv::Point2f> avg(NP, cv::Point2f(0, 0));
                for (int f = 0; f < NF; ++f) {
                    cv::Mat R(3, 3, CV_64F), rvec, tvec(3, 1, CV_64F);
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) R.at<double>(r, c) = C(r, c);
                        tvec.at<double>(r) = C(r, 3);
                    }
                    cv::Rodrigues(R, rvec);
                    std::vector<cv::Point2f> proj;
                    cv::projectPoints(boardPts, rvec, tvec, K, dist, proj);
                    for (int j = 0; j < NP; ++j) {
                        proj[j].x += (float)nPix(rng);
                        proj[j].y += (float)nPix(rng);
                        avg[j] += proj[j];
                    }
                }
                for (size_t j = 0; j < avg.size(); ++j) avg[j] *= 1.0f / (float)NF;
                Eigen::Vector3d w1(npR(rng), npR(rng), npR(rng));
                if (w1.norm() > 1e-15)
                    G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(w1.norm(), w1.normalized()).toRotationMatrix() * G.topLeftCorner<3, 3>();
                G.block<3, 1>(0, 3) += Eigen::Vector3d(npT(rng), npT(rng), npT(rng));
                in.gripper2base.push_back(toC(G));
                cv::Mat rv, tv;
                cv::solvePnP(boardPts, avg, K, dist, rv, tv, false, cv::SOLVEPNP_ITERATIVE);
                cv::Mat Rm;
                cv::Rodrigues(rv, Rm);
                cv::Matx44d Tcb = cv::Matx44d::eye();
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) Tcb(r, c) = Rm.at<double>(r, c);
                    Tcb(r, 3) = tv.at<double>(r);
                }
                {
                    static int dbg = 0;
                    if (trial == 0 && i == 0 && dbg < 1) {
                        double err = 0;
                        for (int rr = 0; rr < 3; ++rr) err += std::abs(Tcb(rr, 3) - C(rr, 3));
                        printf("  [dbg] PnP vs truth trans diff %.4f m, C_z=%.3f\n", err, C(2, 3));
                        dbg++;
                    }
                }
                in.target2cam.push_back(Tcb);
            }
            const auto closed = solveHandEye(in, true, true);
            const auto ref = hc::refineHandEye(in, true, closed.T, 0.0, true);
            const Eigen::Matrix4d Xe = toE2(ref.ok ? ref.T : closed.T);
            const double dr = std::acos(std::min(1.0, std::max(-1.0,
                ((Xe.topLeftCorner<3, 3>().transpose() * Xt.topLeftCorner<3, 3>()).trace() - 1) / 2))) * 180 / M_PI;
            const double dt = (Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3)).norm() * 1000;
            sumR += dr;
            sumT += dt;
        }
        const double avgT = sumT / TRIALS, avgR = sumR / TRIALS;
        if (NF == 1) baseT = avgT;
        char rel[32];
        if (NF == 1) snprintf(rel, sizeof(rel), "基准");
        else snprintf(rel, sizeof(rel), "%+.1f%%", (avgT - baseT) / baseT * 100.0);
        printf("%-6d %-14.4f %-14.4f %-10s\n", NF, avgT, avgR, rel);
        fflush(stdout);
        }   // frames(N) loop
    }       // sigma loop
    printf("\n结论: 特征噪声按 1/sqrt(N) 下降, 但手眼总误差受机器人位姿噪声限制\n");
    return 0;
}
