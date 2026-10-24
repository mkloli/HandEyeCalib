// M2+M3 回归: 非破坏性剔除(Station.excluded 语义) + BA 机器人位姿修正
// M2: excluded 只跳过求解、数据保留 -- 由 ProjectData 语义保证, 这里测
//     "带 excluded 站的输入经 pickStations 后不进求解, 恢复后精度回来"
// M3: BA 在机器人位姿带噪声时, 修正参数应吸收误差, 手眼精度不差于无修正版
//     (回归层面: BA 在位姿噪声场景下误差 < 纯闭式解, 且 dG 统计输出合理)
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include "HandEyeRefiner.h"
#include "JointBA.h"
#include "IntrinsicsSolver.h"
#include "BoardDetector.h"
#include <opencv2/calib3d.hpp>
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
    bool pass = true;
    std::mt19937 rng(2026);

    // ---------- M2: excluded 跳过语义 ----------
    {
        // 8 站干净数据 + 1 坏站(第 4 站); 模拟"标记剔除坏站后求解"
        const int N = 9;
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
        X.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
        X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
        std::uniform_real_distribution<double> ang(-35, 35), tr(-0.10, 0.10);
        std::normal_distribution<double> nT(0, 0.0001);
        std::vector<cv::Matx44d> g2b(N), t2c(N);
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix4d C = Eigen::Matrix4d::Identity();
            C.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            C.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng), tr(rng), 0.6);
            Eigen::Matrix4d G = (X * C).inverse();
            G.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
            if (i == 3) // 坏站
                G.block<3, 1>(0, 3) += Eigen::Vector3d(0.008, -0.006, 0);
            g2b[i] = toC(G);
            t2c[i] = toC(C);
        }
        auto errMm = [&](const cv::Matx44d& T) {
            return std::sqrt(std::pow(T(0, 3) - X(0, 3), 2) + std::pow(T(1, 3) - X(1, 3), 2)
                             + std::pow(T(2, 3) - X(2, 3), 2)) * 1000;
        };
        // 全体(含坏站)
        std::vector<bool> allTrue(N, true);
        std::vector<int> dummy;
        HandEyeInput inAll = pickStations(g2b, t2c, allTrue, dummy);
        const auto rAll = solveHandEye(inAll, true, true);
        // 剔除第 4 站(excluded=true)
        std::vector<bool> vEx(N, true);
        vEx[3] = false;
        std::vector<int> srcIdx;
        HandEyeInput inEx = pickStations(g2b, t2c, vEx, srcIdx);
        const auto rEx = solveHandEye(inEx, true, true);
        printf("[M2] all(%d stations) %.3fmm -> excluded-bad(%d) %.3fmm | srcIdx size %d\n",
               (int)inAll.gripper2base.size(), errMm(rAll.T),
               (int)inEx.gripper2base.size(), errMm(rEx.T), (int)srcIdx.size());
        if (inEx.gripper2base.size() != N - 1) { printf("[FAIL] excluded station not skipped\n"); pass = false; }
        if (!(errMm(rEx.T) < errMm(rAll.T))) { printf("[FAIL] excluding bad station did not help\n"); pass = false; }
        if (!(errMm(rEx.T) < 0.6)) { printf("[FAIL] clean-subset error too large\n"); pass = false; }
    }

    // ---------- M3: BA 机器人位姿修正 ----------
    {
        // 12 站, 机器人位姿噪声 0.1mm/0.03deg, 内参准确
        // BA(带修正参数+全连接链约束) 应不差于闭式解, 且 dG 统计在合理范围(<2mm)
        const int N = 12;
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
        X.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(0.30, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(-0.20, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
        X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
        std::uniform_real_distribution<double> ang(-30, 30), tr(-0.08, 0.08);
        std::normal_distribution<double> nT(0, 0.0001), nR(0, 0.0005), nPix(0, 0.06);

        // 内参
        cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
        K.at<double>(0, 0) = 2200; K.at<double>(1, 1) = 2200;
        K.at<double>(0, 2) = 816; K.at<double>(1, 2) = 612;
        cv::Mat D = cv::Mat::zeros(1, 5, CV_64F);
        D.at<double>(0) = -0.12; D.at<double>(1) = 0.04;

        std::vector<cv::Matx44d> g2b(N);
        std::vector<std::vector<cv::Point2f>> imgPts(N);
        std::vector<cv::Point3f> boardPts;
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 9; ++c)
                boardPts.emplace_back((float)((c - 4) * 0.02), (float)((r - 3) * 0.02), 0.f);
        Intrinsics intr;
        intr.K = K.clone(); intr.dist = D.clone(); intr.valid = true;

        for (int i = 0; i < N; ++i) {
            // 板在相机前的位姿
            Eigen::Matrix4d Cb = Eigen::Matrix4d::Identity(); // cam->board 真值
            Cb.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY())).toRotationMatrix();
            Cb.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng), tr(rng), 0.55);
            // 投影观测(带像素噪声)
            for (const auto& p : boardPts) {
                Eigen::Vector3d pc = Cb.topLeftCorner<3, 3>() * Eigen::Vector3d(p.x, p.y, p.z)
                                     + Cb.block<3, 1>(0, 3);
                std::vector<cv::Point3f> cam{ cv::Point3f((float)pc[0], (float)pc[1], (float)pc[2]) };
                std::vector<cv::Point2f> proj;
                cv::projectPoints(cam, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F),
                                  K, D, proj);
                imgPts[i].emplace_back(proj[0].x + (float)nPix(rng), proj[0].y + (float)nPix(rng));
            }
            // 机器人位姿: G = W * Cb^-1 * X^-1 (W=板世界位姿固定), 加噪声
            Eigen::Matrix4d W = Eigen::Matrix4d::Identity();
            W.block<3, 1>(0, 3) = Eigen::Vector3d(0.4, 0.2, 0.5);
            Eigen::Matrix4d G = W * Cb.inverse() * X.inverse();
            Eigen::Matrix4d dR = Eigen::Matrix4d::Identity();
            dR.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(nR(rng), Eigen::Vector3d::UnitZ()) *
                 Eigen::AngleAxisd(nR(rng), Eigen::Vector3d::UnitY())).toRotationMatrix();
            G = dR * G;
            G.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
            g2b[i] = toC(G);
        }

        // PnP 初值 + 闭式解
        HandEyeInput in;
        for (int i = 0; i < N; ++i) {
            cv::Matx44d T;
            solveBoardPose(imgPts[i], boardPts, intr, T);
            in.gripper2base.push_back(g2b[i]);
            in.target2cam.push_back(T);
        }
        const auto closed = solveHandEye(in, true, true);
        auto errMm = [&](const cv::Matx44d& T) {
            return std::sqrt(std::pow(T(0, 3) - X(0, 3), 2) + std::pow(T(1, 3) - X(1, 3), 2)
                             + std::pow(T(2, 3) - X(2, 3), 2)) * 1000;
        };
        const auto ba = jointBundleAdjust(intr, closed.T, g2b, imgPts, boardPts, true, false, 0.0);
        printf("[M3] closed %.3fmm | BA %.3fmm | dG rms %.3fmm max %.3fmm/%.4fdeg (iter %d)\n",
               errMm(closed.T), errMm(ba.handEye),
               ba.dGrmsTransMm, ba.dGmaxTransMm, ba.dGmaxRotDeg, ba.nIter);
        if (!ba.ok) { printf("[FAIL] BA failed: %s\n", ba.error.c_str()); pass = false; }
        else {
            if (!(errMm(ba.handEye) < errMm(closed.T) * 1.5)) {
                printf("[FAIL] BA clearly worse than closed-form\n"); pass = false;
            }
            if (!(ba.dGmaxTransMm < 2.0)) {
                printf("[FAIL] dG correction implausible (>2mm)\n"); pass = false;
            }
        }
    }

    printf(pass ? "PASS sim_m2m3\n" : "FAIL sim_m2m3\n");
    return pass ? 0 : 1;
}
