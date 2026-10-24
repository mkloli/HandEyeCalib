// 联合 BA 验证: 仿真合成数据, 对比分段法 vs 联合 BA
#define _USE_MATH_DEFINES
#include "JointBA.h"
#include "HandEyeRefiner.h"
#include <opencv2/calib3d.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

using namespace hc;

static Eigen::Matrix4d toE2(const cv::Matx44d& m) { Eigen::Matrix4d e; for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) e(r, c) = m(r, c); return e; }

 static cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}

int main()
{
    const double fx = 2900, fy = 2910, cx0 = 1215, cy0 = 1032;
    const double k1 = -0.12, k2 = 0.045, p1 = 0.0008, p2 = -0.0006;

    Eigen::Matrix4d Xt = Eigen::Matrix4d::Identity();
    Xt.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.32, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.21, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xt.block<3, 1>(0, 3) = Eigen::Vector3d(0.06, -0.09, 0.11);

    std::mt19937 rng(21);
    std::uniform_real_distribution<double> ang(-35, 35), tr(-0.12, 0.12);
    std::normal_distribution<double> nPix(0, 0.10);
    std::normal_distribution<double> nPoseT(0, 0.00008);
    std::normal_distribution<double> nPoseR(0, 0.00025);

    for (int trial = 0; trial < 3; ++trial) {
        const int N = 15, NP = 54;
        std::vector<cv::Point3f> boardPts;
        for (int r = 0; r < 6; ++r)
            for (int cc = 0; cc < 9; ++cc)
                boardPts.emplace_back(cc * 0.02f - 0.08f, r * 0.02f - 0.05f, 0.f);
        Eigen::Matrix4d W = Eigen::Matrix4d::Identity();
        W.block<3, 1>(0, 3) = Eigen::Vector3d(0.5, 0.0, 0.62);

        std::vector<cv::Matx44d> g2b(N);
        std::vector<std::vector<cv::Point2f>> imgPts(N);
        auto proj = [&](const Eigen::Vector3d& pb, const Eigen::Matrix4d& T, double* u, double* v) {
            Eigen::Vector3d pc(
                T(0, 0) * pb[0] + T(0, 1) * pb[1] + T(0, 2) * pb[2] + T(0, 3),
                T(1, 0) * pb[0] + T(1, 1) * pb[1] + T(1, 2) * pb[2] + T(1, 3),
                T(2, 0) * pb[0] + T(2, 1) * pb[1] + T(2, 2) * pb[2] + T(2, 3));
            const double x = pc[0] / pc[2], y = pc[1] / pc[2];
            const double r2 = x * x + y * y;
            const double rad = 1 + k1 * r2 + k2 * r2 * r2;
            const double dx = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
            const double dy = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
            *u = fx * dx + cx0;
            *v = fy * dy + cy0;
        };

        for (int i = 0; i < N; ++i) {
            // 构造合理 cam->board: 板在相机前方 z~0.55, 姿态小扰动(板面朝相机)
            Eigen::Matrix4d C = Eigen::Matrix4d::Identity();
            C.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitX()) *
                                       Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitY()) *
                                       Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            C.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) * 0.3, tr(rng) * 0.3, 0.55 + tr(rng) * 0.3);
            // 机器人位姿(无噪声版): G = W C^-1 X^-1, 使 C = (G X)^-1 W 精确成立
            Eigen::Matrix4d G = W * C.inverse() * Xt.inverse();
            for (int j = 0; j < NP; ++j) {
                double u, v;
                proj(Eigen::Vector3d(boardPts[j].x, boardPts[j].y, boardPts[j].z), C, &u, &v);
                imgPts[i].emplace_back((float)(u + nPix(rng)), (float)(v + nPix(rng)));
            }
            Eigen::Vector3d w(nPoseR(rng), nPoseR(rng), nPoseR(rng));
            const double wn = w.norm();
            if (wn > 1e-15)
                G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(wn, w / wn).toRotationMatrix() * G.topLeftCorner<3, 3>();
            G.block<3, 1>(0, 3) += Eigen::Vector3d(nPoseT(rng), nPoseT(rng), nPoseT(rng));
            g2b[i] = toC(G);
        }
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix4d C = (toE2(g2b[i]) * Xt).inverse() * W;
            double zmin = 1e9, zmax = -1e9, umin = 1e9, umax = -1e9;
            for (const auto& q : boardPts) {
                const double z = C(2,0)*q.x + C(2,1)*q.y + C(2,2)*q.z + C(2,3);
                zmin = std::min(zmin, z); zmax = std::max(zmax, z);
                const double x = (C(0,0)*q.x + C(0,1)*q.y + C(0,2)*q.z + C(0,3)) / z;
                umin = std::min(umin, x); umax = std::max(umax, x);
            }
            printf("  st %d: z[%.3f,%.3f] x[%.3f,%.3f]\n", i, zmin, zmax, umin, umax);
        }
        printf("synth done\n"); fflush(stdout);

        // ---- 现有 pipeline ----
        Intrinsics intr;
        {
            std::vector<std::vector<cv::Point2f>> ip2 = imgPts;
            std::vector<std::vector<cv::Point3f>> op2(N, boardPts);
            cv::Size sz(2448, 2048);
            hc::calibrateIntrinsics(ip2, op2, sz, intr);
        }
        printf("intr done rms=%.4f\n", intr.rms); fflush(stdout);
        HandEyeInput in;
        for (int i = 0; i < N; ++i) {
            cv::Matx44d T;
            solveBoardPose(imgPts[i], boardPts, intr, T);
            in.gripper2base.push_back(g2b[i]);
            in.target2cam.push_back(T);
        }
        const auto closed = solveHandEye(in, true);
        printf("closed ok=%d, refining...\n", (int)closed.ok); fflush(stdout);
        const auto refined = refineHandEye(in, true, closed.T, 0.0);
        printf("refined ok=%d.\n", (int)refined.ok); fflush(stdout);
        printf("pipeline done\n"); fflush(stdout);

        auto errOf = [&](const cv::Matx44d& T, double* dR, double* dT) {
            Eigen::Matrix4d Xe;
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) Xe(r, c) = T(r, c);
            *dR = std::acos(std::min(1.0, std::max(-1.0,
                ((Xe.topLeftCorner<3, 3>().transpose() * Xt.topLeftCorner<3, 3>()).trace() - 1) / 2))) * 180 / M_PI;
            *dT = (Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3)).norm() * 1000;
        };
        double r1, t1, r2, t2;
        errOf(closed.T, &r1, &t1);
        errOf(refined.T, &r2, &t2);
        printf("closed.ok=%d refined.ok=%d | closed err %.5f/%.4f refined err %.5f/%.4f\n",
               (int)closed.ok, (int)refined.ok, r1, t1, r2, t2); fflush(stdout);
        // ---- 联合 BA ----
        const auto ba = jointBundleAdjust(intr, refined.T, g2b, imgPts, boardPts, true, true, 0.0);
        double rB = -1, tB = -1;
        printf("BA done ok=%d err=%s\n", (int)ba.ok, ba.error.c_str()); fflush(stdout);
        if (ba.ok) errOf(ba.handEye, &rB, &tB);
        printf("trial %d: closed %.5f deg / %.4f mm | refiner %.5f / %.4f | jointBA %.5f / %.4f (rms %.4f->%.4f px, %d it)\n",
               trial, r1, t1, r2, t2, rB, tB, ba.rmsBefore, ba.rmsAfter, ba.nIter);
        fflush(stdout);
    }
    return 0;
}
