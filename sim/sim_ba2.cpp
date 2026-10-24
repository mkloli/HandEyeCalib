// BA 优势场景验证: 内参初值带误差(如现场用旧内参/手动填的), 对比 pipeline vs BA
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
    const double fx = 2900, fy = 2910, cx0 = 1215, cy0 = 1032;
    const double k1 = -0.12, k2 = 0.045, p1 = 0.0008, p2 = -0.0006;

    Eigen::Matrix4d Xt = Eigen::Matrix4d::Identity();
    Xt.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.32, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.21, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xt.block<3, 1>(0, 3) = Eigen::Vector3d(0.06, -0.09, 0.11);

    std::mt19937 rng(33);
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
            Eigen::Matrix4d C = Eigen::Matrix4d::Identity();
            C.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitX()) *
                                       Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitY()) *
                                       Eigen::AngleAxisd(ang(rng) * 0.8 * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            C.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) * 0.3, tr(rng) * 0.3, 0.55 + tr(rng) * 0.3);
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

        // 现场场景: 内参"已知"但有误差 (fx/fy 偏 0.5%, cx/cy 偏 3px, 畸变近似为 0)
        Intrinsics intrBad;
        intrBad.K = (cv::Mat_<double>(3, 3) <<
            fx * 1.005, 0, cx0 + 3,
            0, fy * 1.005, cy0 - 3,
            0, 0, 1);
        intrBad.dist = (cv::Mat_<double>(1, 5) << -0.10, 0.03, 0.0005, -0.0004, 0);
        intrBad.valid = true;

        HandEyeInput in;
        for (int i = 0; i < N; ++i) {
            cv::Matx44d T;
            solveBoardPose(imgPts[i], boardPts, intrBad, T);
            in.gripper2base.push_back(g2b[i]);
            in.target2cam.push_back(T);
        }
        const auto closed = solveHandEye(in, true);
        const auto refined = refineHandEye(in, true, closed.T, 0.0);
        const auto ba = jointBundleAdjust(intrBad, refined.T, g2b, imgPts, boardPts, true, true, 0.0);

        auto errOf = [&](const cv::Matx44d& T, double* dR, double* dT) {
            Eigen::Matrix4d Xe = toE2(T);
            *dR = std::acos(std::min(1.0, std::max(-1.0,
                ((Xe.topLeftCorner<3, 3>().transpose() * Xt.topLeftCorner<3, 3>()).trace() - 1) / 2))) * 180 / M_PI;
            *dT = (Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3)).norm() * 1000;
        };
        double r1, t1, r2, t2, rB = -1, tB = -1;
        errOf(closed.T, &r1, &t1);
        errOf(refined.T, &r2, &t2);
        if (ba.ok) errOf(ba.handEye, &rB, &tB);
        printf("trial %d [内参有误差]: closed %.5f/%.4f | refiner %.5f/%.4f | jointBA %.5f/%.4f (rms %.3f->%.3f px, %d it)\n",
               trial, r1, t1, r2, t2, rB, tB, ba.rmsBefore, ba.rmsAfter, ba.nIter);
        fflush(stdout);
    }
    return 0;
}
