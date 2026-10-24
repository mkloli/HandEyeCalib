// 圆点板偏心校正回归(GUI 参数链)
// 走 BoardDetector.h 的 circleRadiusMeters 统一入口, 对比"直径当半径"的旧错法
// 判定: 正确半径的校正后误差 < 不校正; 且明显优于旧错法
#define _USE_MATH_DEFINES
#include "IntrinsicsSolver.h"
#include "BoardDetector.h"
#include <opencv2/calib3d.hpp>
#include <Eigen/Dense>
#include <cstdio>
#include <cmath>
#include <random>

using namespace hc;

// 合成观测用的圆投影质心(与 IntrinsicsSolver 内部模型一致)
static cv::Point2f projCircleCentroid(const cv::Point3f& center, double r, const cv::Matx44d& T,
                                       const cv::Mat& K, const cv::Mat& dist)
{
    std::vector<cv::Point3f> ring, cam;
    for (int k = 0; k < 64; ++k) {
        const double a = 2 * M_PI * k / 64;
        ring.emplace_back(center.x + (float)(r * std::cos(a)), center.y + (float)(r * std::sin(a)), center.z);
    }
    for (const auto& p : ring) {
        const double x = T(0, 0) * p.x + T(0, 1) * p.y + T(0, 2) * p.z + T(0, 3);
        const double y = T(1, 0) * p.x + T(1, 1) * p.y + T(1, 2) * p.z + T(1, 3);
        const double z = T(2, 0) * p.x + T(2, 1) * p.y + T(2, 2) * p.z + T(2, 3);
        cam.emplace_back((float)x, (float)y, (float)z);
    }
    std::vector<cv::Point2f> proj;
    cv::projectPoints(cam, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F), K, dist, proj);
    cv::Point2f c(0, 0);
    for (const auto& q : proj) c += q;
    return c * (1.0f / (float)proj.size());
}

int main()
{
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = 3000; K.at<double>(1, 1) = 3000;
    K.at<double>(0, 2) = 1224; K.at<double>(1, 2) = 1024;
    cv::Mat dist = cv::Mat::zeros(1, 5, CV_64F);
    dist.at<double>(0) = -0.1; dist.at<double>(1) = 0.05;
    Intrinsics intr;
    intr.K = K.clone(); intr.dist = dist.clone(); intr.valid = true;

    // 9x6 圆点板: 圆心距 40mm, 圆直径 30mm
    BoardParams bp;
    bp.type = BoardType::Circles;
    bp.cols = 9; bp.rows = 6; bp.spacing = 40.0; bp.circleDiameter = 30.0;
    const double rFix = circleRadiusMeters(bp);        // 正确: 直径/2 -> 15mm
    const double rOld = bp.circleDiameter * 0.001;      // 旧错法: 直径当半径 -> 30mm
    printf("圆直径 %.1fmm -> circleRadiusMeters=%.4fm, 旧错法=%.4fm\n",
           bp.circleDiameter, rFix, rOld);
    const auto obj = boardObjectPoints(bp, 0.001);

    std::mt19937 rng(20261025);
    std::normal_distribution<double> noise(0, 0.08); // 0.08px 检测噪声

    auto poseErr = [&](const cv::Matx44d& T, const cv::Matx44d& Tt, double& dR, double& dT) {
        Eigen::Matrix3d Re, Rt;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) { Re(i, j) = T(i, j); Rt(i, j) = Tt(i, j); }
        dR = std::acos(std::min(1.0, std::max(-1.0, ((Re.transpose() * Rt).trace() - 1) / 2))) * 180 / M_PI;
        dT = std::sqrt(std::pow(T(0, 3) - Tt(0, 3), 2) + std::pow(T(1, 3) - Tt(1, 3), 2)
                       + std::pow(T(2, 3) - Tt(2, 3), 2)) * 1000;
    };

    bool pass = true;
    for (int tiltDeg : { 25, 45, 60 }) {
        const double th = tiltDeg * M_PI / 180;
        cv::Matx44d Tt = cv::Matx44d::eye();
        const cv::Mat Rt = (cv::Mat_<double>(3, 3) <<
            1, 0, 0,
            0, std::cos(th), -std::sin(th),
            0, std::sin(th), std::cos(th));
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Tt(r, c) = Rt.at<double>(r, c);
        Tt(0, 3) = 0.02; Tt(1, 3) = -0.01; Tt(2, 3) = 0.6;

        std::vector<cv::Point2f> obs;
        for (const auto& c : obj)
            obs.push_back(projCircleCentroid(c, rFix, Tt, K, dist) +
                          cv::Point2f((float)noise(rng), (float)noise(rng)));

        cv::Matx44d Tnone, Tfix, Told;
        std::vector<cv::Point2f> corrected;
        solveBoardPose(obs, obj, intr, Tnone);
        correctCircleEccentricity(obs, obj, rFix, intr, Tfix, corrected);
        correctCircleEccentricity(obs, obj, rOld, intr, Told, corrected);

        double r0, t0, r1, t1, r2, t2;
        poseErr(Tnone, Tt, r0, t0);
        poseErr(Tfix, Tt, r1, t1);
        poseErr(Told, Tt, r2, t2);
        printf("斜 %2d°: 不校正 %.4fdeg/%.4fmm | 正确半径 %.4fdeg/%.4fmm | 直径当半径 %.4fdeg/%.4fmm\n",
               tiltDeg, r0, t0, r1, t1, r2, t2);

        if (tiltDeg == 60) {
            if (!(t1 < t0)) { printf("  [FAIL] 正确半径的校正没有优于不校正\n"); pass = false; }
            if (!(t1 < t2)) { printf("  [FAIL] 正确半径没有优于直径当半径\n"); pass = false; }
            if (!(t2 > t0)) { printf("  [WARN] 直径当半径与不校正相当(该构型下不敏感)\n"); }
        }
    }
    printf(pass ? "PASS sim_ecc_gui\n" : "FAIL sim_ecc_gui\n");
    return pass ? 0 : 1;
}
