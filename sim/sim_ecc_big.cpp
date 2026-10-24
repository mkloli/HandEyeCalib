// 偏心校正验证: 合成透视圆点板观测(椭圆质心), 对比校正前后位姿误差
#define _USE_MATH_DEFINES
#include "IntrinsicsSolver.h"
#include "BoardDetector.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <Eigen/Dense>
#include <cstdio>
#include <cmath>
#include <random>

using namespace hc;

static cv::Point2f projectCircleCentroidRef(const cv::Point3f& center, double r, const cv::Matx44d& T,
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

static cv::Point2f projectPoint(const cv::Point3f& p, const cv::Matx44d& T, const cv::Mat& K, const cv::Mat& dist)
{
    std::vector<cv::Point3f> cam{ cv::Point3f(
        (float)(T(0,0)*p.x + T(0,1)*p.y + T(0,2)*p.z + T(0,3)),
        (float)(T(1,0)*p.x + T(1,1)*p.y + T(1,2)*p.z + T(1,3)),
        (float)(T(2,0)*p.x + T(2,1)*p.y + T(2,2)*p.z + T(2,3))) };
    std::vector<cv::Point2f> proj;
    cv::projectPoints(cam, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F), K, dist, proj);
    return proj[0];
}

int main()
{
    // 内参: 2448x2048, fx=fy=3000
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = 3000; K.at<double>(1, 1) = 3000;
    K.at<double>(0, 2) = 1224; K.at<double>(1, 2) = 1024;
    cv::Mat dist = cv::Mat::zeros(1, 5, CV_64F);
    dist.at<double>(0) = -0.1; dist.at<double>(1) = 0.05;
    Intrinsics intr;
    intr.K = K.clone(); intr.dist = dist.clone(); intr.valid = true;

    // 真值位姿: 板在相机前 0.6m, 斜 60°大圆
    cv::Matx44d Ttrue = cv::Matx44d::eye();
    const cv::Mat Rt = (cv::Mat_<double>(3, 3) <<
        1, 0, 0,
        0, cos(60 * M_PI / 180), -sin(60 * M_PI / 180),
        0, sin(60 * M_PI / 180), cos(60 * M_PI / 180));
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) Ttrue(r, c) = Rt.at<double>(r, c);
    Ttrue(0, 3) = 0.02; Ttrue(1, 3) = -0.01; Ttrue(2, 3) = 0.35;

    // 9x6 圆点板, 圆心距 20mm, 圆半径 3mm
    BoardParams bp;
    bp.type = BoardType::Circles;
    bp.cols = 9; bp.rows = 6; bp.spacing = 20.0; bp.circleDiameter = 30.0;
    const double r = bp.circleDiameter * 0.0005; // 3mm -> m
    const auto obj = boardObjectPoints(bp, 0.001);

    // 合成观测: 椭圆质心(透视偏心) + 亚像素噪声
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0, 0.08); // 0.08px 检测噪声
    std::vector<cv::Point2f> obs;
    for (const auto& c : obj)
        obs.push_back(projectCircleCentroidRef(c, r, Ttrue, K, dist) +
                      cv::Point2f((float)noise(rng), (float)noise(rng)));

    // 不校正: 直接 PnP
    cv::Matx44d T1;
    solveBoardPose(obs, obj, intr, T1);

    // 校正
    cv::Matx44d T2;
    std::vector<cv::Point2f> corrected;
    correctCircleEccentricity(obs, obj, r, intr, T2, corrected);

    auto err = [&](const cv::Matx44d& T, double* dR, double* dT) {
        Eigen::Matrix3d Re, Rt2;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { Re(i, j) = T(i, j); Rt2(i, j) = Ttrue(i, j); }
        *dR = std::acos(std::min(1.0, std::max(-1.0, ((Re.transpose() * Rt2).trace() - 1) / 2))) * 180 / M_PI;
        *dT = std::sqrt(std::pow(T(0, 3) - Ttrue(0, 3), 2) + std::pow(T(1, 3) - Ttrue(1, 3), 2)
                        + std::pow(T(2, 3) - Ttrue(2, 3), 2)) * 1000;
    };
    double r1, t1, r2, t2;
    err(T1, &r1, &t1);
    err(T2, &r2, &t2);
    printf("斜 60°大圆: 不校正 %.4f deg / %.4f mm  ->  校正后 %.4f deg / %.4f mm\n", r1, t1, r2, t2);

    // 斜 75°大圆 更极端
    const cv::Mat Rt2m = (cv::Mat_<double>(3, 3) <<
        1, 0, 0,
        0, cos(75 * M_PI / 180), -sin(75 * M_PI / 180),
        0, sin(75 * M_PI / 180), cos(75 * M_PI / 180));
    for (int r2i = 0; r2i < 3; ++r2i)
        for (int c2 = 0; c2 < 3; ++c2) Ttrue(r2i, c2) = Rt2m.at<double>(r2i, c2);
    Ttrue(2, 3) = 0.35;
    obs.clear();
    for (const auto& c : obj)
        obs.push_back(projectCircleCentroidRef(c, r, Ttrue, K, dist) +
                      cv::Point2f((float)noise(rng), (float)noise(rng)));
    solveBoardPose(obs, obj, intr, T1);
    correctCircleEccentricity(obs, obj, r, intr, T2, corrected);
    err(T1, &r1, &t1);
    err(T2, &r2, &t2);
    printf("斜 75°大圆: 不校正 %.4f deg / %.4f mm  ->  校正后 %.4f deg / %.4f mm\n", r1, t1, r2, t2);
    return 0;
}
