// 偏心校正迭代过程逐步打印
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

static cv::Point2f projCentroid(const cv::Point3f& center, double r, const cv::Matx44d& T,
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

static cv::Point2f projPt(const cv::Point3f& p, const cv::Matx44d& T, const cv::Mat& K, const cv::Mat& dist)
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
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = 3000; K.at<double>(1, 1) = 3000;
    K.at<double>(0, 2) = 1224; K.at<double>(1, 2) = 1024;
    cv::Mat dist = cv::Mat::zeros(1, 5, CV_64F);
    dist.at<double>(0) = -0.1; dist.at<double>(1) = 0.05;
    Intrinsics intr;
    intr.K = K.clone(); intr.dist = dist.clone(); intr.valid = true;

    cv::Matx44d Ttrue = cv::Matx44d::eye();
    const cv::Mat Rt = (cv::Mat_<double>(3, 3) <<
        1, 0, 0,
        0, cos(45 * M_PI / 180), -sin(45 * M_PI / 180),
        0, sin(45 * M_PI / 180), cos(45 * M_PI / 180));
    for (int r0 = 0; r0 < 3; ++r0)
        for (int c0 = 0; c0 < 3; ++c0) Ttrue(r0, c0) = Rt.at<double>(r0, c0);
    Ttrue(0, 3) = 0.02; Ttrue(1, 3) = -0.01; Ttrue(2, 3) = 0.6;

    BoardParams bp;
    bp.type = BoardType::Circles;
    bp.cols = 9; bp.rows = 6; bp.spacing = 20.0; bp.circleDiameter = 6.0;
    const double r = 0.003;
    const auto obj = boardObjectPoints(bp, 0.001);

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0, 0.08);
    std::vector<cv::Point2f> obs;
    for (const auto& c : obj)
        obs.push_back(projCentroid(c, r, Ttrue, K, dist) + cv::Point2f((float)noise(rng), (float)noise(rng)));

    // 迭代: 校正观测 -> PnP -> 用新位姿再校正
    cv::Matx44d T;
    solveBoardPose(obs, obj, intr, T);
    for (int it = 0; it < 5; ++it) {
        std::vector<cv::Point2f> adj = obs;
        double maxDelta = 0;
        for (size_t j = 0; j < obj.size(); ++j) {
            const auto cen = projCentroid(obj[j], r, T, K, dist);
            const auto cp = projPt(obj[j], T, K, dist);
            adj[j] = obs[j] - (cen - cp);
            maxDelta = std::max(maxDelta, (double)cv::norm(cen - cp));
        }
        cv::Matx44d T2;
        solveBoardPose(adj, obj, intr, T2);
        Eigen::Matrix3d Re, Rt2;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { Re(i, j) = T2(i, j); Rt2(i, j) = Ttrue(i, j); }
        const double er = std::acos(std::min(1.0, std::max(-1.0, ((Re.transpose() * Rt2).trace() - 1) / 2))) * 180 / M_PI;
        const double et = std::sqrt(std::pow(T2(0,3)-Ttrue(0,3),2)+std::pow(T2(1,3)-Ttrue(1,3),2)+std::pow(T2(2,3)-Ttrue(2,3),2)) * 1000;
        printf("iter %d: maxDelta=%.4f px, err=%.5f deg %.4f mm\n", it, maxDelta, er, et);
        T = T2;
    }
    return 0;
}
