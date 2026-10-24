#pragma once
// 相机内参标定(张正友)与位姿求解封装
#include <opencv2/core.hpp>

namespace hc {

struct Intrinsics {
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F); // 内参
    cv::Mat dist;                           // 畸变系数
    double rms = 0.0;                       // 重投影rms
    cv::Size imageSize{ 0, 0 };
    bool valid = false;
};

// 多视角标定; 返回每图重投影误差, rms 存入 intr
std::vector<double> calibrateIntrinsics(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                        const std::vector<std::vector<cv::Point3f>>& objectPoints,
                                        const cv::Size& imageSize, Intrinsics& intr);

// PnP 求板位姿 cam->board (平移单位同 objectPoints)
bool solveBoardPose(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                    const Intrinsics& intr, cv::Matx44d& T_cb);

// 重投影误差
double reprojectionError(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                         const Intrinsics& intr, const cv::Matx44d& T_cb);

} // namespace hc
