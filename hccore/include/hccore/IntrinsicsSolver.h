#pragma once
#include <hccore/Export.h>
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
// circleBoard=true 时做圆点板偏心透视校正迭代(circleRadius: 米)
HCCORE_API std::vector<double> calibrateIntrinsics(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                        const std::vector<std::vector<cv::Point3f>>& objectPoints,
                                        const cv::Size& imageSize, Intrinsics& intr,
                                        bool circleBoard = false, double circleRadius = 0.0);

// 已知内参(通常来自相机 SDK)时只估畸变: K 固定, 只解放大率/畸变系数
// 用于"内参已知但畸变未知"的工业相机: 20 个视角就能稳定估出 k1/k2/p1/p2。
// 返回重投影 rms(px); intr.K 保持传入值, intr.dist 为估计结果
HCCORE_API double calibrateDistortion(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                          const std::vector<std::vector<cv::Point3f>>& objectPoints,
                          const cv::Size& imageSize, const cv::Mat& K, Intrinsics& intr);

// PnP 求板位姿 cam->board (平移单位同 objectPoints)
HCCORE_API bool solveBoardPose(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                    const Intrinsics& intr, cv::Matx44d& T_cb);

// 圆点板偏心透视校正: 透视下投影椭圆质心 != 圆心投影.
// 用位姿初值 T_cb 投影每个圆(边界采样)取椭圆质心, 修正量 = 圆心投影 - 椭圆质心,
// 修正观测点后重解位姿, 迭代至修正量收敛. corrected 供重投影误差计算使用.
HCCORE_API bool correctCircleEccentricity(const std::vector<cv::Point2f>& obsCentroids,
                               const std::vector<cv::Point3f>& circleCenters,
                               double circleRadius,          // 米
                               const Intrinsics& intr,
                               cv::Matx44d& T_cb,            // in: 初值, out: 校正后位姿
                               std::vector<cv::Point2f>& corrected,
                               int maxIter = 5);

// 重投影误差
HCCORE_API double reprojectionError(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                         const Intrinsics& intr, const cv::Matx44d& T_cb);

} // namespace hc
