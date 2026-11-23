#pragma once
#include <hccore/Export.h>
// 相机内参标定(张正友)与位姿求解封装
#include <hccore/BoardDetector.h>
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
// circleBoard=true 时做圆点板偏心透视校正迭代(circleRadius: 米): 标定 -> 偏心校正 -> 重标定
// fixK3: 默认固定 k3=0 (普通工业镜头 + 少视角时 k3 易与 k1/k2 耦合过拟合); 广角镜头置 false
HCCORE_API std::vector<double> calibrateIntrinsics(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                        const std::vector<std::vector<cv::Point3f>>& objectPoints,
                                        const cv::Size& imageSize, Intrinsics& intr,
                                        bool circleBoard = false, double circleRadius = 0.0,
                                        bool fixK3 = true);

// 已知内参(通常来自相机 SDK)时只估畸变: K 固定, 只解放大率/畸变系数
// 用于"内参已知但畸变未知"的工业相机: 20 个视角就能稳定估出 k1/k2/p1/p2。
// 返回重投影 rms(px); intr.K 保持传入值, intr.dist 为估计结果
HCCORE_API double calibrateDistortion(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                          const std::vector<std::vector<cv::Point3f>>& objectPoints,
                          const cv::Size& imageSize, const cv::Mat& K, Intrinsics& intr,
                          bool fixK3 = true);

// PnP 求板位姿 cam->board (平移单位同 objectPoints); ITERATIVE / EPnP 两路, 只接受板在相机前方且重投影最小的解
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

// 交错圆点板行距比自检: 对每个候选比值(自动含当前配置值)按板模型重算, 比较重投影 rms(px)。
// 平面点 Y 向拉伸在单张图里可被单应吸收, 但在 "K 已知的 PnP" 或 "多视角联合标定" 下吸收不了 -> rms 显著变大。
// knownIntrinsics=true: 用 intr 做逐站 PnP; false: 每个候选重新做多视角内参标定(固定 k3, 不做偏心校正, 仅用于判别)。
struct RowRatioCheck {
    bool ok = false;
    double bestRatio = 0;
    double bestRmsPx = -1;
    double currentRmsPx = -1;      // 当前配置比值的 rms
    std::vector<double> ratios;
    std::vector<double> rmsPx;     // 与 ratios 对应; <0 = 该候选失败
};
HCCORE_API RowRatioCheck checkAsymmetricRowRatio(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                                 const BoardParams& p, const Intrinsics& intr,
                                                 bool knownIntrinsics, const cv::Size& imageSize,
                                                 const std::vector<double>& candidates = { 0.5, 1.0 });

} // namespace hc
