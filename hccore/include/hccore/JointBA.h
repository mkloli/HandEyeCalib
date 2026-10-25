#pragma once
#include <hccore/Export.h>
// 联合光束法平差(可选精化): 手眼X + 内参 + 各站板位姿 全参数联合优化重投影误差
#include <hccore/HandEyeSolvers.h>
#include <hccore/IntrinsicsSolver.h>
#include <vector>

namespace hc {

struct JointBaResult {
    bool ok = false;
    std::string error;
    cv::Matx44d handEye;            // 优化后手眼
    cv::Mat K;                       // 优化后内参 (3x3 CV_64F)
    cv::Mat dist;                    // 优化后畸变 (1xk CV_64F)
    std::vector<cv::Matx44d> boards; // 各站板位姿 cam->board (优化后)
    double rmsBefore = 0;            // 优化前重投影 rms (px)
    double rmsAfter = 0;             // 优化后重投影 rms (px)
    int nIter = 0;
    // 每站机器人位姿修正量统计(M3): BA 吸收的机器人重复定位误差, mm/deg
    double dGmaxTransMm = 0;         // 最大平移修正
    double dGmaxRotDeg = 0;          // 最大旋转修正
    double dGrmsTransMm = 0;         // 平移修正 rms
};

// 联合 BA (2D 路径):
//   参数: 手眼(6: wr3+tr3) + 内参(fx,fy,cx,cy,k1,k2,p1,p2,k3) + 每站板位姿(6)
//   观测: 每站特征点像素坐标, 机器人位姿(作为约束把手眼与板位姿耦合)
//   残差: 特征重投影误差(px); 机器人位姿不进残差(与现有 Refiner 一致的定位)
// intr: 内参初值(必须 valid, dist 支持 5 参数)
// X0: 手眼初值(闭式解或 Refiner 结果)
// stations: 机器人位姿(base->flange) 与图像特征
// boardPts: 板系特征点(米)
// optimizeIntr: 是否同时优化内参(若站位 <15 建议关, 病态)
// cauchyParam: 鲁棒核尺度(px), 0=自动
HCCORE_API JointBaResult jointBundleAdjust(const Intrinsics& intr,
                                const cv::Matx44d& X0,
                                const std::vector<cv::Matx44d>& gripper2base,
                                const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                const std::vector<cv::Point3f>& boardPts,
                                bool eyeInHand,
                                bool optimizeIntr = true,
                                double cauchyParam = 0.0);

} // namespace hc
