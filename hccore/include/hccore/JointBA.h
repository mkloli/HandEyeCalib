#pragma once
#include <hccore/Export.h>
// 联合光束法平差(可选精化): 手眼X + 内参 + 各站板位姿 + 各站机器人位姿小修正 联合优化
#include <hccore/HandEyeSolvers.h>
#include <hccore/IntrinsicsSolver.h>
#include <string>
#include <vector>

namespace hc {

struct JointBaResult {
    bool ok = false;
    std::string error;
    cv::Matx44d handEye;            // 优化后手眼
    cv::Mat K;                       // 优化后内参 (3x3 CV_64F)
    cv::Mat dist;                    // 优化后畸变 (1x5 CV_64F: k1 k2 p1 p2 k3)
    std::vector<cv::Matx44d> boards; // 各站板位姿 cam->board (优化后)
    double rmsBefore = 0;            // 优化前重投影 rms (px)
    double rmsAfter = 0;             // 优化后重投影 rms (px)
    int nIter = 0;
    // 每站机器人位姿修正量统计(M3): BA 吸收的机器人重复定位误差, mm/deg
    double dGmaxTransMm = 0;         // 最大平移修正
    double dGmaxRotDeg = 0;          // 最大旋转修正
    double dGrmsTransMm = 0;         // 平移修正 rms
    // 少轴锁定信息(报告用)
    int nParam = 0;                  // 实际优化参数个数
    int nLockedTransDirs = 0;        // 被锁定(取初值)的手眼平移方向数
    bool handEyeRotLocked = false;   // 手眼旋转是否被锁定
    double timeMs = 0;               // 耗时
};

// 联合 BA 选项
struct JointBaOptions {
    bool optimizeIntr = true;     // 同时优化内参 fx fy cx cy k1 k2 p1 p2 (k3 固定参与投影); 站位 <10 自动关
    double cauchyParam = 0.0;     // 重投影鲁棒核尺度(px), 0=自动
    // 少轴机构(SCARA / xyzrz / 桁架): 手眼部分自由度严格不可观, 必须锁定, 否则会被噪声/正则驱动成任意值。
    // 单轴模式: lockedTransDirs = {回转轴}; 锁定旋转模式: lockHandEyeRotation = true + {回转轴}。
    // 方向的坐标系与 solveSingleAxis 的 axis 一致: 眼在手上为法兰系, 眼在手外为基座系。
    bool lockHandEyeRotation = false;              // 锁定手眼旋转(保持 X0 的旋转)
    std::vector<Eigen::Vector3d> lockedTransDirs;  // 锁定的手眼平移方向(保持 X0 在这些方向上的分量)
};

// 联合 BA (2D 路径):
//   参数: 手眼(旋转3 + 平移, 扣除锁定项) + 内参(可选 8) + 每站板位姿(6) + 每站机器人位姿修正(6, 带先验正则)
//   残差: 特征重投影误差(px, Cauchy 核) + 手眼链一致性(全连接对, Cauchy 核) + 机器人修正正则
//   求解: LM + 稀疏数值雅可比(每个参数只重算受影响的残差块), 正规方程稠密 LDLT
// intr: 内参初值(必须 valid, dist 支持 5 参数)
// X0: 手眼初值(闭式解 / 单轴解 / Refiner 结果); 锁定分量保持 X0 的值
// boardPts: 板系特征点(米), 与 imagePoints[s] 按下标一一对应(可只用前 n 个)
HCCORE_API JointBaResult jointBundleAdjust(const Intrinsics& intr,
                                           const cv::Matx44d& X0,
                                           const std::vector<cv::Matx44d>& gripper2base,
                                           const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                           const std::vector<cv::Point3f>& boardPts,
                                           bool eyeInHand,
                                           const JointBaOptions& opt);

// 兼容旧接口(全 6 自由度, 不锁定)
HCCORE_API JointBaResult jointBundleAdjust(const Intrinsics& intr,
                                           const cv::Matx44d& X0,
                                           const std::vector<cv::Matx44d>& gripper2base,
                                           const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                           const std::vector<cv::Point3f>& boardPts,
                                           bool eyeInHand,
                                           bool optimizeIntr = true,
                                           double cauchyParam = 0.0);

} // namespace hc
