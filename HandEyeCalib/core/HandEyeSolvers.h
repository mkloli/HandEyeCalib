#pragma once
// 手眼标定求解: 封装 cv::calibrateHandEye 的 Tsai/Park/Horaud 三解交叉验证
// 输入单位: m (内部 OpenCV 一致)
#include <opencv2/core.hpp>
#include <Eigen/Dense>
#include <vector>

enum class HandEyeMethod { Tsai, Park, Horaud };

struct HandEyeInput {
    std::vector<cv::Matx44d> gripper2base; // 机器人位姿 base<-flange
    std::vector<cv::Matx44d> target2cam;   // 板位姿 cam<-board
};

struct HandEyeReport {
    cv::Matx44d T;          // 眼在手上: cam->flange; 眼在手外: cam->base
    bool ok = false;
    std::string error;
    // 三解一致性
    double spreadRotDeg = 0;  // 三种方法旋转解最大差(deg)
    double spreadTransMm = 0; // 平移最大差(mm)
    // 残差统计(逐对 AX-XB)
    double rmsRotDeg = 0;
    double rmsTransMm = 0;
    std::vector<double> pairRotDeg;   // 每对旋转残差
    std::vector<double> pairTransMm;  // 每对平移残差
    std::vector<int> pairI, pairJ;    // 该对对应的两个站位索引(allPairs 时 i<j)
};

// mode: true=眼在手上, false=眼在手外
// allPairs: true=用全部 N(N-1)/2 对运动约束(精度更高, 默认); false=仅相邻 N-1 对(兼容旧行为)
HandEyeReport solveHandEye(const HandEyeInput& in, bool eyeInHand, bool allPairs = true);

// 从站位列表中挑出"有效"(检测OK+有位姿)的站位, 并给出它们在原始列表中的下标
// srcIdx[筛选后下标] = 原始站位下标。UI 侧必须用这个映射把求解/剔除结果还原到工程站位,
// 否则"有一站检测失败"时索引整体错位 → 删错站位、残差表对错。
HandEyeInput pickStations(const std::vector<cv::Matx44d>& gripper2base,
                          const std::vector<cv::Matx44d>& target2cam,
                          const std::vector<bool>& valid,
                          std::vector<int>& srcIdx);

// 锁定相机安装旋转, 只解平移(平面/少轴标定, 如 4 轴 SCARA 只有 Rz 旋转)
// 数学依据: 少轴机械臂旋转轴单一 -> 手眼旋转不可观(圆转任意角度结果一致), 但平移可观.
// Rfixed: 相机相对法兰的安装旋转(法兰系下相机姿态); 常见 "光轴与 Rz 平行" 取单位阵或对应俯视的固定旋转.
struct FixedRotationResult {
    bool ok = false;
    std::string error;
    cv::Matx44d T;          // 旋转 = Rfixed, 平移由最小二乘解出
    double rmsTransMm = 0;  // 可观测子空间的平移残差 rms
    int nPairs = 0;
    int rank = 0;           // 平移方程有效秩(3=全可观; 2=沿旋转轴不可观, 该分量置 0)
    std::vector<Eigen::Vector3d> unobservableDirs; // 不可观方向(基坐标系, 已归一化)
};
FixedRotationResult solveTranslationWithFixedRotation(const HandEyeInput& in, bool eyeInHand,
                                                      const cv::Matx33d& Rfixed, bool allPairs = true,
                                                      const Eigen::Vector3d& priorT = Eigen::Vector3d::Zero());

// 可观测性: 旋转轴分布 (奇异值条件数), 返回 false 表示病态
struct ObservabilityResult {
    bool ok = false;
    double cond = 0;             // 旋转轴矩阵条件数
    double rotCoverageDeg = 0;   // 相邻位姿旋转覆盖最大角(deg)
    std::string advice;
};
ObservabilityResult checkObservability(const HandEyeInput& in);
