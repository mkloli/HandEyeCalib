#pragma once
// 手眼标定求解: 封装 cv::calibrateHandEye 的 Tsai/Park/Horaud 三解交叉验证
// 输入单位: m (内部 OpenCV 一致)
#include <opencv2/core.hpp>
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
    std::vector<double> pairRotDeg;   // 每相邻对旋转残差
    std::vector<double> pairTransMm;  // 每相邻对平移残差
};

// mode: true=眼在手上, false=眼在手外
HandEyeReport solveHandEye(const HandEyeInput& in, bool eyeInHand);

// 可观测性: 旋转轴分布 (奇异值条件数), 返回 false 表示病态
struct ObservabilityResult {
    bool ok = false;
    double cond = 0;             // 旋转轴矩阵条件数
    double rotCoverageDeg = 0;   // 相邻位姿旋转覆盖最大角(deg)
    std::string advice;
};
ObservabilityResult checkObservability(const HandEyeInput& in);
