#pragma once
// 手眼联合平差: 全站位 LM + Cauchy 鲁棒核 + 粗差剔除
#include "HandEyeSolvers.h"
#include <vector>

namespace hc {

struct RefineReport {
    bool ok = false;
    std::string error;
    cv::Matx44d T;                 // 平差后手眼
    double rmsRotDeg = 0;          // 全体残差 rms
    double rmsTransMm = 0;
    std::vector<double> rotDeg;    // 每对旋转残差
    std::vector<double> transMm;   // 每对平移残差
    std::vector<double> weight;    // 鲁棒核后权重(剔除标记: <0.5)
    std::vector<bool> outlier;     // 粗差判定
    int nOutliers = 0;
    int nIter = 0;
};

// 联合平差: 输入与 solveHandEye 相同, 初值 X0(闭式解)
// cauchyParam: Cauchy 核尺度(平移 mm), 0=自动(取残差中位数*2.5)
RefineReport refineHandEye(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                           double cauchyParam = 0.0);

// 粗差剔除 + 重解: 返回剔除后的站位索引(原始输入顺序), 以及重平差结果
// threshRotDeg/threshTransMm: 单对残差阈值, <=0 时用中位数*3 (MAD 风格自动)
struct OutlierResult {
    std::vector<int> keepIdx;   // 保留的增量对索引(0-based, 对应原相邻对)
    std::vector<int> outlierIdx;
    RefineReport final;
};
OutlierResult rejectOutliers(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                             double threshRotDeg = 0.0, double threshTransMm = 0.0);

} // namespace hc
