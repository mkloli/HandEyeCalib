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
    std::vector<bool> outlier;     // 粗差判定(按对)
    std::vector<int> pairI, pairJ; // 该对的两个站位索引
    int nOutliers = 0;
    int nIter = 0;
};

// 联合平差: 输入与 solveHandEye 相同, 初值 X0(闭式解)
// cauchyParam: Cauchy 核尺度(平移 mm), 0=自动(取残差中位数*2.5)
// allPairs: true=全部 N(N-1)/2 对运动约束(默认, 精度更高)
RefineReport refineHandEye(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                           double cauchyParam = 0.0, bool allPairs = true);

// 粗差剔除 + 重解: 按站位聚合(一个坏站会污染多对), 迭代剔除
// threshRotDeg/threshTransMm: 单站残差阈值(该站参与所有对的中位数), <=0 时自动
struct OutlierResult {
    std::vector<int> keepIdx;   // 保留的站位索引(原始输入顺序)
    std::vector<int> outlierIdx;// 剔除的站位索引
    RefineReport final;
    // final 所用的站位子集 → 原始输入下标 的映射:
    // final.pairI/pairJ 是 final 子集内的下标, 经本映射还原到原始输入下标。
    // (子集不足 3 站时 final 回退为全体求解, 此时为恒等映射)
    std::vector<int> finalSrcIdx;
};
OutlierResult rejectOutliers(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                             double threshRotDeg = 0.0, double threshTransMm = 0.0,
                             bool allPairs = true);

// 锁定旋转模式(4轴 SCARA 等)的粗差剔除: 旋转固定为 Rfixed, 只在平移残差上
// 按站位聚合判定(该模式旋转残差恒为 0, 无判别力)。final 内 rmsTransMm 为
// 可观测子空间残差; outlierIdx/finalSrcIdx 语义同 rejectOutliers。
OutlierResult rejectOutliersFixedRotation(const HandEyeInput& in, bool eyeInHand,
                                          const cv::Matx33d& Rfixed,
                                          const Eigen::Vector3d& priorT,
                                          double threshTransMm = 0.0, bool allPairs = true);

} // namespace hc
