#pragma once
#include <hccore/Export.h>
// 手眼联合平差: 全站位 LM + Cauchy 鲁棒核 + 粗差剔除
#include <hccore/HandEyeSolvers.h>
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
    // 不确定度(收敛处 J^T J 反演): 旋转各轴 1σ(deg), 平移各分量 1σ(mm), 95% 置信半径
    // sigmaR/sigmaT 为对角开方; k95 = 2.45(3 自由度 chi2 95% 的 sqrt)。病态时 sigma=-1
    // 注意: 全连接对残差强相关, 解析式只能给"条件协方差"下界; 对外承诺精度
    // 用 looEstimateSigma() 的留一经验值
    double sigmaRotDeg[3] = { -1, -1, -1 };
    double sigmaTransMm[3] = { -1, -1, -1 };
    double sigmaRot95Deg = -1;     // 旋转 95% 置信半径(角)
    double sigmaTrans95Mm = -1;    // 平移 95% 置信球半径
};

// 留一交叉验证经验不确定度: 依次去掉每站重解(闭式+鲁棒平差),
// 解的散布即经验 sigma。比 J^T J 解析式诚实(后者在相关残差下低估数百倍)。
// 返回 1σ 平移(mm)/旋转(deg); 站位 <6 时返回 -1(每站影响太大, 估计不稳)。
HCCORE_API void looEstimateSigma(const HandEyeInput& in, bool eyeInHand, bool allPairs,
                      double& sigmaTransMm, double& sigmaRotDeg);

// 联合平差: 输入与 solveHandEye 相同, 初值 X0(闭式解)
// cauchyParam: Cauchy 核尺度(平移 mm), 0=自动(取残差中位数*2.5)
// allPairs: true=全部 N(N-1)/2 对运动约束(默认, 精度更高)
HCCORE_API RefineReport refineHandEye(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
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
HCCORE_API OutlierResult rejectOutliers(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                             double threshRotDeg = 0.0, double threshTransMm = 0.0,
                             bool allPairs = true);

// 锁定旋转模式(4轴 SCARA 等)的粗差剔除: 旋转固定为 Rfixed, 只在平移残差上
// 按站位聚合判定(该模式旋转残差恒为 0, 无判别力)。final 内 rmsTransMm 为
// 可观测子空间残差; outlierIdx/finalSrcIdx 语义同 rejectOutliers。
HCCORE_API OutlierResult rejectOutliersFixedRotation(const HandEyeInput& in, bool eyeInHand,
                                          const cv::Matx33d& Rfixed,
                                          const Eigen::Vector3d& priorT,
                                          double threshTransMm = 0.0, bool allPairs = true);

} // namespace hc
