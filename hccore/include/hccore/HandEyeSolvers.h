#pragma once
#include <hccore/Export.h>
// 手眼标定求解: 封装 cv::calibrateHandEye 的 Tsai/Park/Horaud 三解交叉验证
// 输入单位: m (内部 OpenCV 一致)
#include <opencv2/core.hpp>
#include <Eigen/Dense>
#include <algorithm>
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
HCCORE_API HandEyeReport solveHandEye(const HandEyeInput& in, bool eyeInHand, bool allPairs = true);

// ---- 单轴标定（桁架/4 轴等只有一个回转自由度、相机随机床回转机构的机构）----
// 数学依据：只有绕单一轴旋转时，AX=XB 的旋转部分退化为「R_X 绕该轴的转角不可观」，
// 真正的安装旋转只能由纯平移站位（|Δθ_R|<0.02°）的平移向量对应解出：R_X·t_B = t_A。
// 步骤：①纯平移对做 Wahba/Kabsch 求 R；②全站位只精解 4 个参数（绕 axis 角 + 3 个平移）。
// 纯平移对 <2 组或平移向量共线 -> 报错不出解（不静默给病态解）。
// 单位：入参 gripper2base/target2cam 为 m（hccore 历史约定），报告里的 rms/不确定度一律 mm、deg；
//       T 本身仍按 m 输出，UI 层负责 ×1000 转 mm 显示。
struct SingleAxisReport {
    bool ok = false;
    std::string error;
    cv::Matx44d T;                // 眼在手上 cam->flange；眼在手外 cam->base（单位 m）
    double axisAngleDeg = 0;      // R 绕 axis 的安装角（带符号，deg）
    double rmsTransMm = 0;        // 逐站一致性平移 rms（mm）
    double rmsRotDeg = 0;         // 逐站一致性旋转 rms（deg）
    double looTransMm = 0;        // 留一法平移不确定度：去掉单站后解的最大平移差（mm）
    double looRotDeg = 0;         // 留一法旋转不确定度（deg）
    int nStations = 0;
    int nTranslationPairs = 0;
    Eigen::Vector3d estimatedAxis = Eigen::Vector3d::Zero(); // 由旋转对估计的回转轴(法兰系)
    double axisDevDeg = -1;       // 输入 axis 与估计轴夹角(deg), -1=无有效旋转对
    std::string warning;          // 非致命告警(如回转轴偏差过大)
    std::vector<double> stationTransMm; // 每站偏离均值（mm）
    std::vector<double> stationRotDeg;  // 每站偏离均值（deg）
};
// axis: 机构回转轴方向（法兰/基座系，内部归一化）。priorT: 不可观平移分量的先验（m）。
HCCORE_API SingleAxisReport solveSingleAxis(const HandEyeInput& in, bool eyeInHand,
                                           const Eigen::Vector3d& axis,
                                           const Eigen::Vector3d& priorT = Eigen::Vector3d::Zero(),
                                           bool allPairs = true);

// 从站位列表中挑出"有效"(检测OK+有位姿)的站位, 并给出它们在原始列表中的下标
// srcIdx[筛选后下标] = 原始站位下标。UI 侧必须用这个映射把求解/剔除结果还原到工程站位,
// 否则"有一站检测失败"时索引整体错位 → 删错站位、残差表对错。
HCCORE_API HandEyeInput pickStations(const std::vector<cv::Matx44d>& gripper2base,
                          const std::vector<cv::Matx44d>& target2cam,
                          const std::vector<bool>& valid,
                          std::vector<int>& srcIdx);

// 锁定相机安装旋转, 只解平移(平面/少轴标定, 如 4 轴 SCARA 只有 Rz 旋转)
// 数学依据: 少轴机械臂旋转轴单一 -> 手眼旋转不可观(圆转任意角度结果一致), 但平移可观.
// Rfixed: 相机安装旋转(眼在手上 cam->末端法兰); 常见 "光轴与 Rz 平行" 取单位阵或对应俯视的固定旋转.
struct FixedRotationResult {
    bool ok = false;
    std::string error;
    cv::Matx44d T;          // 旋转 = Rfixed, 平移由最小二乘解出
    double rmsTransMm = 0;  // 可观测子空间的平移残差 rms
    int nPairs = 0;
    int rank = 0;           // 平移方程有效秩(3=全可观; 2=沿旋转轴不可观, 该分量置 0)
    std::vector<Eigen::Vector3d> unobservableDirs; // 不可观方向(基坐标系, 已归一化)
};
HCCORE_API FixedRotationResult solveTranslationWithFixedRotation(const HandEyeInput& in, bool eyeInHand,
                                                       const cv::Matx33d& Rfixed, bool allPairs = true,
                                                       const Eigen::Vector3d& priorT = Eigen::Vector3d::Zero());

// 位姿-图像错位自检: 现场最常见的人为错误是位姿与站位整体错开 1~2 站
// (少拍/多拍一张), 后果是静默出错(不报错、残差普遍偏大、结果整体偏移)。
// 原理: 错位数据对任何 X 都无法同时满足全部运动约束 → 把位姿整体平移
// delta 站再重解, 若某个 delta 的残差 rms 显著更低, 即可判定错位方向。
// suspicious(): bestDelta != 0 且 baseRms > 2*bestRms 时应向用户告警。
struct AlignmentCheckResult {
    bool ok = false;
    int bestDelta = 0;               // 残差最低的整体偏移(-2..+2; 正=位姿需整体前移)
    double baseRms = 0;              // delta=0 的平移残差 rms (mm)
    double bestRms = 0;              // 最佳 delta 的平移残差 rms (mm)
    std::vector<double> rmsByDelta;  // delta=-2..+2 依次对应的 rms (mm), 不可行为 -1
    bool suspicious() const
    { return ok && bestDelta != 0 && baseRms > 2.0 * std::max(bestRms, 1e-9); }
};
HCCORE_API AlignmentCheckResult checkPoseAlignment(const HandEyeInput& in, bool eyeInHand, bool allPairs = true);

// 可观测性: 旋转轴分布 (奇异值条件数), 返回 false 表示病态
struct ObservabilityResult {
    bool ok = false;
    double cond = 0;             // 旋转轴矩阵条件数
    double rotCoverageDeg = 0;   // 相邻位姿旋转覆盖最大角(deg)
    bool singleAxis = false;     // 所有旋转轴平行(SCARA/xyzrz): 应改走 solveSingleAxis
    Eigen::Vector3d dominantAxis = Eigen::Vector3d::UnitZ(); // 单轴时估计的回转轴(法兰系), 可作 solveSingleAxis 的 axis
    std::string advice;
};
HCCORE_API ObservabilityResult checkObservability(const HandEyeInput& in);

// 逐站误差(与原标定软件"数据误差"同口径): 眼在手上时 base->board = G_i*X*T_cb 应恒定,
// 眼在手外时 flange->board = G_i^-1*X*T_cb 应恒定; 偏离均值的量就是每站误差
// 注意: 与 solveHandEye 的逐对 AX=XB 残差口径不同(后者被力臂放大), 不要直接比
struct StationErrorStat {
    bool ok = false;
    double meanTransMm = 0;
    double maxTransMm = 0;
    double meanRotDeg = 0;
    double maxRotDeg = 0;
    std::vector<double> transMm;
    std::vector<double> rotDeg;
};
HCCORE_API StationErrorStat stationErrors(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X);

// 点序自检与纠正(不依赖手眼 X):
// AX=XB 中 A 与 B 互为共轭, 转角必相等: angle(G_i^-1 G_j) == angle(C_i C_j^-1)。
// 某站点序错 => C_j 变为 C_j*S(S 为板内对称变换, 见 boardSymmetries), 含该站的所有对转角对不上
// (方板 90° 错序差约 90°; 180°/镜像在纯平移对上差约 180°)。
// 逐站比较"保持 / 右乘某个候选"下与其它站的转角一致性(中位数), 显著更好才改; 多轮贪心避免互相带偏。
// in.target2cam 被就地纠正。
struct OrderFlipResult {
    bool ok = false;
    std::vector<int> flipped;          // 被纠正的站位下标(in 内下标)
    std::vector<double> costBeforeDeg; // 每站纠正前转角不一致度(中位数, deg)
    std::vector<double> costAfterDeg;  // 每站纠正后
    std::vector<int> appliedCand;      // 每站实际施加的候选下标(-1 = 未改; 多候选版填写)
};
// 单候选(180° 翻转, 兼容旧接口): 与多候选版同源; 若被改的站过半则整体取反(保持多数站原始点序)
HCCORE_API OrderFlipResult fixBoardOrderFlips(HandEyeInput& in, bool eyeInHand, const cv::Matx44d& F);
// 多候选(方板 90°/270°、镜像): 逐站从 candidates 中选, 元素取自 boardSymmetries 的 T
HCCORE_API OrderFlipResult fixBoardOrderFlips(HandEyeInput& in, bool eyeInHand,
                                              const std::vector<cv::Matx44d>& candidates);
