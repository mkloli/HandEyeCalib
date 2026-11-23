#pragma once
#include <hccore/Export.h>
// 标定板特征检测: 棋盘格亚像素角点 / 对称或交错圆点阵圆心
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace hc {

enum class BoardType { Chessboard, Circles };

struct BoardParams {
    BoardType type = BoardType::Chessboard;
    int cols = 9;              // 棋盘格: 内角点数; 圆点: 每行圆数
    int rows = 6;
    double spacing = 20.0;     // 棋盘格: 格边长mm; 圆点: 圆心距mm
    double circleDiameter = 5.0; // 圆直径mm (仅圆点板)
    // 圆点板是否交错(非对称): 相邻行错开半间距, 对应 OpenCV ASYMMETRIC_GRID。
    // 此时 cols = 每行圆点数(按 OpenCV 语义), rows = 行数, cols*rows = 总点数
    bool asymmetric = false;
    // 交错板行距 / 行内间距。spacing = 同一行相邻圆心距。
    // OpenCV 标准 asymmetric 板 objectPoints = ((2j + i%2)*s, i*s, 0): 行内间距 2s、行距 s, 即比值 0.5。
    // (旧注释写"OpenCV 惯例 1.0"有误; 填错 = 板 Y 向尺度错 2 倍, 内参各向异性、手眼平移系统偏差)
    double rowSpacingRatio = 0.5;
    // BlobDetector 参数(仅圆点板)
    double blobMinArea = 50.0;
    double blobMaxArea = 5000.0;
    double blobMinCircularity = 0.8;
    double blobMinConvexity = 0.9;
    double blobMinInertiaRatio = 0.5;
};

// 检测图像特征(亚像素像素坐标), 失败返回 false
HCCORE_API bool detectBoard(const cv::Mat& gray, const BoardParams& p, std::vector<cv::Point2f>& pts);

// 板坐标系下特征点的 3D 坐标(mm -> 内部转 m 由调用方处理), Z=0 平面
HCCORE_API std::vector<cv::Point3f> boardObjectPoints(const BoardParams& p, double unitScale);

// 圆点板圆半径(米)。配置里存的是"圆直径mm", 内部一律用米 → 必须走这个入口,
// 不要在调用处手写 diameter*0.001(那是直径当半径, 会让偏心校正越修越偏)
inline double circleRadiusMeters(const BoardParams& p) { return p.circleDiameter * 0.0005; }

// 点序对称候选: 检出顺序与模型编号只差一个"板内刚体变换"时(相机里还是那张板, 但检出的第 k 点被当成
// 模型的另一个点), 板位姿照样拟合得很好(重投影正常), 却把整站绕到了板系的另一个朝向 -> 手眼静默整体偏转。
// 网格自身的对称给出全部可能: 平面内 90°/180°/270° 旋转(方板) + 镜像(板上下/左右颠倒时检测遍历方向相反),
// 每个候选 S 都把模型点集映射回自身且 det(R)=+1; 错点序 <=> T_cb' = T_cb * S。
// 交错圆点板旋转/反转后不与自身重合, 返回空。unitScale 与 boardObjectPoints 一致(mm->m 传 0.001)。
struct BoardSymmetry {
    cv::Matx44d T;         // 板系 -> 板系 的刚体变换
    double rotDeg = 0;     // 平面内旋转角(deg, 逆时针)
    bool mirrored = false; // 叠加了平面内镜像(板相对相机上下/左右颠倒)
    std::string label;     // 中文描述(界面提示用)
};
HCCORE_API std::vector<BoardSymmetry> boardSymmetries(const BoardParams& p, double unitScale);

// 点序 180° 翻转对应的板系变换 F: 检出点序整体反转(第 k 点实为第 N-1-k 点) <=> T_cb' = T_cb * F。
// 就是 boardSymmetries 里的 180° 元素(自逆, 纠正时再右乘一次即可), 保留此接口兼容旧调用。
HCCORE_API bool boardFlipTransform(const BoardParams& p, double unitScale, cv::Matx44d& F);

// 可视化叠加: ok=绿框/红点; drawIndex=true 时给每个特征点标序号(核对检出顺序)
HCCORE_API void drawBoard(cv::Mat& img, const std::vector<cv::Point2f>& pts, bool ok, bool drawIndex = false);

} // namespace hc
