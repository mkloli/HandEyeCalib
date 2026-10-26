#pragma once
#include <hccore/Export.h>
// 标定板特征检测: 棋盘格亚像素角点 / 对称或交错圆点阵圆心
#include <opencv2/core.hpp>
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
    // 交错板行距 / 行内间距 (OpenCV 惯例是 1.0; 实测偏心板常见 0.5)
    double rowSpacingRatio = 1.0;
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

// 可视化叠加: ok=绿框/红点; drawIndex=true 时给每个特征点标序号(核对检出顺序)
HCCORE_API void drawBoard(cv::Mat& img, const std::vector<cv::Point2f>& pts, bool ok, bool drawIndex = false);

} // namespace hc
