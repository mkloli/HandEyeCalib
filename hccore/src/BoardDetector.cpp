#include <hccore/BoardDetector.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>

namespace hc {

bool detectBoard(const cv::Mat& input, const BoardParams& p, std::vector<cv::Point2f>& pts)
{
    pts.clear();
    if (input.empty() || p.cols < 2 || p.rows < 2) return false;
    // 统一为 8 位单通道: 彩色/16 位图直接喂 findChessboardCorners/cornerSubPix 会失败或结果异常
    cv::Mat gray = input;
    if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    else if (gray.channels() == 4) cv::cvtColor(gray, gray, cv::COLOR_BGRA2GRAY);
    if (gray.depth() != CV_8U) {
        double mn, mx;
        cv::minMaxLoc(gray, &mn, &mx);
        gray.convertTo(gray, CV_8U, mx > mn ? 255.0 / (mx - mn) : 1.0, mx > mn ? -mn * 255.0 / (mx - mn) : 0.0);
    }
    if (p.type == BoardType::Chessboard) {
        cv::Size sz(p.cols, p.rows);
        int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
        if (!cv::findChessboardCorners(gray, sz, pts, flags))
            return false;
        if (pts.size() != static_cast<size_t>(sz.area())) return false;
        // 自适应亚像素窗口: 固定 11 (覆盖 23px) 在格子 <25px 时会吃到相邻角点, 结果被拉偏。
        // 取相邻角点(行内/列间)最小像素间距的 0.4 倍, 限制在 [3, 11]
        double minD = 1e9;
        for (int r = 0; r < p.rows; ++r)
            for (int c = 0; c < p.cols; ++c) {
                const cv::Point2f& a = pts[r * p.cols + c];
                if (c + 1 < p.cols) minD = std::min(minD, (double)cv::norm(a - pts[r * p.cols + c + 1]));
                if (r + 1 < p.rows) minD = std::min(minD, (double)cv::norm(a - pts[(r + 1) * p.cols + c]));
            }
        const int win = std::max(3, std::min(11, (int)std::floor(minD * 0.4)));
        cv::cornerSubPix(gray, pts, cv::Size(win, win), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 60, 1e-4));
        return true;
    }
    // 圆点阵
    // 两套 BlobDetector 参数: 先用配置值(严格), 失败再用宽松档(暗图/低对比实测需要),
    // 极性强弱(白点黑底 / 黑点白底)也各试一遍, 取能成网格的那个
    cv::SimpleBlobDetector::Params bpStrict;
    bpStrict.filterByArea = true;
    bpStrict.minArea = (float)p.blobMinArea;
    bpStrict.maxArea = (float)p.blobMaxArea;
    bpStrict.filterByCircularity = true;
    bpStrict.minCircularity = (float)p.blobMinCircularity;
    bpStrict.filterByConvexity = true;
    bpStrict.minConvexity = (float)p.blobMinConvexity;
    bpStrict.filterByInertia = true;
    bpStrict.minInertiaRatio = (float)p.blobMinInertiaRatio;
    bpStrict.filterByColor = true;

    cv::SimpleBlobDetector::Params bpLoose = bpStrict;
    bpLoose.minThreshold = 10;   // 工业暗场图灰度低, 默认 50 会漏点
    bpLoose.thresholdStep = 5;
    bpLoose.minArea = 40.0f;
    bpLoose.maxArea = std::max((float)p.blobMaxArea, 8000.0f);
    bpLoose.minCircularity = 0.7f;
    bpLoose.minConvexity = 0.8f;
    bpLoose.minInertiaRatio = 0.4f;

    cv::Size sz(p.cols, p.rows);
    for (const auto& bp : { bpStrict, bpLoose }) {
        for (int polarity : { 255, 0 }) {
            cv::SimpleBlobDetector::Params cur = bp;
            cur.blobColor = (uchar)polarity;
            cv::Ptr<cv::Feature2D> det = cv::SimpleBlobDetector::create(cur);
            // 交错板必须不带 CLUSTERING(聚类会把交错排布归错), 对称板聚类更稳
            std::vector<int> flagList;
            if (p.asymmetric)
                flagList = { cv::CALIB_CB_ASYMMETRIC_GRID };
            else
                flagList = { cv::CALIB_CB_SYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING,
                             cv::CALIB_CB_SYMMETRIC_GRID };
            for (int flags : flagList) {
                pts.clear();
                if (cv::findCirclesGrid(gray, sz, pts, flags, det) &&
                    pts.size() == static_cast<size_t>(sz.area()))
                    return true;
            }
        }
    }
    pts.clear();
    return false;
}

std::vector<cv::Point3f> boardObjectPoints(const BoardParams& p, double unitScale)
{
    std::vector<cv::Point3f> obj;
    obj.reserve((size_t)p.cols * p.rows);
    if (p.asymmetric) {
        // 交错板: 奇数行沿 x 偏半个间距; 行距 = spacing * rowSpacingRatio
        for (int r = 0; r < p.rows; ++r)
            for (int c = 0; c < p.cols; ++c) {
                const double x = (2.0 * c + (r & 1)) * p.spacing * 0.5;
                const double y = r * p.spacing * p.rowSpacingRatio;
                obj.emplace_back((float)(x * unitScale), (float)(y * unitScale), 0.f);
            }
        return obj;
    }
    for (int r = 0; r < p.rows; ++r)
        for (int c = 0; c < p.cols; ++c)
            obj.emplace_back((float)(c * p.spacing * unitScale), (float)(r * p.spacing * unitScale), 0.f);
    return obj;
}

std::vector<BoardSymmetry> boardSymmetries(const BoardParams& p, double unitScale)
{
    std::vector<BoardSymmetry> out;
    if (p.type == BoardType::Circles && p.asymmetric) return out; // 交错板: 旋转/反转后不与自身重合
    if (p.cols < 2 || p.rows < 2) return out;
    const double W = (p.cols - 1) * p.spacing * unitScale;
    const double H = (p.rows - 1) * p.spacing * unitScale;
    auto add = [&](const cv::Matx44d& M, double deg, bool mir, const char* label) {
        BoardSymmetry s;
        s.T = M; s.rotDeg = deg; s.mirrored = mir; s.label = label;
        out.push_back(s);
    };
    // 180°: (x,y) -> (W-x, H-y), 任意矩形网格都成立(点 k 与点 N-1-k 互换); 自逆
    {
        cv::Matx44d F = cv::Matx44d::eye();
        F(0, 0) = -1; F(1, 1) = -1; F(0, 3) = W; F(1, 3) = H;
        add(F, 180.0, false, "平面内转 180°");
    }
    // 镜像: 检测遍历方向与模型相反(板在画面里上下/左右颠倒); 平面内反射 + z 反向 = det(R)=+1 的刚体变换
    {
        cv::Matx44d M = cv::Matx44d::eye();
        M(1, 1) = -1; M(2, 2) = -1; M(1, 3) = H;
        add(M, 0.0, true, "上下镜像");
    }
    {
        cv::Matx44d M = cv::Matx44d::eye();
        M(0, 0) = -1; M(2, 2) = -1; M(0, 3) = W;
        add(M, 0.0, true, "左右镜像");
    }
    // 方板(cols==rows): 另有 90°/270° 旋转与两条对角线镜像
    if (p.cols == p.rows) {
        cv::Matx44d R90 = cv::Matx44d::eye();            // (x,y) -> (W-y, x)
        R90(0, 0) = 0; R90(0, 1) = -1; R90(0, 3) = W;
        R90(1, 0) = 1; R90(1, 1) = 0;  R90(1, 3) = 0;
        add(R90, 90.0, false, "平面内转 90°");
        cv::Matx44d R270 = cv::Matx44d::eye();           // (x,y) -> (y, W+H-x)
        R270(0, 0) = 0; R270(0, 1) = 1;  R270(0, 3) = 0;
        R270(1, 0) = -1; R270(1, 1) = 0; R270(1, 3) = W;   // = R90^-1: (x,y) -> (y, W-x)
        add(R270, 270.0, false, "平面内转 270°");
        cv::Matx44d D1 = cv::Matx44d::eye();             // (x,y,z) -> (y, x, -z)
        D1(0, 0) = 0; D1(0, 1) = 1;
        D1(1, 0) = 1; D1(1, 1) = 0;
        D1(2, 2) = -1;
        add(D1, 0.0, true, "对角线镜像");
        cv::Matx44d D2 = cv::Matx44d::eye();             // (x,y,z) -> (H-y, W-x, -z)
        D2(0, 0) = 0; D2(0, 1) = -1; D2(0, 3) = H;
        D2(1, 0) = -1; D2(1, 1) = 0; D2(1, 3) = W;
        D2(2, 2) = -1;
        add(D2, 90.0, true, "对角线镜像(转 90°)");
    }
    return out;
}

bool boardFlipTransform(const BoardParams& p, double unitScale, cv::Matx44d& F)
{
    F = cv::Matx44d::eye();
    for (const auto& s : boardSymmetries(p, unitScale))
        if (!s.mirrored && std::abs(s.rotDeg - 180.0) < 1e-9) { F = s.T; return true; }
    return false;
}

void drawBoard(cv::Mat& img, const std::vector<cv::Point2f>& pts, bool ok, bool drawIndex)
{
    const cv::Scalar color = ok ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 0, 255);
    if (ok) {
        cv::drawChessboardCorners(img, cv::Size((int)pts.size(), 1), pts, false);
    } else if (!pts.empty()) {
        for (const auto& q : pts) cv::circle(img, q, 4, color, -1);
    }
    if (!drawIndex || pts.empty()) return;
    // 特征点编号: 用来核对检出顺序是否与标定板几何模型一致(顺序错 = 位姿整体翻/转)
    const double fs = std::max(0.35, std::min(0.9, img.cols / 2000.0));
    for (size_t i = 0; i < pts.size(); ++i) {
        const std::string s = std::to_string(i);
        const cv::Point org((int)pts[i].x + 4, (int)pts[i].y - 4);
        // 灰度图也能看清: 白字 + 黑描边
        cv::putText(img, s, org, cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar::all(0), 2, cv::LINE_AA);
        cv::putText(img, s, org, cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar::all(255), 1, cv::LINE_AA);
    }
}

} // namespace hc
