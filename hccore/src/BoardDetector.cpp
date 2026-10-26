#include <hccore/BoardDetector.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>

namespace hc {

bool detectBoard(const cv::Mat& gray, const BoardParams& p, std::vector<cv::Point2f>& pts)
{
    pts.clear();
    if (p.type == BoardType::Chessboard) {
        cv::Size sz(p.cols, p.rows);
        int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
        if (!cv::findChessboardCorners(gray, sz, pts, flags))
            return false;
        cv::cornerSubPix(gray, pts, cv::Size(11, 11), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 60, 1e-4));
        return pts.size() == static_cast<size_t>(sz.area());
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
