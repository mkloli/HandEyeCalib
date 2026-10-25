#include <hccore/BoardDetector.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>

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
    cv::SimpleBlobDetector::Params bp;
    bp.filterByArea = true;
    bp.minArea = (float)p.blobMinArea;
    bp.maxArea = (float)p.blobMaxArea;
    bp.filterByCircularity = true;
    bp.minCircularity = (float)p.blobMinCircularity;
    bp.filterByConvexity = true;
    bp.minConvexity = (float)p.blobMinConvexity;
    bp.filterByInertia = true;
    bp.minInertiaRatio = (float)p.blobMinInertiaRatio;
    bp.filterByColor = true;
    bp.blobColor = 0; // 黑色圆点(白底板)
    cv::Ptr<cv::Feature2D> det = cv::SimpleBlobDetector::create(bp);
    cv::Size sz(p.cols, p.rows);
    if (!cv::findCirclesGrid(gray, sz, pts, cv::CALIB_CB_SYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING, det))
        return false;
    return pts.size() == static_cast<size_t>(sz.area());
}

std::vector<cv::Point3f> boardObjectPoints(const BoardParams& p, double unitScale)
{
    std::vector<cv::Point3f> obj;
    obj.reserve((size_t)p.cols * p.rows);
    for (int r = 0; r < p.rows; ++r)
        for (int c = 0; c < p.cols; ++c)
            obj.emplace_back((float)(c * p.spacing * unitScale), (float)(r * p.spacing * unitScale), 0.f);
    return obj;
}

void drawBoard(cv::Mat& img, const std::vector<cv::Point2f>& pts, bool ok)
{
    const cv::Scalar color = ok ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 0, 255);
    if (ok) {
        cv::drawChessboardCorners(img, cv::Size((int)pts.size(), 1), pts, false);
    } else if (!pts.empty()) {
        for (const auto& q : pts) cv::circle(img, q, 4, color, -1);
    }
}

} // namespace hc
