#include "IntrinsicsSolver.h"
#include <opencv2/calib3d.hpp>

namespace hc {

std::vector<double> calibrateIntrinsics(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                        const std::vector<std::vector<cv::Point3f>>& objectPoints,
                                        const cv::Size& imageSize, Intrinsics& intr)
{
    std::vector<cv::Mat> rvecs, tvecs;
    intr.imageSize = imageSize;
    intr.rms = cv::calibrateCamera(objectPoints, imagePoints, imageSize, intr.K, intr.dist,
                                   rvecs, tvecs,
                                   cv::CALIB_FIX_K4 | cv::CALIB_FIX_K5);
    intr.valid = true;
    std::vector<double> perView;
    perView.reserve(imagePoints.size());
    for (size_t i = 0; i < imagePoints.size(); ++i) {
        std::vector<cv::Point2f> proj;
        cv::projectPoints(objectPoints[i], rvecs[i], tvecs[i], intr.K, intr.dist, proj);
        double s = 0;
        for (size_t j = 0; j < proj.size(); ++j)
            s += cv::norm(proj[j] - imagePoints[i][j]) * cv::norm(proj[j] - imagePoints[i][j]);
        perView.push_back(sqrt(s / proj.size()));
    }
    return perView;
}

bool solveBoardPose(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                    const Intrinsics& intr, cv::Matx44d& T_cb)
{
    cv::Mat r, t;
    if (!cv::solvePnP(objPts, imgPts, intr.K, intr.dist, r, t, false, cv::SOLVEPNP_ITERATIVE))
        return false;
    cv::Mat R;
    cv::Rodrigues(r, R);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T_cb(i, j) = R.at<double>(i, j);
        T_cb(i, 3) = t.at<double>(i);
    }
    return true;
}

double reprojectionError(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                         const Intrinsics& intr, const cv::Matx44d& T_cb)
{
    cv::Mat r, t, R(3, 3, CV_64F);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) R.at<double>(i, j) = T_cb(i, j);
        t.push_back(T_cb(i, 3));
    }
    cv::Rodrigues(R, r);
    std::vector<cv::Point2f> proj;
    cv::projectPoints(objPts, r, t, intr.K, intr.dist, proj);
    double s = 0;
    for (size_t j = 0; j < proj.size(); ++j) {
        const double d = cv::norm(proj[j] - imgPts[j]);
        s += d * d;
    }
    return sqrt(s / proj.size());
}

} // namespace hc
