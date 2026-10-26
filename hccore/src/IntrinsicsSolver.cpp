#define _USE_MATH_DEFINES
#include <hccore/IntrinsicsSolver.h>
#include <opencv2/calib3d.hpp>
#include <cmath>

namespace hc {

namespace {

// 把 3D 圆(板上平面内, 半径 r)按位姿投影成椭圆, 返回投影椭圆质心(像素)
cv::Point2f projectCircleCentroid(const cv::Point3f& center, double r, const cv::Matx44d& T_cb,
                                  const Intrinsics& intr)
{
    // 圆边界采样: 板坐标系内以 center 为圆心, Z=0
    std::vector<cv::Point3f> ring;
    for (int k = 0; k < 32; ++k) {
        const double a = 2.0 * M_PI * k / 32.0;
        ring.emplace_back(center.x + (float)(r * std::cos(a)),
                          center.y + (float)(r * std::sin(a)),
                          center.z);
    }
    // cam 系: p_c = T_cb * p_b (T_cb: cam<-board)
    std::vector<cv::Point2f> proj;
    std::vector<cv::Point3f> camPts;
    for (const auto& p : ring) {
        const double x = T_cb(0, 0) * p.x + T_cb(0, 1) * p.y + T_cb(0, 2) * p.z + T_cb(0, 3);
        const double y = T_cb(1, 0) * p.x + T_cb(1, 1) * p.y + T_cb(1, 2) * p.z + T_cb(1, 3);
        const double z = T_cb(2, 0) * p.x + T_cb(2, 1) * p.y + T_cb(2, 2) * p.z + T_cb(2, 3);
        camPts.emplace_back((float)x, (float)y, (float)z);
    }
    // 去畸变投影: 先无畸变 projectPoints 再叠加畸变(用 cvProjectPoints2 等价: 直接用 projectPoints 带零旋转)
    cv::projectPoints(camPts, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F),
                      intr.K, intr.dist, proj);
    cv::Point2f c(0, 0);
    for (const auto& q : proj) c += q;
    return c * (1.0f / proj.size());
}

} // namespace

std::vector<double> calibrateIntrinsics(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                        const std::vector<std::vector<cv::Point3f>>& objectPoints,
                                        const cv::Size& imageSize, Intrinsics& intr,
                                        bool circleBoard, double circleRadius)
{
    std::vector<cv::Mat> rvecs, tvecs;
    intr.imageSize = imageSize;
    // 圆点板: 特征观测是投影椭圆质心, 直接标定会有系统性小偏差;
    // 内参阶段偏差小(远小于位姿阶段), 这里先正常标定, 偏心校正主要作用于 solveBoardPose
    intr.rms = cv::calibrateCamera(objectPoints, imagePoints, imageSize, intr.K, intr.dist,
                                   rvecs, tvecs,
                                   cv::CALIB_FIX_K4 | cv::CALIB_FIX_K5);
    intr.valid = true;
    std::vector<double> perView;
    perView.reserve(imagePoints.size());
    for (size_t i = 0; i < imagePoints.size(); ++i) {
        std::vector<cv::Point2f> proj;
        cv::projectPoints(objectPoints[i], rvecs[i], tvecs[i], intr.K, intr.dist, proj);
        std::vector<cv::Point2f> adjusted;
        if (circleBoard && circleRadius > 0) {
            // 圆点板内参标定同样做质心->圆心一致化: 对每圆求偏心修正量并叠加
            cv::Mat R;
            cv::Rodrigues(rvecs[i], R);
            cv::Matx44d T = cv::Matx44d::eye();
            for (int rr = 0; rr < 3; ++rr) {
                for (int cc = 0; cc < 3; ++cc) T(rr, cc) = R.at<double>(rr, cc);
                T(rr, 3) = tvecs[i].at<double>(rr);
            }
            adjusted = imagePoints[i];
            for (int iter = 0; iter < 3; ++iter) {                for (size_t j = 0; j < objectPoints[i].size(); ++j) {
                    const cv::Point2f cen = projectCircleCentroid(objectPoints[i][j], circleRadius, T, intr);
                    // 圆心投影: 板系->cam系->像素
                    std::vector<cv::Point3f> ccam{ cv::Point3f(
                        (float)(T(0, 0) * objectPoints[i][j].x + T(0, 1) * objectPoints[i][j].y + T(0, 2) * objectPoints[i][j].z + T(0, 3)),
                        (float)(T(1, 0) * objectPoints[i][j].x + T(1, 1) * objectPoints[i][j].y + T(1, 2) * objectPoints[i][j].z + T(1, 3)),
                        (float)(T(2, 0) * objectPoints[i][j].x + T(2, 1) * objectPoints[i][j].y + T(2, 2) * objectPoints[i][j].z + T(2, 3))) };
                    std::vector<cv::Point2f> cproj;
                    cv::projectPoints(ccam, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F),
                                      intr.K, intr.dist, cproj);
                    adjusted[j] = imagePoints[i][j] - (cen - cproj[0]);
                }
                cv::Mat rv2, tv2;
                cv::solvePnP(objectPoints[i], adjusted, intr.K, intr.dist, rv2, tv2);
                if (rv2.total() < 3) break;
                cv::Mat R2;
                cv::Rodrigues(rv2, R2);
                for (int rr = 0; rr < 3; ++rr) {
                    for (int cc = 0; cc < 3; ++cc) T(rr, cc) = R2.at<double>(rr, cc);
                    T(rr, 3) = tv2.at<double>(rr);
                }
                cv::projectPoints(objectPoints[i], rv2, tv2, intr.K, intr.dist, proj);            }
        }
        double s = 0;
        // 圆点板: proj 来自修正后位姿, 应与修正后观测比较(口径一致);
        // 棋盘格无修正, 与原始观测比较
        const std::vector<cv::Point2f>& obsCmp =
            (circleBoard && circleRadius > 0 && !adjusted.empty()) ? adjusted : imagePoints[i];
        for (size_t j = 0; j < proj.size(); ++j)
            s += cv::norm(proj[j] - obsCmp[j]) * cv::norm(proj[j] - obsCmp[j]);
        perView.push_back(sqrt(s / proj.size()));
    }
    return perView;
}

double calibrateDistortion(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                           const std::vector<std::vector<cv::Point3f>>& objectPoints,
                           const cv::Size& imageSize, const cv::Mat& K, Intrinsics& intr)
{
    intr.imageSize = imageSize;
    intr.K = K.clone();
    intr.dist = cv::Mat::zeros(5, 1, CV_64F);
    std::vector<cv::Mat> rvecs, tvecs;
    const double rms = cv::calibrateCamera(objectPoints, imagePoints, imageSize, intr.K, intr.dist,
                                           rvecs, tvecs,
                                           cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_FOCAL_LENGTH |
                                           cv::CALIB_FIX_PRINCIPAL_POINT);
    intr.K = K.clone();   // calibrateCamera 会回写, 这里强制保持用户给定值
    intr.rms = rms;
    intr.valid = true;
    return rms;
}

bool correctCircleEccentricity(const std::vector<cv::Point2f>& obsCentroids,
                               const std::vector<cv::Point3f>& circleCenters,
                               double circleRadius, const Intrinsics& intr,
                               cv::Matx44d& T_cb, std::vector<cv::Point2f>& corrected,
                               int maxIter)
{
    corrected.clear();
    if (obsCentroids.size() != circleCenters.size() || obsCentroids.size() < 4)
        return false;
    // 初值位姿
    if (!solveBoardPose(obsCentroids, circleCenters, intr, T_cb))
        return false;
    for (int it = 0; it < maxIter; ++it) {
        double maxShift = 0;
        std::vector<cv::Point2f> adjusted = obsCentroids;
        for (size_t j = 0; j < circleCenters.size(); ++j) {
            const cv::Point2f cen = projectCircleCentroid(circleCenters[j], circleRadius, T_cb, intr);
            // 圆心投影: 板系->cam系->像素
            std::vector<cv::Point3f> ccam{ cv::Point3f(
                (float)(T_cb(0, 0) * circleCenters[j].x + T_cb(0, 1) * circleCenters[j].y + T_cb(0, 2) * circleCenters[j].z + T_cb(0, 3)),
                (float)(T_cb(1, 0) * circleCenters[j].x + T_cb(1, 1) * circleCenters[j].y + T_cb(1, 2) * circleCenters[j].z + T_cb(1, 3)),
                (float)(T_cb(2, 0) * circleCenters[j].x + T_cb(2, 1) * circleCenters[j].y + T_cb(2, 2) * circleCenters[j].z + T_cb(2, 3))) };
            std::vector<cv::Point2f> cproj;
            cv::projectPoints(ccam, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F),
                              intr.K, intr.dist, cproj);
            const cv::Point2f delta = cproj[0] - cen; // 偏心矢量: 圆心投影 - 椭圆质心
            maxShift = std::max(maxShift, (double)cv::norm(delta));
            // 观测=椭圆质心, 圆心投影 = 质心 + delta, 故校正是减去偏心:
            // 观测质心 + (圆心投影 - 质心投影的位移)? 直接用: 校正观测 = 质心 - (质心投影 - 圆心投影)
            adjusted[j] = obsCentroids[j] - (cen - cproj[0]);
        }
        corrected = adjusted;
        cv::Matx44d T2;
        if (!solveBoardPose(adjusted, circleCenters, intr, T2))
            return false;
        // 位姿变化量
        double dT = 0;
        for (int rr = 0; rr < 3; ++rr)
            dT = std::max(dT, std::fabs(T2(rr, 3) - T_cb(rr, 3)));
        T_cb = T2;
        if (maxShift < 0.02 && dT < 1e-5) break; // 收敛: 修正 < 0.02px
    }
    return true;
}

bool solveBoardPose(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                    const Intrinsics& intr, cv::Matx44d& T_cb)
{
    cv::Mat r, t;
    if (!cv::solvePnP(objPts, imgPts, intr.K, intr.dist, r, t, false, cv::SOLVEPNP_ITERATIVE))
        return false;
    cv::Mat R;
    cv::Rodrigues(r, R);
    T_cb = cv::Matx44d::eye(); // 第4行必须显式置 [0 0 0 1]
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
