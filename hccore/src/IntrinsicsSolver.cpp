#define _USE_MATH_DEFINES
#include <hccore/IntrinsicsSolver.h>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace hc {

namespace {

// 板系点 -> cam 系 (double 精度; 旧实现中间结果用 float)
cv::Point3d toCam(const cv::Matx44d& T, const cv::Point3f& p)
{
    return { T(0, 0) * p.x + T(0, 1) * p.y + T(0, 2) * p.z + T(0, 3),
             T(1, 0) * p.x + T(1, 1) * p.y + T(1, 2) * p.z + T(1, 3),
             T(2, 0) * p.x + T(2, 1) * p.y + T(2, 2) * p.z + T(2, 3) };
}

std::vector<cv::Point2d> projectCam(const std::vector<cv::Point3d>& pc, const Intrinsics& intr)
{
    std::vector<cv::Point2d> out;
    cv::projectPoints(pc, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F), intr.K, intr.dist, out);
    return out;
}

// 把 3D 圆(板平面内, 半径 r)按位姿投影, 返回投影区域的【面积质心】(像素)。
// SimpleBlobDetector / findCirclesGrid 测到的是斑点面积质心(图像矩), 必须同口径。
// 旧实现取圆周采样点的平均, 透视下与面积质心不同: 仿真(倾斜50°, 0.35m, r=5mm, f=2400)
// 真实偏心 (0.054,-0.203)px, 旧实现只得 (0.027,-0.101)px, 约一半 -> 偏心校正只做了一半。
cv::Point2d projectCircleCentroid(const cv::Point3f& center, double r, const cv::Matx44d& T_cb,
                                  const Intrinsics& intr)
{
    const int n = 64;
    std::vector<cv::Point3d> camPts;
    camPts.reserve(n);
    for (int k = 0; k < n; ++k) {
        const double a = 2.0 * M_PI * k / n;
        camPts.push_back(toCam(T_cb, cv::Point3f(center.x + (float)(r * std::cos(a)),
                                                  center.y + (float)(r * std::sin(a)), center.z)));
    }
    const auto q = projectCam(camPts, intr);
    // 多边形面积质心 (shoelace)
    double A = 0, cx = 0, cy = 0;
    for (int k = 0; k < n; ++k) {
        const cv::Point2d& p0 = q[k];
        const cv::Point2d& p1 = q[(k + 1) % n];
        const double cr = p0.x * p1.y - p1.x * p0.y;
        A += cr;
        cx += (p0.x + p1.x) * cr;
        cy += (p0.y + p1.y) * cr;
    }
    if (std::abs(A) < 1e-12) { // 退化(圆投影成线): 退回点平均
        cv::Point2d m(0, 0);
        for (const auto& p : q) m += p;
        return m * (1.0 / n);
    }
    return { cx / (3.0 * A), cy / (3.0 * A) };
}

cv::Point2d projectCenter(const cv::Point3f& c, const cv::Matx44d& T, const Intrinsics& intr)
{
    return projectCam({ toCam(T, c) }, intr)[0];
}

cv::Matx44d poseFromRt(const cv::Mat& rvec, const cv::Mat& tvec)
{
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    cv::Matx44d T = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T(i, j) = R.at<double>(i, j);
        T(i, 3) = tvec.at<double>(i);
    }
    return T;
}

// 所有板点都在相机前方
bool inFront(const cv::Matx44d& T, const std::vector<cv::Point3f>& obj)
{
    for (const auto& p : obj)
        if (toCam(T, p).z <= 1e-6) return false;
    return true;
}

double rmsOf(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b)
{
    double s = 0;
    for (size_t j = 0; j < a.size(); ++j) {
        const double dx = a[j].x - b[j].x, dy = a[j].y - b[j].y;
        s += dx * dx + dy * dy;
    }
    return a.empty() ? 0.0 : std::sqrt(s / a.size());
}

// 按观测质心 + 当前位姿, 计算偏心校正后的观测 (校正观测 = 质心 - (面积质心投影 - 圆心投影))
std::vector<cv::Point2f> eccentricityCorrect(const std::vector<cv::Point2f>& obs,
                                             const std::vector<cv::Point3f>& centers, double r,
                                             const cv::Matx44d& T, const Intrinsics& intr,
                                             double* maxShift = nullptr)
{
    std::vector<cv::Point2f> out(obs.size());
    double ms = 0;
    for (size_t j = 0; j < obs.size(); ++j) {
        const cv::Point2d d = projectCircleCentroid(centers[j], r, T, intr) - projectCenter(centers[j], T, intr);
        ms = std::max(ms, std::hypot(d.x, d.y));
        out[j] = cv::Point2f((float)(obs[j].x - d.x), (float)(obs[j].y - d.y));
    }
    if (maxShift) *maxShift = ms;
    return out;
}

} // namespace

std::vector<double> calibrateIntrinsics(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                        const std::vector<std::vector<cv::Point3f>>& objectPoints,
                                        const cv::Size& imageSize, Intrinsics& intr,
                                        bool circleBoard, double circleRadius, bool fixK3)
{
    std::vector<double> perView;
    if (imagePoints.size() != objectPoints.size() || imagePoints.size() < 3) return perView;
    for (size_t i = 0; i < imagePoints.size(); ++i)
        if (imagePoints[i].size() != objectPoints[i].size() || imagePoints[i].size() < 4) return perView;

    // k4/k5/k6 只在 RATIONAL 模型下有效; 旧实现只 FIX_K4|K5, 实际放开了 k3 -> 普通镜头少视角下易过拟合
    const int flags = cv::CALIB_FIX_K4 | cv::CALIB_FIX_K5 | (fixK3 ? cv::CALIB_FIX_K3 : 0);
    intr.imageSize = imageSize;
    std::vector<cv::Mat> rvecs, tvecs;
    std::vector<std::vector<cv::Point2f>> obs = imagePoints;
    intr.rms = cv::calibrateCamera(objectPoints, obs, imageSize, intr.K, intr.dist, rvecs, tvecs, flags);
    intr.valid = true;

    // 圆点板: 标定 -> 偏心校正(每次从原始质心出发) -> 用校正观测重新标定, 迭代。
    // 旧实现只在算每图 rms 时用了校正观测, K/dist 仍来自未校正质心(带系统偏差), rms 却显得很好
    if (circleBoard && circleRadius > 0) {
        for (int round = 0; round < 3; ++round) {
            double maxShiftAll = 0;
            for (size_t i = 0; i < imagePoints.size(); ++i) {
                double ms = 0;
                obs[i] = eccentricityCorrect(imagePoints[i], objectPoints[i], circleRadius,
                                             poseFromRt(rvecs[i], tvecs[i]), intr, &ms);
                maxShiftAll = std::max(maxShiftAll, ms);
            }
            const cv::Mat K0 = intr.K.clone();
            intr.rms = cv::calibrateCamera(objectPoints, obs, imageSize, intr.K, intr.dist, rvecs, tvecs,
                                           flags | cv::CALIB_USE_INTRINSIC_GUESS);
            if (cv::norm(intr.K - K0) < 1e-3 && maxShiftAll < 0.5) break;
        }
    }

    perView.reserve(imagePoints.size());
    for (size_t i = 0; i < imagePoints.size(); ++i) {
        std::vector<cv::Point2f> proj;
        cv::projectPoints(objectPoints[i], rvecs[i], tvecs[i], intr.K, intr.dist, proj);
        perView.push_back(rmsOf(proj, obs[i])); // 与参与标定的观测同口径
    }
    return perView;
}

double calibrateDistortion(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                           const std::vector<std::vector<cv::Point3f>>& objectPoints,
                           const cv::Size& imageSize, const cv::Mat& K, Intrinsics& intr, bool fixK3)
{
    if (imagePoints.size() != objectPoints.size() || imagePoints.size() < 3) return -1.0;
    intr.imageSize = imageSize;
    intr.K = K.clone();
    intr.dist = cv::Mat::zeros(5, 1, CV_64F);
    std::vector<cv::Mat> rvecs, tvecs;
    const double rms = cv::calibrateCamera(objectPoints, imagePoints, imageSize, intr.K, intr.dist,
                                           rvecs, tvecs,
                                           cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_FOCAL_LENGTH |
                                           cv::CALIB_FIX_PRINCIPAL_POINT | cv::CALIB_FIX_K4 | cv::CALIB_FIX_K5 |
                                           (fixK3 ? cv::CALIB_FIX_K3 : 0));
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
    if (obsCentroids.size() != circleCenters.size() || obsCentroids.size() < 4 || circleRadius <= 0)
        return false;
    if (!solveBoardPose(obsCentroids, circleCenters, intr, T_cb))
        return false;
    for (int it = 0; it < maxIter; ++it) {
        double maxShift = 0;
        const auto adjusted = eccentricityCorrect(obsCentroids, circleCenters, circleRadius, T_cb, intr, &maxShift);
        cv::Matx44d T2;
        if (!solveBoardPose(adjusted, circleCenters, intr, T2))
            return false;
        corrected = adjusted;
        double dT = 0;
        for (int rr = 0; rr < 3; ++rr) dT = std::max(dT, std::fabs(T2(rr, 3) - T_cb(rr, 3)));
        T_cb = T2;
        if (dT < 1e-6) break; // 位姿不再变化: 收敛 (偏心量本身不趋于 0, 旧判据 maxShift<0.02 实际不起作用)
    }
    return true;
}

bool solveBoardPose(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                    const Intrinsics& intr, cv::Matx44d& T_cb)
{
    if (imgPts.size() != objPts.size() || imgPts.size() < 4) return false;
    // 平面 PnP 可能收敛到镜像/背后解: ITERATIVE 与 EPnP+迭代精化 两路, 只取板在相机前方且重投影最小的
    cv::Matx44d best;
    double bestErr = std::numeric_limits<double>::max();
    auto tryCand = [&](const cv::Mat& r, const cv::Mat& t) {
        if (r.total() < 3 || t.total() < 3) return;
        const cv::Matx44d T = poseFromRt(r, t);
        if (!inFront(T, objPts)) return;
        const double e = reprojectionError(imgPts, objPts, intr, T);
        if (std::isfinite(e) && e < bestErr) { bestErr = e; best = T; }
    };
    {
        cv::Mat r, t;
        if (cv::solvePnP(objPts, imgPts, intr.K, intr.dist, r, t, false, cv::SOLVEPNP_ITERATIVE)) tryCand(r, t);
    }
    {
        cv::Mat r, t;
        if (cv::solvePnP(objPts, imgPts, intr.K, intr.dist, r, t, false, cv::SOLVEPNP_EPNP) &&
            cv::solvePnP(objPts, imgPts, intr.K, intr.dist, r, t, true, cv::SOLVEPNP_ITERATIVE))
            tryCand(r, t);
    }
    if (bestErr == std::numeric_limits<double>::max()) return false;
    T_cb = best;
    return true;
}

double reprojectionError(const std::vector<cv::Point2f>& imgPts, const std::vector<cv::Point3f>& objPts,
                         const Intrinsics& intr, const cv::Matx44d& T_cb)
{
    if (imgPts.size() != objPts.size() || imgPts.empty()) return -1.0;
    cv::Mat R(3, 3, CV_64F), t(3, 1, CV_64F), r;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) R.at<double>(i, j) = T_cb(i, j);
        t.at<double>(i) = T_cb(i, 3);
    }
    cv::Rodrigues(R, r);
    std::vector<cv::Point2f> proj;
    cv::projectPoints(objPts, r, t, intr.K, intr.dist, proj);
    return rmsOf(proj, imgPts);
}

RowRatioCheck checkAsymmetricRowRatio(const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                      const BoardParams& p, const Intrinsics& intr,
                                      bool knownIntrinsics, const cv::Size& imageSize,
                                      const std::vector<double>& candidates)
{
    RowRatioCheck res;
    if (p.type != BoardType::Circles || !p.asymmetric || imagePoints.size() < 3) return res;
    if (knownIntrinsics && !intr.valid) return res;
    std::vector<double> cand = candidates;
    cand.push_back(p.rowSpacingRatio);
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end(), [](double a, double b) { return std::abs(a - b) < 1e-9; }),
               cand.end());
    const size_t nPts = (size_t)p.cols * p.rows;
    for (const auto& v : imagePoints)
        if (v.size() != nPts) return res;

    for (double ratio : cand) {
        if (ratio <= 0) continue;
        BoardParams q = p;
        q.rowSpacingRatio = ratio;
        const auto obj = boardObjectPoints(q, 0.001);
        double rms = -1;
        if (knownIntrinsics) {
            double s = 0;
            int n = 0;
            for (const auto& ip : imagePoints) {
                cv::Matx44d T;
                if (!solveBoardPose(ip, obj, intr, T)) { s = -1; break; }
                const double e = reprojectionError(ip, obj, intr, T);
                s += e * e * ip.size();
                n += (int)ip.size();
            }
            if (s >= 0 && n > 0) rms = std::sqrt(s / n);
        } else {
            Intrinsics tmp;
            const std::vector<std::vector<cv::Point3f>> ops(imagePoints.size(), obj);
            const auto per = calibrateIntrinsics(imagePoints, ops, imageSize, tmp, false, 0.0, true);
            if (!per.empty()) rms = tmp.rms;
        }
        res.ratios.push_back(ratio);
        res.rmsPx.push_back(rms);
        if (rms >= 0 && (res.bestRmsPx < 0 || rms < res.bestRmsPx)) { res.bestRmsPx = rms; res.bestRatio = ratio; }
        if (std::abs(ratio - p.rowSpacingRatio) < 1e-9) res.currentRmsPx = rms;
    }
    res.ok = res.bestRmsPx >= 0 && res.currentRmsPx >= 0;
    return res;
}

} // namespace hc
