// 偏心方向自检: 圆心投影 vs 椭圆质心, 谁偏向哪
#define _USE_MATH_DEFINES
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <cmath>

int main()
{
    // 透视几何: 圆在斜平面上, 投影椭圆的质心偏向圆心投影的"远心侧"(近大远小)
    // 即: 质心比圆心投影更靠近平面倾斜的"远处"方向
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = 3000; K.at<double>(1, 1) = 3000;
    K.at<double>(0, 2) = 1224; K.at<double>(1, 2) = 1024;
    cv::Mat dist = cv::Mat::zeros(1, 5, CV_64F);

    // 板斜 45°, 距离 0.6m
    cv::Matx44d T = cv::Matx44d::eye();
    const cv::Mat Rt = (cv::Mat_<double>(3, 3) <<
        1, 0, 0,
        0, cos(45 * M_PI / 180), -sin(45 * M_PI / 180),
        0, sin(45 * M_PI / 180), cos(45 * M_PI / 180));
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) T(r, c) = Rt.at<double>(r, c);
    T(2, 3) = 0.6;

    // 单个圆: 板系 (0,0,0), 半径 3mm
    std::vector<cv::Point3f> ring, cam;
    const double r = 0.003;
    for (int k = 0; k < 64; ++k) {
        const double a = 2 * M_PI * k / 64;
        ring.emplace_back((float)(r * std::cos(a)), (float)(r * std::sin(a)), 0.f);
    }
    for (const auto& p : ring) {
        const double x = T(0, 0) * p.x + T(0, 1) * p.y + T(0, 2) * p.z + T(0, 3);
        const double y = T(1, 0) * p.x + T(1, 1) * p.y + T(1, 2) * p.z + T(1, 3);
        const double z = T(2, 0) * p.x + T(2, 1) * p.y + T(2, 2) * p.z + T(2, 3);
        cam.emplace_back((float)x, (float)y, (float)z);
    }
    std::vector<cv::Point2f> proj;
    cv::projectPoints(cam, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F), K, dist, proj);
    cv::Point2f cen(0, 0);
    for (const auto& q : proj) cen += q;
    cen *= 1.0f / 64;
    // 圆心投影
    std::vector<cv::Point3f> cpts{ cv::Point3f(0, 0, 0) };
    std::vector<cv::Point2f> cproj;
    cv::projectPoints(cpts, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F), K, dist, cproj);
    printf("centroid  = (%.3f, %.3f)\n", cen.x, cen.y);
    printf("center    = (%.3f, %.3f)\n", cproj[0].x, cproj[0].y);
    printf("diff(centroid-center) = (%.4f, %.4f) px\n", cen.x - cproj[0].x, cen.y - cproj[0].y);
    // 板系 Y 正方向对应图像哪个方向?
    std::vector<cv::Point3f> yAxis{ cv::Point3f(0, 0.02f, 0) };
    std::vector<cv::Point2f> yProj;
    cv::projectPoints(yAxis, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F), K, dist, yProj);
    printf("board +Y projects to (%.3f, %.3f), diff from origin: (%.3f, %.3f)\n",
           yProj[0].x, yProj[0].y, yProj[0].x - cproj[0].x, yProj[0].y - cproj[0].y);
    return 0;
}
