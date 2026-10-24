// PoseConvert 往返一致性: 以"矩阵等价"为判据 (RPY 有多重组表示, 数值不等但矩阵等价即正确)
#define _USE_MATH_DEFINES
#include "PoseConvert.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

using namespace hc;

static int fails = 0, total = 0;

static void checkRpy(const PoseFormat& fmt, const char* name, std::mt19937& rng)
{
    std::uniform_real_distribution<double> ang(-170, 170), tr(-0.5, 0.5);
    fails = 0; total = 0;
    for (int i = 0; i < 300; ++i) {
        std::vector<double> p{ tr(rng), tr(rng), tr(rng), ang(rng), ang(rng), ang(rng) };
        const Eigen::Matrix4d T = poseToMatrix(p, fmt, 1.0);
        const auto q = matrixToPose(T, fmt, 1.0);
        const Eigen::Matrix4d T2 = poseToMatrix(q, fmt, 1.0);
        ++total;
        if ((T - T2).cwiseAbs().maxCoeff() > 1e-9) {
            if (fails < 2)
                printf("%s FAIL: in=[%.2f %.2f %.2f] out=[%.2f %.2f %.2f] matrixDiff=%.2e\n",
                       name, p[3], p[4], p[5], q[3], q[4], q[5], (T - T2).cwiseAbs().maxCoeff());
            ++fails;
        }
    }
    printf("%s: %d/%d fail\n", name, fails, total);
}

int main()
{
    std::mt19937 rng(7);

    PoseFormat f1; f1.type = PoseFormat::Type::RpyDeg;
    checkRpy(f1, "RPY deg XYZ extrinsic", rng);

    PoseFormat f2; f2.type = PoseFormat::Type::RpyDeg; f2.order = EulerOrder::ZYX;
    checkRpy(f2, "RPY deg ZYX extrinsic", rng);

    PoseFormat f3; f3.type = PoseFormat::Type::RpyDeg; f3.frame = AxisFrame::Intrinsic;
    checkRpy(f3, "RPY deg XYZ intrinsic", rng);

    // RPY rad
    PoseFormat f4; f4.type = PoseFormat::Type::RpyRad;
    checkRpy(f4, "RPY rad XYZ extrinsic", rng);

    // ZXZ 往返
    {
        std::uniform_real_distribution<double> ang(-170, 170), tr(-0.5, 0.5);
        fails = 0; total = 0;
        for (int i = 0; i < 300; ++i) {
            // ZXZ: 中间角限制 0~175 度避免奇异边界
            std::vector<double> p{ tr(rng), tr(rng), tr(rng), ang(rng), std::abs(ang(rng)) * 0.48, ang(rng) };
            PoseFormat fmt; fmt.type = PoseFormat::Type::RpyDeg; fmt.order = EulerOrder::ZXZ;
            const Eigen::Matrix4d T = poseToMatrix(p, fmt, 1.0);
            const auto q = matrixToPose(T, fmt, 1.0);
            const Eigen::Matrix4d T2 = poseToMatrix(q, fmt, 1.0);
            ++total;
            if ((T - T2).cwiseAbs().maxCoeff() > 1e-9) {
                if (fails < 2)
                    printf("ZXZ FAIL: in=[%.2f %.2f %.2f] out=[%.2f %.2f %.2f]\n", p[3], p[4], p[5], q[3], q[4], q[5]);
                ++fails;
            }
        }
        printf("RPY deg ZXZ: %d/%d fail\n", fails, total);
    }

    // 单位换算
    {
        std::vector<double> p{ 100.0, -200.0, 300.0, 0, 0, 0 };
        PoseFormat fmt; fmt.type = PoseFormat::Type::RpyDeg;
        const auto T = poseToMatrix(p, fmt, 0.001);
        printf("Unit mm->m: tx=%.6f (expect 0.1) %s\n", T(0, 3), std::abs(T(0, 3) - 0.1) < 1e-12 ? "OK" : "FAIL");
        const auto q = matrixToPose(T, fmt, 1000.0);
        printf("Unit m->mm: %.3f (expect 100) %s\n", q[0], std::abs(q[0] - 100.0) < 1e-9 ? "OK" : "FAIL");
    }
    return 0;
}
