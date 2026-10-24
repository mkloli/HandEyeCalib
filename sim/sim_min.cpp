// 最小 AX=XB 验证: 直接构造 A,B 对
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

int main()
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);

    for (int trial = 0; trial < 3; ++trial) {
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
        X.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX())).toRotationMatrix();
        X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

        HandEyeInput in;
        // 造 G_i (机器人位姿) 与 C_i (相机位姿), 满足 EiH: C_i = X^-1 * G_i^-1 * Z, Z=板固定
        const Eigen::Matrix4d Z = Eigen::Matrix4d::Identity();
        for (int i = 0; i < 10; ++i) {
            Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
            G.topLeftCorner<3, 3>() =
                (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
            Eigen::Matrix4d C = (G * X).inverse() * Z;

            cv::Matx44d g, c;
            for (int r = 0; r < 4; ++r)
                for (int cc = 0; cc < 4; ++cc) { g(r, cc) = G(r, cc); c(r, cc) = C(r, cc); }
            in.gripper2base.push_back(g);
            in.target2cam.push_back(c);
        }
        const auto rep = solveHandEye(in, true);
        // 直接检查 A*X == X*B
        Eigen::Matrix4d Xe;
        for (int r = 0; r < 4; ++r)
            for (int cc = 0; cc < 4; ++cc)
                Xe(r, cc) = rep.T(r, cc);
        const double dR = std::acos(std::min(1.0, std::max(-1.0,
            (Xe.topLeftCorner<3,3>().transpose() * X.topLeftCorner<3,3>()).trace() / 2 - 1 - 1e-15))) * 180 / M_PI;
        const double dt = (Xe.block<3,1>(0,3) - X.block<3,1>(0,3)).norm() * 1000;
        printf("trial %d ok=%d dRot=%.6f deg dTrans=%.4f mm\n", trial, (int)rep.ok, dR, dt);
    }
    return 0;
}
