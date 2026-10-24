// 直接 include 求解器源, 检查三解各自误差
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

#include "../../HandEyeCalib/core/HandEyeSolvers.cpp"

int main()
{
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.1, 0.1);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
    const Eigen::Matrix4d Z = Eigen::Matrix4d::Identity();

    std::vector<Eigen::Matrix4d> A, B;
    Eigen::Matrix4d Gprev, Cprev;
    bool first = true;
    for (int i = 0; i < 10; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse() * Z;
        if (!first) {
            A.push_back(Gprev.inverse() * G);
            B.push_back(Cprev * C.inverse());
        }
        Gprev = G; Cprev = C; first = false;
    }
    auto err = [&](const char* name, const Eigen::Matrix4d& Xe) {
        const double dR = std::acos(std::min(1.0, std::max(-1.0,
            (Xe.topLeftCorner<3, 3>().transpose() * X.topLeftCorner<3, 3>()).trace() / 2 - 1 - 1e-15))) * 180 / M_PI;
        const double dt = (Xe.block<3, 1>(0, 3) - X.block<3, 1>(0, 3)).norm() * 1000;
        printf("%s dRot=%.6f deg dTrans=%.4f mm\n", name, dR, dt);
    };
    err("Tsai  ", solveTsai(A, B));
    err("Park  ", solvePark(A, B));
    err("Horaud", solveHoraud(A, B, solveTsai(A, B)));
    return 0;
}
