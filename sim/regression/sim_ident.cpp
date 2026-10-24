// AX=XB 恒等式自检: 用给定 X 构造 G,C, 再手工算 A,B,验证 A*X==X*B
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>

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

    Eigen::Matrix4d Gprev, Cprev;
    bool first = true;
    for (int i = 0; i < 5; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse() * Z;
        if (!first) {
            // 候选1: A=G_i^-1 G_{i-1}, B=C_i C_{i-1}^-1
            Eigen::Matrix4d A1 = G.inverse() * Gprev;
            Eigen::Matrix4d B1 = C * Cprev.inverse();
            Eigen::Matrix4d e1 = A1 * X - X * B1;
            // 候选2: A=G_{i-1}^-1 G_i, B=C_{i-1} C_i^-1
            Eigen::Matrix4d A2 = Gprev.inverse() * G;
            Eigen::Matrix4d B2 = Cprev * C.inverse();
            Eigen::Matrix4d e2 = A2 * X - X * B2;
            // 候选3: A=G_{i-1}^-1 G_i, B=C_i C_{i-1}^-1
            Eigen::Matrix4d e3 = A2 * X - X * B1;
            // 候选4: A=G_i^-1 G_{i-1}, B=C_{i-1} C_i^-1
            Eigen::Matrix4d e4 = A1 * X - X * B2;
            printf("i=%d  e1=%.2e  e2=%.2e  e3=%.2e  e4=%.2e\n", i,
                   e1.cwiseAbs().maxCoeff(), e2.cwiseAbs().maxCoeff(),
                   e3.cwiseAbs().maxCoeff(), e4.cwiseAbs().maxCoeff());
        }
        Gprev = G; Cprev = C; first = false;
    }
    return 0;
}
