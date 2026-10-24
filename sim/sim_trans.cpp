// 推导平移方程: A X = X B, A=[Ra|a], B=[Rb|b], X=[Rx|tx]
// Ra Rx = Rx Rb  =>  Ra = Rx Rb Rx^T
// Ra tx + a = Rx b + tx
// (Ra - I) tx = Rx b - a
// 注意: 增量 A = G_{i-1}^-1 G_i 的平移 a = R_{g,prev}^T (t_i - t_prev), 属于相对运动
// 验证: 用真值 X 检查 (Ra-I)tx == Rx b - a
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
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
    for (int i = 0; i < 4; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse() * Z;
        if (!first) {
            Eigen::Matrix4d A = Gprev.inverse() * G;
            Eigen::Matrix4d B = Cprev * C.inverse();
            const Eigen::Matrix3d Ra = A.topLeftCorner<3, 3>();
            const Eigen::Matrix3d Rx = X.topLeftCorner<3, 3>();
            const Eigen::Vector3d tx = X.block<3, 1>(0, 3);
            Eigen::Vector3d lhs = (Ra - Eigen::Matrix3d::Identity()) * tx;
            Eigen::Vector3d rhs = Rx * B.block<3, 1>(0, 3) - A.block<3, 1>(0, 3);
            printf("i=%d |lhs-rhs|=%.3e\n", i, (lhs - rhs).norm());
        }
        Gprev = G; Cprev = C; first = false;
    }
    return 0;
}
