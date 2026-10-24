// 检查平移残差: (Ra-I)t + R tb - t 在真值处应为 0
// AX = XB => Ra tx + a = Rx tb + tx => (Ra-I)tx = Rx tb - a
// 我的残差写成 (Ra-I)t + R*tb - t = R*tb - a + ... 错!
// 正确: (Ra - I) t = R tb - a  =>  残差 = (Ra-I)t - R tb + a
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
    for (int i = 0; i < 3; ++i) {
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
            const Eigen::Vector3d a = A.block<3, 1>(0, 3);
            const Eigen::Vector3d tb = B.block<3, 1>(0, 3);
            const Eigen::Vector3d tx = X.block<3, 1>(0, 3);
            const Eigen::Matrix3d Rx = X.topLeftCorner<3, 3>();
            Eigen::Vector3d e1 = (Ra - Eigen::Matrix3d::Identity()) * tx - (Rx * tb - a);
            Eigen::Vector3d e2 = (Ra - Eigen::Matrix3d::Identity()) * tx + (Rx * tb - a);
            printf("i=%d  minus: %.3e   plus: %.3e\n", i, e1.norm(), e2.norm());
        }
        Gprev = G; Cprev = C; first = false;
    }
    return 0;
}
