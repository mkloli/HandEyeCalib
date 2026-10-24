// Tsai 平移部分数值调试: 看 SVD 解的残差与条件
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
    Eigen::MatrixXd M2; Eigen::VectorXd b2; int rows = 0;
    std::vector<Eigen::Matrix4d> A, B;
    for (int i = 0; i < 10; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse() * Z;
        if (!first) { A.push_back(Gprev.inverse() * G); B.push_back(Cprev * C.inverse()); }
        Gprev = G; Cprev = C; first = false;
    }
    const Eigen::Matrix3d Rx = X.topLeftCorner<3, 3>();
    const int n = (int)A.size();
    M2.resize(3 * n, 3); b2.resize(3 * n);
    for (int i = 0; i < n; ++i) {
        M2.block<3, 3>(3 * i, 0) = A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity();
        b2.segment<3>(3 * i) = Rx * B[i].block<3, 1>(0, 3) - A[i].block<3, 1>(0, 3);
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M2, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd tx = svd.solve(b2);
    printf("tx = %f %f %f (true 0.05 -0.08 0.12)\n", tx(0), tx(1), tx(2));
    printf("resid = %.3e\n", (M2 * tx - b2).norm());
    printf("sv = %f %f %f\n", svd.singularValues()(0), svd.singularValues()(1), svd.singularValues()(2));
    return 0;
}
