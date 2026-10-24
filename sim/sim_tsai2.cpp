// 对比: 用真值 Rx 检查 sim_each 中 Tsai 平移解路径 —— 复现 solveTsai 内部逻辑
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <random>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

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
    // ---- Tsai 旋转 (同 solveTsai) ----
    const size_t n = A.size();
    Eigen::MatrixXd M(3 * (int)n, 3);
    Eigen::VectorXd b(3 * (int)n);
    int row = 0;
    for (size_t i = 0; i < n; ++i) {
        Eigen::AngleAxisd aaA(A[i].topLeftCorner<3, 3>());
        Eigen::AngleAxisd aaB(B[i].topLeftCorner<3, 3>());
        const Eigen::Vector3d pa = 2 * std::sin(aaA.angle() / 2) * aaA.axis();
        const Eigen::Vector3d pb = 2 * std::sin(aaB.angle() / 2) * aaB.axis();
        M.block<3, 3>(row, 0) = skew(pa + pb);
        b.segment<3>(row) = pb - pa;
        row += 3;
    }
    Eigen::Vector3d Pcg = M.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
    Eigen::Vector3d Pn = 2 * Pcg / std::sqrt(1.0 + Pcg.squaredNorm());
    const double pn2 = Pn.squaredNorm();
    Eigen::Matrix3d Rx = (1 - pn2 / 2) * Eigen::Matrix3d::Identity() + 0.5 * (skew(Pn) * skew(Pn)
                          + std::sqrt(4 - 2 * pn2) * skew(Pn));
    Rx /= std::cbrt(Rx.determinant());
    const double dR = std::acos(std::min(1.0, std::max(-1.0,
        (Rx.transpose() * X.topLeftCorner<3, 3>()).trace() / 2 - 1 - 1e-15))) * 180 / M_PI;
    printf("Tsai Rx dRot = %.6f deg\n", dR);

    // ---- Tsai 平移 ----
    Eigen::MatrixXd M2(3 * (int)n, 3);
    Eigen::VectorXd b2(3 * (int)n);
    row = 0;
    for (size_t i = 0; i < n; ++i) {
        M2.block<3, 3>(row, 0) = A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity();
        b2.segment<3>(row) = Rx * B[i].block<3, 1>(0, 3) - A[i].block<3, 1>(0, 3);
        row += 3;
    }
    Eigen::Vector3d tx = M2.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b2);
    printf("Tsai tx = %f %f %f (dTrans=%.4f mm)\n", tx(0), tx(1), tx(2),
           (tx - X.block<3, 1>(0, 3)).norm() * 1000);
    return 0;
}
