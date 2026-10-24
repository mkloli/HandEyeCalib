// 逐级定位: 噪声数据 -> Tsai 旋转部分单独解, 看 min(a+b) 方程的解
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

int main()
{
    const double scale = 1e-4;
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);
    std::normal_distribution<double> nPoseR(0, 0.0005 * scale);
    std::normal_distribution<double> nPoseT(0, 0.0001 * scale);
    std::normal_distribution<double> nCamR(0, 0.0002 * scale);
    std::normal_distribution<double> nCamT(0, 0.0002 * scale);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    std::vector<Eigen::Matrix4d> A, B;
    Eigen::Matrix4d Gs_prev = Eigen::Matrix4d::Identity(), Cs_prev = Eigen::Matrix4d::Identity();
    for (int i = 0; i < 15; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse();
        if (!A.empty()) {
            A.push_back(Gs_prev.inverse() * G);
            B.push_back(Cs_prev * C.inverse());
        }
        Eigen::Vector3d w1(nPoseR(rng), nPoseR(rng), nPoseR(rng));
        Eigen::Vector3d w2(nCamR(rng), nCamR(rng), nCamR(rng));
        const double a1 = w1.norm(), a2 = w2.norm();
        if (a1 > 1e-15) G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a1, w1 / a1).toRotationMatrix() * G.topLeftCorner<3, 3>();
        if (a2 > 1e-15) C.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a2, w2 / a2).toRotationMatrix() * C.topLeftCorner<3, 3>();
        G.block<3, 1>(0, 3) += Eigen::Vector3d(nPoseT(rng), nPoseT(rng), nPoseT(rng));
        C.block<3, 1>(0, 3) += Eigen::Vector3d(nCamT(rng), nCamT(rng), nCamT(rng));
        Gs_prev = G; Cs_prev = C;
    }
    (void)0;
    // Tsai 旋转
    const size_t n = A.size();
    if (n == 0) { printf("no pairs\n"); return 1; }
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
    Eigen::AngleAxisd aaX(X.topLeftCorner<3, 3>());
    Eigen::Vector3d PnTrue = 2 * std::sin(aaX.angle() / 2) * aaX.axis();
    printf("Pcg  = %f %f %f  |%f|\n", Pcg(0), Pcg(1), Pcg(2), Pcg.norm());
    printf("Pn   = %f %f %f  |%f|\n", Pn(0), Pn(1), Pn(2), Pn.norm());
    printf("true = %f %f %f  |%f|\n", PnTrue(0), PnTrue(1), PnTrue(2), PnTrue.norm());
    return 0;
}
