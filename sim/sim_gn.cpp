// Horaud 数值雅可比调试: 真值出发是否稳定, 初值出发发散方向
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
        if (!first) { A.push_back(Gprev.inverse() * G); B.push_back(Cprev * C.inverse()); }
        Gprev = G; Cprev = C; first = false;
    }

    auto gn = [&](Eigen::Matrix4d Xcur, int iters) {
        const int nA = (int)A.size();
        auto residual = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, Eigen::VectorXd& r) {
            for (int i = 0; i < nA; ++i) {
                const Eigen::Matrix3d Ra = A[i].topLeftCorner<3, 3>();
                const Eigen::Matrix3d Rb = B[i].topLeftCorner<3, 3>();
                const Eigen::Vector3d tb = B[i].block<3, 1>(0, 3);
                const Eigen::Matrix3d dRot = Ra * R - R * Rb;
                for (int rr = 0; rr < 3; ++rr)
                    for (int cc = 0; cc < 3; ++cc)
                        r(i * 12 + rr * 3 + cc) = dRot(rr, cc);
                r.segment<3>(i * 12 + 9) = (Ra - Eigen::Matrix3d::Identity()) * t + R * tb - t;
            }
        };
        const double eps = 1e-8;
        for (int it = 0; it < iters; ++it) {
            Eigen::Matrix3d R = Xcur.topLeftCorner<3, 3>();
            Eigen::Vector3d t = Xcur.block<3, 1>(0, 3);
            Eigen::VectorXd r(nA * 12);
            residual(R, t, r);
            Eigen::MatrixXd J(nA * 12, 6);
            for (int k = 0; k < 6; ++k) {
                Eigen::Matrix3d R2 = R;
                Eigen::Vector3d t2 = t;
                if (k < 3) {
                    const Eigen::Vector3d w = Eigen::Vector3d::Unit(k) * eps;
                    R2 = (Eigen::Matrix3d::Identity() + skew(w)) * R;
                } else {
                    t2[k - 3] += eps;
                }
                Eigen::VectorXd r2(nA * 12);
                residual(R2, t2, r2);
                J.col(k) = (r2 - r) / eps;
            }
            const Eigen::Matrix<double, 6, 1> dx =
                (J.transpose() * J).ldlt().solve(-J.transpose() * r);
            Eigen::Vector3d tn = t + dx.head<3>();
            const double w = dx.tail<3>().norm();
            Eigen::Matrix3d Rn = R;
            if (w > 1e-15)
                Rn = Eigen::AngleAxisd(w, dx.tail<3>().normalized()).toRotationMatrix() * R;
            Xcur.topLeftCorner<3, 3>() = Rn;
            Xcur.block<3, 1>(0, 3) = tn;
            if (it < 3 || it == iters - 1)
                printf("  it=%d |r|=%.3e dx=%.3e\n", it, r.norm(), dx.norm());
            if (dx.norm() < 1e-12) break;
        }
        return Xcur;
    };

    printf("from truth:\n");
    Eigen::Matrix4d Xr = gn(X, 10);
    printf("  dTrans after = %.4f mm\n", (Xr.block<3, 1>(0, 3) - X.block<3, 1>(0, 3)).norm() * 1000);
    return 0;
}
