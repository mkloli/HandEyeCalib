// 隔离测试 refineHandEye 核心: 把迭代逻辑独立复现, 每步打印代价与真实误差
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
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> ang(-40, 40), tr(-0.15, 0.15);
    std::normal_distribution<double> nR(0, 0.0003), nT(0, 0.0001);

    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    X.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);

    std::vector<Eigen::Matrix4d> A, B;
    Eigen::Matrix4d Gprev, Cprev;
    bool first = true;
    for (int i = 0; i < 15; ++i) {
        Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
        G.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(ang(rng) * M_PI / 180, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
        Eigen::Matrix4d C = (G * X).inverse();
        Eigen::Vector3d w1(nR(rng), nR(rng), nR(rng));
        const double a1 = w1.norm();
        if (a1 > 1e-15) G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a1, w1 / a1).toRotationMatrix() * G.topLeftCorner<3, 3>();
        G.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
        Eigen::Vector3d w2(nR(rng), nR(rng), nR(rng));
        const double a2 = w2.norm();
        if (a2 > 1e-15) C.topLeftCorner<3, 3>() = Eigen::AngleAxisd(a2, w2 / a2).toRotationMatrix() * C.topLeftCorner<3, 3>();
        C.block<3, 1>(0, 3) += Eigen::Vector3d(nT(rng), nT(rng), nT(rng));
        if (!first) {
            A.push_back(Gprev.inverse() * G);
            B.push_back(Cprev * C.inverse());
        }
        Gprev = G;
        Cprev = C;
        first = false;
    }
    const int n = (int)A.size();
    // 残差: 旋转deg + 平移mm
    auto makeR = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, Eigen::VectorXd& r) {
        r.resize(n * 6);
        r.setZero();
        for (int i = 0; i < n; ++i) {
            Eigen::Matrix3d E = A[i].topLeftCorner<3, 3>() * R - R * B[i].topLeftCorner<3, 3>();
            r.segment<3>(i * 6) = Eigen::Vector3d((E(2, 1) - E(1, 2)) / 2, (E(0, 2) - E(2, 0)) / 2, (E(1, 0) - E(0, 1)) / 2) * 180.0 / M_PI;
            r.segment<3>(i * 6 + 3) = ((A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity()) * t
                                       - R * B[i].block<3, 1>(0, 3) + A[i].block<3, 1>(0, 3)) * 1000.0;
        }
    };
    auto trueErr = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, double* dR, double* dT) {
        *dR = std::acos(std::min(1.0, std::max(-1.0,
            ((R.transpose() * X.topLeftCorner<3, 3>()).trace() - 1.0) / 2))) * 180 / M_PI;
        *dT = (t - X.block<3, 1>(0, 3)).norm() * 1000;
    };

    // 无权 GN, 残差 deg/mm 混合
    Eigen::Matrix3d R = X.topLeftCorner<3, 3>();
    Eigen::Vector3d t = X.block<3, 1>(0, 3);
    Eigen::VectorXd r;
    for (int it = 0; it < 15; ++it) {
        makeR(R, t, r);
        double dR, dT;
        trueErr(R, t, &dR, &dT);
        printf("it=%d |r|=%.6e  trueErr %.5f deg %.4f mm\n", it, r.norm(), dR, dT);
        Eigen::MatrixXd J(n * 6, 6);
        const double eps = 1e-8;
        for (int k = 0; k < 6; ++k) {
            Eigen::Matrix3d R2 = R;
            Eigen::Vector3d t2 = t;
            if (k < 3) R2 = (Eigen::Matrix3d::Identity() + skew(Eigen::Vector3d::Unit(k) * eps)) * R;
            else t2[k - 3] += eps;
            Eigen::VectorXd r2;
            makeR(R2, t2, r2);
            J.col(k) = (r2 - r) / eps;
        }
        printf("  J col norms:"); for (int k = 0; k < 6; ++k) printf(" %.3f", J.col(k).norm()); printf("\n"); Eigen::Matrix<double, 6, 1> dx = (J.transpose() * J).ldlt().solve(-J.transpose() * r); printf("  dx = [%f %f %f | %f %f %f]\n", dx(0), dx(1), dx(2), dx(3), dx(4), dx(5));
        t = t + dx.head<3>();
        const double wn = dx.tail<3>().norm();
        if (wn > 1e-15)
            R = Eigen::AngleAxisd(wn, dx.tail<3>().normalized()).toRotationMatrix() * R;
    }
    return 0;
}
