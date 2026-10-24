// 解析雅可比验证: 单对 AX=XB, 解出精确 X 的 GN 行为(解析 J, 左扰动参数化)
#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>

static Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

int main()
{
    Eigen::Matrix4d A = Eigen::Matrix4d::Identity(), B = Eigen::Matrix4d::Identity();
    A.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()) *
                               Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY())).toRotationMatrix();
    A.block<3, 1>(0, 3) = Eigen::Vector3d(0.01, -0.02, 0.03);
    B.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(-0.25, Eigen::Vector3d::UnitY())).toRotationMatrix();
    B.block<3, 1>(0, 3) = Eigen::Vector3d(0.02, 0.01, -0.02);

    // 用 Tsai 精确解此对(单对只有 2 约束不足), 换 3 对
    // 目标: 找 X 满足 A X = X B (多对). 生成方式: 随机 X*, A_i 随机, B_i = X*^-1 A_i X*
    Eigen::Matrix4d Xs = Eigen::Matrix4d::Identity();
    Xs.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xs.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
    for (int i = 0; i < 3; ++i) {
        Eigen::Matrix4d Ai = Eigen::Matrix4d::Identity();
        Ai.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4 - i * 0.1, Eigen::Vector3d::UnitX()) *
                                    Eigen::AngleAxisd(-0.3 + i * 0.2, Eigen::Vector3d::UnitY()) *
                                    Eigen::AngleAxisd(0.2 + i * 0.15, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        Ai.block<3, 1>(0, 3) = Eigen::Vector3d(0.01 + i * 0.01, -0.02, 0.03 + i * 0.005);
        Eigen::Matrix4d Bi = Xs.inverse() * Ai * Xs;
        printf("pair %d: A*Xs - Xs*B = %.2e\n", i, (Ai * Xs - Xs * Bi).cwiseAbs().maxCoeff());
    }

    // 残差: phi = Log(Ra R Rb^T R^T) 近似反对称差; 用 rotation matrix difference 的对数
    // 关键: 大残差下 vec(Ra R - R Rb) 的反对称提取不是 log, 但梯度方向仍可用 LM
    // 检查: 从 Xs*^-1 初值(即恒等)出发, 解析 J(左扰动) LM 是否收敛到 Xs
    auto resid = [&](const Eigen::Matrix4d& X, Eigen::VectorXd& r, Eigen::MatrixXd* Jout) {
        const int nP = 3;
        r.resize(nP * 6);
        r.setZero();
        if (Jout) { Jout->resize(nP * 6, 6); Jout->setZero(); }
        for (int i = 0; i < nP; ++i) {
            Eigen::Matrix4d Ai = Eigen::Matrix4d::Identity();
            Ai.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4 - i * 0.1, Eigen::Vector3d::UnitX()) *
                                        Eigen::AngleAxisd(-0.3 + i * 0.2, Eigen::Vector3d::UnitY()) *
                                        Eigen::AngleAxisd(0.2 + i * 0.15, Eigen::Vector3d::UnitZ())).toRotationMatrix();
            Ai.block<3, 1>(0, 3) = Eigen::Vector3d(0.01 + i * 0.01, -0.02, 0.03 + i * 0.005);
            Eigen::Matrix4d Bi = Xs.inverse() * Ai * Xs;
            Eigen::Matrix3d E = Ai.topLeftCorner<3, 3>() * X.topLeftCorner<3, 3>() - X.topLeftCorner<3, 3>() * Bi.topLeftCorner<3, 3>();
            r.segment<3>(i * 6) = Eigen::Vector3d((E(2, 1) - E(1, 2)) / 2, (E(0, 2) - E(2, 0)) / 2, (E(1, 0) - E(0, 1)) / 2) * 180.0 / M_PI;
            r.segment<3>(i * 6 + 3) = ((Ai.topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity()) * X.block<3, 1>(0, 3)
                                       - X.topLeftCorner<3, 3>() * Bi.block<3, 1>(0, 3) + Ai.block<3, 1>(0, 3)) * 1000.0;
        }
    };
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    for (int it = 0; it < 50; ++it) {
        Eigen::VectorXd r;
        resid(X, r, nullptr);
        printf("it=%2d cost=%.6f\n", it, r.dot(r));
        // 数值雅可比(中心差分, 残差 deg/mm)
        Eigen::MatrixXd J(r.size(), 6);
        const double eps = 1e-6;
        for (int k = 0; k < 6; ++k) {
            Eigen::Matrix4d Xp = X, Xm = X;
            if (k < 3) {
                const Eigen::Vector3d w = Eigen::Vector3d::Unit(k) * eps;
                Xp.topLeftCorner<3, 3>() = (Eigen::Matrix3d::Identity() + skew(w)) * X.topLeftCorner<3, 3>();
                Xm.topLeftCorner<3, 3>() = (Eigen::Matrix3d::Identity() - skew(w)) * X.topLeftCorner<3, 3>();
            } else {
                Xp.block<3, 1>(0, 3)[k - 3] += eps;
                Xm.block<3, 1>(0, 3)[k - 3] -= eps;
            }
            Eigen::VectorXd rp, rm;
            resid(Xp, rp, nullptr);
            resid(Xm, rm, nullptr);
            J.col(k) = (rp - rm) / (2 * eps);
        }
        // LM with damping
        Eigen::MatrixXd JTJ = J.transpose() * J;
        Eigen::VectorXd JTr = -J.transpose() * r;
        double lambda = 1e-3;
        Eigen::Matrix<double, 6, 1> dx;
        bool ok = false;
        for (int tries = 0; tries < 20; ++tries) {
            Eigen::MatrixXd H = JTJ;
            H.diagonal().array() *= (1.0 + lambda);
            dx = H.ldlt().solve(JTr);
            // 候选
            Eigen::Matrix4d Xc = X;
            Xc.block<3, 1>(0, 3) += dx.head<3>();
            const double wn = dx.tail<3>().norm();
            if (wn > 1e-15)
                Xc.topLeftCorner<3, 3>() = Eigen::AngleAxisd(wn, dx.tail<3>().normalized()).toRotationMatrix() * X.topLeftCorner<3, 3>();
            Eigen::VectorXd rc;
            resid(Xc, rc, nullptr);
            if (rc.dot(rc) < r.dot(r)) {
                X = Xc;
                lambda = std::max(lambda * 0.3, 1e-9);
                ok = true;
                break;
            }
            lambda *= 5.0;
        }
        if (!ok || dx.norm() < 1e-10) break;
    }
    return 0;
}
