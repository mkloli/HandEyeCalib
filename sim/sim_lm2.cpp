// 根因检查: 残差 phi 的反对称提取在恒等附近 OK, 但 X=Identity 时 Ra*I - I*Rb 的
// 反对称部分只反映 "Ra vs Rb 差", 不含 X 旋转的全部信息?
// 用解析推导: d/dw [vec(Ra R - R Rb)] 在 w=左扰动:
//   d = skew(w) Ra R - R Rb ... 即 d/dw_k = skew(e_k) Ra R - d/dw_k (R Rb)
//   R Rb 的左扰动: (I+skew(w))R Rb - R Rb = skew(w) R Rb
//   所以 d/dw_k = [skew(e_k) Ra R - skew(e_k) R Rb] = skew(e_k)(Ra R - R Rb)
// 反对称提取 vec: vec(skew(e_k) E) 其中 E = RaR - RRb
// 中心差分应给出同值. 检查残差本身: X=I 时 rot part 只约束 (Ra vs Rb),
// 但平移部分包含 t 的信息. 问题: rot part 对 X 旋转的依赖在 E 反对称部分可能欠秩?
// 直接算: E = Ra R - R Rb. 左扰动: E' = (I+sk(w))Ra R - (I+sk(w))R Rb = E + sk(w)E
// d vec_asym(E')/dw_k = vec_asym(skew(e_k) E)  -- 这依赖 E, 而 E 在解处 = 0 → 梯度恒 0!
// 这就是根因: 反对称提取残差在解附近梯度为 0(二阶小量), 大残差时也不对.
// 正确做法: 残差用 Log(Rb^T R^T Ra R) 向量, 梯度非零.
// 这里验证: 用 rotation log 残差的 GN.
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
    Eigen::Matrix4d Xs = Eigen::Matrix4d::Identity();
    Xs.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
                                Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Xs.block<3, 1>(0, 3) = Eigen::Vector3d(0.05, -0.08, 0.12);
    const int nP = 3;
    std::vector<Eigen::Matrix4d> A(nP), B(nP);
    for (int i = 0; i < nP; ++i) {
        A[i] = Eigen::Matrix4d::Identity();
        A[i].topLeftCorner<3, 3>() = (Eigen::AngleAxisd(0.4 - i * 0.1, Eigen::Vector3d::UnitX()) *
                                      Eigen::AngleAxisd(-0.3 + i * 0.2, Eigen::Vector3d::UnitY()) *
                                      Eigen::AngleAxisd(0.2 + i * 0.15, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        A[i].block<3, 1>(0, 3) = Eigen::Vector3d(0.01 + i * 0.01, -0.02, 0.03 + i * 0.005);
        B[i] = Xs.inverse() * A[i] * Xs;
    }
    // 残差: rot: Log(Rb^T R^T Ra R) * 180/pi; tr: (Ra-I)t - R tb + a (mm)
    auto resid = [&](const Eigen::Matrix4d& X, Eigen::VectorXd& r) {
        r.resize(nP * 6);
        r.setZero();
        for (int i = 0; i < nP; ++i) {
            const Eigen::Matrix3d& Ra = A[i].topLeftCorner<3, 3>();
            const Eigen::Matrix3d& Rb = B[i].topLeftCorner<3, 3>();
            const Eigen::Matrix3d& R = X.topLeftCorner<3, 3>();
            Eigen::Matrix3d E = Rb.transpose() * R.transpose() * Ra * R; // = I at solution
            Eigen::AngleAxisd aa(E);
            r.segment<3>(i * 6) = aa.angle() * aa.axis() * 180.0 / M_PI;
            r.segment<3>(i * 6 + 3) = ((Ra - Eigen::Matrix3d::Identity()) * X.block<3, 1>(0, 3)
                                       - R * B[i].block<3, 1>(0, 3) + A[i].block<3, 1>(0, 3)) * 1000.0;
        }
    };
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    for (int it = 0; it < 30; ++it) {
        Eigen::VectorXd r;
        resid(X, r);
        printf("it=%2d cost=%.6f\n", it, r.dot(r));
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
            resid(Xp, rp);
            resid(Xm, rm);
            J.col(k) = (rp - rm) / (2 * eps);
        }
        Eigen::MatrixXd JTJ = J.transpose() * J;
        Eigen::VectorXd JTr = -J.transpose() * r;
        double lambda = 1e-6;
        Eigen::Matrix<double, 6, 1> dx;
        bool ok = false;
        for (int tries = 0; tries < 25; ++tries) {
            Eigen::MatrixXd H = JTJ;
            H.diagonal().array() += lambda;
            dx = H.ldlt().solve(JTr);
            Eigen::Matrix4d Xc = X;
            Xc.block<3, 1>(0, 3) += dx.head<3>();
            const double wn = dx.tail<3>().norm();
            if (wn > 1e-15)
                Xc.topLeftCorner<3, 3>() = Eigen::AngleAxisd(wn, dx.tail<3>().normalized()).toRotationMatrix() * X.topLeftCorner<3, 3>();
            Eigen::VectorXd rc;
            resid(Xc, rc);
            if (rc.dot(rc) < r.dot(r)) {
                X = Xc;
                lambda = std::max(lambda * 0.3, 1e-12);
                ok = true;
                break;
            }
            lambda *= 5.0;
        }
        if (!ok || dx.norm() < 1e-10) break;
    }
    return 0;
}
