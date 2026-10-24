#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace {

Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

// 相邻对增量: A_i = G_{i-1}^-1 * G_i (与 B_i = C_{i-1} * C_i^-1 配对满足 AX=XB)
std::vector<cv::Matx44d> increments(const std::vector<cv::Matx44d>& T)
{
    std::vector<cv::Matx44d> out;
    for (size_t i = 1; i < T.size(); ++i)
        out.push_back(T[i - 1].inv() * T[i]);
    return out;
}

Eigen::Matrix4d toEigen(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            e(r, c) = m(r, c);
    return e;
}

double rotAngleDeg(const Eigen::Matrix3d& R)
{
    return std::acos(std::min(1.0, std::max(-1.0, (R.trace() - 1.0) / 2.0))) * 180.0 / M_PI;
}

// ---------- Tsai-Lenz ----------
Eigen::Matrix4d solveTsai(const std::vector<Eigen::Matrix4d>& A, const std::vector<Eigen::Matrix4d>& B)
{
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
    const double theta = 2 * std::asin(std::min(1.0, 0.5 * Pn.norm()));
    Eigen::Matrix3d Rx = Eigen::Matrix3d::Identity();
    if (Pn.norm() > 1e-15) {
        const Eigen::Matrix3d K = skew(Pn.normalized());
        Rx += std::sin(theta) * K + (1 - std::cos(theta)) * (K * K); // Rodrigues
    }
    // 平移: (Ra - I) tx = Rx*tb - ta
    Eigen::MatrixXd M2(3 * (int)n, 3);
    Eigen::VectorXd b2(3 * (int)n);
    row = 0;
    for (size_t i = 0; i < n; ++i) {
        M2.block<3, 3>(row, 0) = A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity();
        b2.segment<3>(row) = Rx * B[i].block<3, 1>(0, 3) - A[i].block<3, 1>(0, 3);
        row += 3;
    }
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() = Rx;
    X.block<3, 1>(0, 3) = M2.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b2);
    return X;
}

// ---------- Park (旋转轴最小二乘) ----------
// αi,βi 为 A,B 的单位旋转轴, M = Σ α β^T, Rx = U V^T 使 Rx α ≈ β
Eigen::Matrix3d solveRotationPark(const std::vector<Eigen::Matrix4d>& A, const std::vector<Eigen::Matrix4d>& B)
{
    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < A.size(); ++i) {
        Eigen::AngleAxisd a(A[i].topLeftCorner<3, 3>());
        Eigen::AngleAxisd b(B[i].topLeftCorner<3, 3>());
        M += a.axis() * b.axis().transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1;
        R = U * svd.matrixV().transpose();
    }
    return R;
}
Eigen::Matrix4d solvePark(const std::vector<Eigen::Matrix4d>& A, const std::vector<Eigen::Matrix4d>& B)
{
    const Eigen::Matrix3d Rx = solveRotationPark(A, B);
    Eigen::MatrixXd M(3 * (int)A.size(), 3);
    Eigen::VectorXd b(3 * (int)A.size());
    int row = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        M.block<3, 3>(row, 0) = A[i].topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity();
        b.segment<3>(row) = Rx * B[i].block<3, 1>(0, 3) - A[i].block<3, 1>(0, 3);
        row += 3;
    }
    Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
    X.topLeftCorner<3, 3>() = Rx;
    X.block<3, 1>(0, 3) = M.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
    return X;
}

// ---------- 非线性精化 (AX=XB 全残差高斯-牛顿, 数值雅可比) ----------
Eigen::Matrix4d solveHoraud(const std::vector<Eigen::Matrix4d>& A, const std::vector<Eigen::Matrix4d>& B,
                            const Eigen::Matrix4d& X0)
{
    const int nA = (int)A.size();
    // 残差: 每对 12 维 = vec(Ra*R - R*Rb) (9) + (Ra-I)t + R*tb - t (3)
    auto residual = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t, Eigen::VectorXd& r) {
        for (int i = 0; i < nA; ++i) {
            const Eigen::Matrix3d Ra = A[i].topLeftCorner<3, 3>();
            const Eigen::Matrix3d Rb = B[i].topLeftCorner<3, 3>();
            const Eigen::Vector3d tb = B[i].block<3, 1>(0, 3);
            const Eigen::Matrix3d dRot = Ra * R - R * Rb;
            for (int rr = 0; rr < 3; ++rr)
                for (int cc = 0; cc < 3; ++cc)
                    r(i * 12 + rr * 3 + cc) = dRot(rr, cc);
            r.segment<3>(i * 12 + 9) = (Ra - Eigen::Matrix3d::Identity()) * t - R * tb + A[i].block<3, 1>(0, 3);
        }
    };
    Eigen::Matrix4d X = X0;
    const double eps = 1e-8;
    for (int it = 0; it < 100; ++it) {
        Eigen::Matrix3d R = X.topLeftCorner<3, 3>();
        Eigen::Vector3d t = X.block<3, 1>(0, 3);
        Eigen::VectorXd r(nA * 12);
        r.setZero();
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
            r2.setZero();
            residual(R2, t2, r2);
            J.col(k) = (r2 - r) / eps;
        }
        Eigen::Matrix<double, 6, 1> dx =
            (J.transpose() * J).ldlt().solve(-J.transpose() * r);
        const double ndx = dx.norm();
        if (ndx > 0.5) dx *= 0.5 / ndx; // 阻尼限步长, 防发散
        Eigen::Vector3d tn = t + dx.head<3>();
        const double w = dx.tail<3>().norm();
        Eigen::Matrix3d Rn = R;
        if (w > 1e-15)
            Rn = Eigen::AngleAxisd(w, dx.tail<3>().normalized()).toRotationMatrix() * R;
        X.topLeftCorner<3, 3>() = Rn;
        X.block<3, 1>(0, 3) = tn;
        if (dx.norm() < 1e-12) break;
    }
    return X;
}

} // namespace

HandEyeReport solveHandEye(const HandEyeInput& in, bool eyeInHand)
{
    HandEyeReport rep;
    if (in.gripper2base.size() != in.target2cam.size() || in.gripper2base.size() < 3) {
        rep.error = "站位不足(至少 3 组位姿对)";
        return rep;
    }
    // 眼在手外: 对偶转换, 取机器人位姿的逆后套同一 AX=XB, 解 X 即 cam->base
    std::vector<cv::Matx44d> g2b;
    for (const auto& g : in.gripper2base)
        g2b.push_back(eyeInHand ? g : g.inv());

    const auto Acv = increments(g2b);
    // B_i = C_{i-1} * C_i^-1
    std::vector<cv::Matx44d> Bcv;
    for (size_t i = 1; i < in.target2cam.size(); ++i)
        Bcv.push_back(in.target2cam[i - 1] * in.target2cam[i].inv());
    std::vector<Eigen::Matrix4d> A, B;
    for (size_t i = 0; i < Acv.size(); ++i) { A.push_back(toEigen(Acv[i])); B.push_back(toEigen(Bcv[i])); }

    const Eigen::Matrix4d xTsai = solveTsai(A, B);
    const Eigen::Matrix4d xPark = solvePark(A, B);
    Eigen::Matrix4d xHoraud = xTsai;
    // 非线性精化仅在初值残差较小时进行, 防止数值雅可比在病态数据下发散
    {
        double r0 = 0;
        for (size_t i = 0; i < A.size(); ++i) {
            const Eigen::Matrix4d d = A[i] * xTsai - xTsai * B[i];
            r0 += d.squaredNorm();
        }
        const Eigen::Matrix4d xH = solveHoraud(A, B, xTsai);
        double r1 = 0;
        for (size_t i = 0; i < A.size(); ++i) {
            const Eigen::Matrix4d d = A[i] * xH - xH * B[i];
            r1 += d.squaredNorm();
        }
        if (r1 < r0) xHoraud = xH; // 只接受下降的解
    }

    double maxRot = 0, maxTr = 0;
    const Eigen::Matrix4d* trio[3] = { &xTsai, &xPark, &xHoraud };
    for (int k = 0; k < 3; ++k) {
        const Eigen::Matrix4d* X = trio[k];
        maxRot = std::max(maxRot, rotAngleDeg(X->topLeftCorner<3, 3>() * xTsai.topLeftCorner<3, 3>().transpose()));
        maxTr = std::max(maxTr, (X->block<3, 1>(0, 3) - xTsai.block<3, 1>(0, 3)).norm());
    }
    rep.spreadRotDeg = maxRot;
    rep.spreadTransMm = maxTr * 1000.0;

    const Eigen::Matrix4d Xsolved = xHoraud;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            rep.T(r, c) = Xsolved(r, c);

    // AX-XB 残差
    double sr = 0, st = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        const Eigen::Matrix4d d = A[i] * Xsolved - Xsolved * B[i];
        const double rr = rotAngleDeg(Eigen::Matrix3d::Identity() + d.topLeftCorner<3, 3>());
        const double rt = d.block<3, 1>(0, 3).norm();
        rep.pairRotDeg.push_back(rr);
        rep.pairTransMm.push_back(rt * 1000.0);
        sr += rr * rr; st += rt * rt;
    }
    rep.rmsRotDeg = std::sqrt(sr / A.size());
    rep.rmsTransMm = std::sqrt(st / A.size()) * 1000.0;
    rep.ok = true;
    return rep;
}

ObservabilityResult checkObservability(const HandEyeInput& in)
{
    ObservabilityResult obs;
    if (in.gripper2base.size() < 3) { obs.advice = "站位不足"; return obs; }
    Eigen::MatrixXd axes((Eigen::Index)in.gripper2base.size() - 1, 3);
    double maxRot = 0;
    for (size_t i = 1; i < in.gripper2base.size(); ++i) {
        Eigen::Matrix3d dR = toEigen(in.gripper2base[i].inv() * in.gripper2base[i - 1]).topLeftCorner<3, 3>();
        const double ang = std::acos(std::min(1.0, std::max(-1.0, (dR.trace() - 1) / 2)));
        maxRot = std::max(maxRot, ang * 180 / M_PI);
        Eigen::AngleAxisd aa(dR);
        for (int c = 0; c < 3; ++c) axes((Eigen::Index)i - 1, c) = aa.axis()(c);
    }
    obs.rotCoverageDeg = maxRot;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(axes, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto s = svd.singularValues();
    obs.cond = s.minCoeff() > 1e-12 ? s.maxCoeff() / s.minCoeff() : 1e12;
    if (maxRot < 10.0) {
        obs.advice = "旋转覆盖不足 10°, 建议站位间加大姿态变化";
    } else if (s.minCoeff() < 0.05) {
        obs.advice = "旋转轴分布退化(某方向缺旋转), 对应手眼分量不可观, 建议多方向变换姿态";
    } else {
        obs.ok = true;
        obs.advice = "可观测性良好";
    }
    return obs;
}
