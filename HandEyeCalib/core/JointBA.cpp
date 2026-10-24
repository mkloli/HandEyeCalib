#define _USE_MATH_DEFINES
#include "JointBA.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace hc {

namespace {

Eigen::Matrix3d skeww(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

Eigen::Matrix4d toE(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            e(r, c) = m(r, c);
    return e;
}
cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            m(r, c) = e(r, c);
    return m;
}

struct BaParams {
    // 手眼
    Eigen::Matrix4d X;
    // 内参: fx fy cx cy k1 k2 p1 p2 (8 个, k3 固定)
    double fx, fy, cx, cy, k1, k2, p1, p2;
    // 每站板位姿 (cam->board)
    std::vector<Eigen::Matrix4d> boards;
    bool optIntr;
};

// 投影: 板系点 -> 像素 (带畸变)
Eigen::Vector2d project(const BaParams& P, int s, const Eigen::Vector3d& pb)
{
    const Eigen::Matrix4d& T = P.boards[s];
    Eigen::Vector3d pc(
        T(0, 0) * pb[0] + T(0, 1) * pb[1] + T(0, 2) * pb[2] + T(0, 3),
        T(1, 0) * pb[0] + T(1, 1) * pb[1] + T(1, 2) * pb[2] + T(1, 3),
        T(2, 0) * pb[0] + T(2, 1) * pb[1] + T(2, 2) * pb[2] + T(2, 3));
    const double x = pc[0] / pc[2], y = pc[1] / pc[2];
    const double r2 = x * x + y * y;
    const double radial = 1 + P.k1 * r2 + P.k2 * r2 * r2;
    const double dx = x * radial + 2 * P.p1 * x * y + P.p2 * (r2 + 2 * x * x);
    const double dy = y * radial + P.p1 * (r2 + 2 * y * y) + 2 * P.p2 * x * y;
    return { P.fx * dx + P.cx, P.fy * dy + P.cy };
}

// 手眼约束残差(与 Refiner 同型): AX=XB, 每对 6 维 (rot deg + trans mm)
Eigen::Matrix<double, 6, 1> handEyeResid(const Eigen::Matrix4d& X,
                                         const Eigen::Matrix4d& A, const Eigen::Matrix4d& B)
{
    const Eigen::Matrix3d Ra = A.topLeftCorner<3, 3>();
    const Eigen::Matrix3d Rb = B.topLeftCorner<3, 3>();
    const Eigen::Matrix3d R = X.topLeftCorner<3, 3>();
    const Eigen::Vector3d t = X.block<3, 1>(0, 3);
    Eigen::Matrix3d Elog = Rb.transpose() * R.transpose() * Ra * R;
    Eigen::AngleAxisd aa(Elog);
    Eigen::Matrix<double, 6, 1> r;
    r.segment<3>(0) = aa.angle() * aa.axis() * 180.0 / M_PI;
    r.segment<3>(3) = ((Ra - Eigen::Matrix3d::Identity()) * t - R * B.block<3, 1>(0, 3)
                       + A.block<3, 1>(0, 3)) * 1000.0;
    return r;
}

} // namespace

JointBaResult jointBundleAdjust(const Intrinsics& intr,
                                const cv::Matx44d& X0,
                                const std::vector<cv::Matx44d>& gripper2base,
                                const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                const std::vector<cv::Point3f>& boardPts,
                                bool eyeInHand,
                                bool optimizeIntr,
                                double cauchyParam)
{
    JointBaResult out;
    const int N = (int)gripper2base.size();
    if (N < 3 || (int)imagePoints.size() != N) {
        out.error = "站位不足或数据不齐";
        return out;
    }
    if (!intr.valid) {
        out.error = "需要内参初值";
        return out;
    }

    // ---- 初值 ----
    BaParams P;
    P.X = toE(X0);
    P.fx = intr.K.at<double>(0, 0);
    P.fy = intr.K.at<double>(1, 1);
    P.cx = intr.K.at<double>(0, 2);
    P.cy = intr.K.at<double>(1, 2);
    P.k1 = intr.dist.total() > 0 ? intr.dist.at<double>(0) : 0;
    P.k2 = intr.dist.total() > 1 ? intr.dist.at<double>(1) : 0;
    P.p1 = intr.dist.total() > 2 ? intr.dist.at<double>(2) : 0;
    P.p2 = intr.dist.total() > 3 ? intr.dist.at<double>(3) : 0;
    P.optIntr = optimizeIntr && N >= 10; // 站位少时内参病态, 强制关
    Intrinsics tmp = intr;
    // 每站板位姿初值: PnP
    P.boards.resize(N);
    out.boards.resize(N);
    for (int s = 0; s < N; ++s) {
        if (!solveBoardPose(imagePoints[s], boardPts, tmp, out.boards[s]))
            return { false, "站位 " + std::to_string(s + 1) + " PnP 初值失败" };
        P.boards[s] = toE(out.boards[s]);
    }

    const auto bpts = [&boardPts](int j) {
        return Eigen::Vector3d(boardPts[j].x, boardPts[j].y, boardPts[j].z);
    };
    // 机器人增量对 (AX=XB 用)
    std::vector<Eigen::Matrix4d> G(N), A(N - 1), B(N - 1);
    for (int i = 0; i < N; ++i) {
        G[i] = toE(gripper2base[i]);
        if (!eyeInHand) G[i] = G[i].inverse().eval();
    }
    for (int i = 0; i < N - 1; ++i) {
        A[i] = G[i].inverse() * G[i + 1];
        // B_i = C_i-1 * C_i^-1, C 由手眼约束推出: board_base = G_i * X_handEye... 用当前板位姿链:
        // EiH: cam_i = G_i^-1 * (board_world 固定) => C_i = G_i^-1 * Cw (Cw=世界板位姿)
        // 推 B: B_i = C_i-1 * C_i^-1 = (G_i-1^-1 Cw)(Cw^-1 G_i) = G_i-1^-1 G_i = A_i (无手眼!)
        // 正确链: 手眼约束下板位姿与机器人位姿的关系:
        //   EiH: board 系点在世界系投影不变 => G_i * X * boardCam_i = const
        //   => X * boardCam_i = G_i^-1 * const = (手眼把 cam 变换到 flange, board 世界位姿固定)
        // 用参数化直接约束: X * P.boards[i] = G_i^-1 * W  (W=世界板位姿, 常量)
        // 消去 W: X * B_0 = G_0^-1 W, 对任意 i: X*B_i 与 G_i^-1 W 应一致
        // 残差: G_i * X * B_i = W (i 全等) => 相邻差: G_i X B_i (G_i-1 X B_i-1)^-1 = I
        B[i] = P.boards[i]; // 占位, 实际残差在 resid() 里直接算
    }
    // 手眼残差直接用: E_i = G_i * X * B_i, 相邻 E_i * E_{i-1}^-1 应为 I
    // 等价: A'_i = G_i^-1 G_{i+1} 与 B'_i = (G_i X B_i)^-1 (G_{i+1} X B_{i+1}) 满足 AX=XB

    // ---- 残差计算 ----
    int nFeat = (int)imagePoints[0].size();
    auto cost = [&](const BaParams& P, double* rmsOut = nullptr,
                    std::vector<double>* cauchyOut = nullptr) {
        double s = 0, sw = 0;
        int n = 0;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < (int)imagePoints[i].size(); ++j) {
                const Eigen::Vector2d p = project(P, i, bpts(j));
                const double dx = p[0] - imagePoints[i][j].x;
                const double dy = p[1] - imagePoints[i][j].y;
                const double r2 = dx * dx + dy * dy;
                s += r2;
                ++n;
                if (cauchyOut) cauchyOut->push_back(std::sqrt(r2));
                sw += 1;
            }
        if (rmsOut) *rmsOut = std::sqrt(s / std::max(1, n));
        return s;
    };
    (void)A; (void)B;

    double rms0;
    cost(P, &rms0);
    out.rmsBefore = rms0;

    // ---- LM (数值雅可比, 稠密) ----
    // 参数布局: [手眼 w3 t3] [内参 8 (可选)] [板位姿 6*N]
    const int nIntr = P.optIntr ? 8 : 0;
    const int nParam = 6 + nIntr + 6 * N;
    const int nResid = N * nFeat * 2 + (N - 1) * 6; // 重投影 + 手眼链约束
    const double eps = 1e-7;
    double lambda = 1e-3;

    auto paramDelta = [&](BaParams& P2, const Eigen::VectorXd& dp) {
        P2 = P;
        Eigen::Matrix3d R = P.X.topLeftCorner<3, 3>();
        Eigen::Vector3d t = P.X.block<3, 1>(0, 3);
        t += dp.segment<3>(0);
        const double w = dp.segment<3>(3).norm();
        if (w > 1e-15)
            R = Eigen::AngleAxisd(w, dp.segment<3>(3).normalized()).toRotationMatrix() * R;
        P2.X.topLeftCorner<3, 3>() = R;
        P2.X.block<3, 1>(0, 3) = t;
        int base = 6;
        if (nIntr) {
            P2.fx += dp(base); P2.fy += dp(base + 1); P2.cx += dp(base + 2); P2.cy += dp(base + 3);
            P2.k1 += dp(base + 4); P2.k2 += dp(base + 5); P2.p1 += dp(base + 6); P2.p2 += dp(base + 7);
            base += 8;
        }
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix3d Rb = P.boards[i].topLeftCorner<3, 3>();
            Eigen::Vector3d tb = P.boards[i].block<3, 1>(0, 3);
            tb += dp.segment<3>(base + i * 6);
            const double wb = dp.segment<3>(base + i * 6 + 3).norm();
            if (wb > 1e-15)
                Rb = Eigen::AngleAxisd(wb, dp.segment<3>(base + i * 6 + 3).normalized()).toRotationMatrix() * Rb;
            P2.boards[i].topLeftCorner<3, 3>() = Rb;
            P2.boards[i].block<3, 1>(0, 3) = tb;
        }
    };

    auto fullResid = [&](const BaParams& P, Eigen::VectorXd& r, Eigen::VectorXd* wgt) {
        r.setZero();
        int row = 0;
        // 重投影
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < (int)imagePoints[i].size(); ++j) {
                const Eigen::Vector2d p = project(P, i, bpts(j));
                r(row++) = p[0] - imagePoints[i][j].x;
                r(row++) = p[1] - imagePoints[i][j].y;
            }
        // 手眼链约束: M_i = G_i * X * B_i, 相邻 M_i * M_{i-1}^-1 ≈ I
        std::vector<Eigen::Matrix4d> M(N);
        for (int i = 0; i < N; ++i)
            M[i] = G[i] * P.X * P.boards[i];
        for (int i = 1; i < N; ++i) {
            const Eigen::Matrix4d D = M[i] * M[i - 1].inverse();
            Eigen::Matrix3d Elog = D.topLeftCorner<3, 3>();
            Eigen::AngleAxisd aa(Elog);
            r.segment<3>(row) = aa.angle() * aa.axis() * 180.0 / M_PI;
            r.segment<3>(row + 3) = D.block<3, 1>(0, 3) * 1000.0;
            row += 6;
        }
        (void)wgt;
    };

    // Cauchy 核尺度 (自动: 初值重投影残差中位数*2.5)
    double c = cauchyParam;
    if (c <= 0) {
        std::vector<double> rr;
        BaParams P0 = P;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < (int)imagePoints[i].size(); ++j) {
                const Eigen::Vector2d p = project(P0, i, bpts(j));
                rr.push_back(std::hypot(p[0] - imagePoints[i][j].x, p[1] - imagePoints[i][j].y));
            }
        std::sort(rr.begin(), rr.end());
        c = std::max(0.1, rr[rr.size() / 2] * 2.5);
    }
    const double handEyeW = 1.0; // 手眼约束权重 (相对 px 残差)

    for (int iter = 0; iter < 60; ++iter) {
        Eigen::VectorXd r(nResid);
        fullResid(P, r, nullptr);
        // 权重
        Eigen::VectorXd w(nResid);
        for (int k = 0; k < nResid; ++k) {
            const double rn = std::abs(r(k));
            const double cc = (k < N * nFeat * 2) ? c : 0.5; // 手Eye约束用 0.5(deg/mm) 核
            w(k) = 1.0 / (1.0 + (rn * rn) / (cc * cc));
        }
        // 雅可比 (数值, 逐参数)
        Eigen::MatrixXd J(nResid, nParam);
        for (int p = 0; p < nParam; ++p) {
            Eigen::VectorXd dp = Eigen::VectorXd::Zero(nParam);
            dp(p) = eps;
            BaParams Pp, Pm;
            paramDelta(Pp, dp);
            dp(p) = -eps;
            paramDelta(Pm, dp);
            Eigen::VectorXd rp(nResid), rm(nResid);
            fullResid(Pp, rp, nullptr);
            fullResid(Pm, rm, nullptr);
            J.col(p) = (rp - rm) / (2 * eps);
            for (int k = 0; k < nResid; ++k) J(k, p) *= w(k);
        }
        Eigen::VectorXd rw(nResid);
        for (int k = 0; k < nResid; ++k) rw(k) = r(k) * w(k);
        Eigen::MatrixXd H = J.transpose() * J;
        H.diagonal().array() *= (1.0 + lambda);
        Eigen::VectorXd g = -J.transpose() * rw;
        Eigen::VectorXd dp = H.ldlt().solve(g);
        if (dp.hasNaN()) { out.error = "LM 步出现 NaN"; break; }
        // 步长限制
        const double ndp = dp.norm();
        if (ndp > 1.0) dp *= 1.0 / ndp;
        // 代价比较 (加权)
        auto wcost = [&](const BaParams& Px) {
            Eigen::VectorXd rx(nResid);
            fullResid(Px, rx, nullptr);
            double s = 0;
            for (int k = 0; k < nResid; ++k) {
                const double rn = std::abs(rx(k));
                const double cc = (k < N * nFeat * 2) ? c : 0.5;
                const double wk = 1.0 / (1.0 + (rn * rn) / (cc * cc));
                s += 0.5 * wk * rn * rn;
            }
            return s;
        };
        const double c0 = wcost(P);
        BaParams Pn;
        paramDelta(Pn, dp);
        double c1 = wcost(Pn);
        bool accepted = c1 < c0;
        for (int h = 0; !accepted && h < 6; ++h) {
            dp *= 0.5;
            paramDelta(Pn, dp);
            c1 = wcost(Pn);
            accepted = c1 < c0;
        }
        if (!accepted) break;
        P = Pn;
        lambda = std::max(lambda * 0.4, 1e-9);
        out.nIter = iter + 1;
        if (dp.norm() < 1e-10) break;
    }

    // 输出
    double rms1;
    cost(P, &rms1);
    out.rmsAfter = rms1;
    out.handEye = toC(P.X);
    out.K = cv::Mat::eye(3, 3, CV_64F);
    out.K.at<double>(0, 0) = P.fx;
    out.K.at<double>(1, 1) = P.fy;
    out.K.at<double>(0, 2) = P.cx;
    out.K.at<double>(1, 2) = P.cy;
    out.dist = (cv::Mat_<double>(1, 5) << P.k1, P.k2, P.p1, P.p2, 0);
    out.boards.resize(N);
    for (int i = 0; i < N; ++i) out.boards[i] = toC(P.boards[i]);
    out.ok = true;
    return out;
}

} // namespace hc
