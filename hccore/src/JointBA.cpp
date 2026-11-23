#define _USE_MATH_DEFINES
#include <hccore/JointBA.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <string>

namespace hc {

namespace {

Eigen::Matrix4d toE(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}
cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}

Eigen::Matrix3d expSO3(const Eigen::Vector3d& w)
{
    const double a = w.norm();
    return a < 1e-15 ? Eigen::Matrix3d::Identity() : Eigen::AngleAxisd(a, w / a).toRotationMatrix();
}
Eigen::Vector3d logSO3(const Eigen::Matrix3d& R)
{
    const Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
}
// 位姿增量: 平移加法, 旋转左乘 Exp(dw) (与旧实现一致)
void applyPose(Eigen::Matrix4d& T, const Eigen::Vector3d& dt, const Eigen::Vector3d& dw)
{
    T.block<3, 1>(0, 3) += dt;
    T.topLeftCorner<3, 3>() = (expSO3(dw) * T.topLeftCorner<3, 3>()).eval();
}
Eigen::Matrix4d invRigid(const Eigen::Matrix4d& T)
{
    Eigen::Matrix4d I = Eigen::Matrix4d::Identity();
    const Eigen::Matrix3d Rt = T.topLeftCorner<3, 3>().transpose();
    I.topLeftCorner<3, 3>() = Rt;
    I.block<3, 1>(0, 3) = -Rt * T.block<3, 1>(0, 3);
    return I;
}

struct BaParams {
    Eigen::Matrix4d X;                 // 手眼
    double ip[9];                      // fx fy cx cy k1 k2 p1 p2 k3 (前 8 个可优化)
    std::vector<Eigen::Matrix4d> boards; // 每站 cam->board
    // 每站机器人位姿小修正 dG (左乘在 G 上): 机器人重复定位误差 ±0.1mm 级, 不建模会被吸收进手眼/内参 -- M3
    std::vector<Eigen::Matrix4d> dG;
};

// 投影: 板系点 -> 像素 (带畸变, 含 k3)
Eigen::Vector2d projectPt(const double* ip, const Eigen::Matrix4d& T, const Eigen::Vector3d& pb)
{
    const Eigen::Vector3d pc = T.topLeftCorner<3, 3>() * pb + T.block<3, 1>(0, 3);
    if (pc[2] < 1e-6) return { 1e6, 1e6 }; // 点在相机后方/贴近光心: 大残差, 不做除零/镜像投影
    const double x = pc[0] / pc[2], y = pc[1] / pc[2];
    const double r2 = x * x + y * y;
    const double radial = 1 + ip[4] * r2 + ip[5] * r2 * r2 + ip[8] * r2 * r2 * r2;
    const double dx = x * radial + 2 * ip[6] * x * y + ip[7] * (r2 + 2 * x * x);
    const double dy = y * radial + ip[6] * (r2 + 2 * y * y) + 2 * ip[7] * x * y;
    return { ip[0] * dx + ip[2], ip[1] * dy + ip[3] };
}

} // namespace

JointBaResult jointBundleAdjust(const Intrinsics& intr,
                                const cv::Matx44d& X0,
                                const std::vector<cv::Matx44d>& gripper2base,
                                const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                const std::vector<cv::Point3f>& boardPts,
                                bool eyeInHand,
                                const JointBaOptions& opt)
{
    const auto tStart = std::chrono::steady_clock::now();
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
    for (int s = 0; s < N; ++s)
        if (imagePoints[s].empty() || imagePoints[s].size() > boardPts.size()) {
            out.error = "站位 " + std::to_string(s + 1) + " 特征点数与标定板点数不匹配";
            return out;
        }

    // ---- 初值 ----
    BaParams P;
    P.X = toE(X0);
    P.ip[0] = intr.K.at<double>(0, 0);
    P.ip[1] = intr.K.at<double>(1, 1);
    P.ip[2] = intr.K.at<double>(0, 2);
    P.ip[3] = intr.K.at<double>(1, 2);
    for (int k = 0; k < 5; ++k) // k1 k2 p1 p2 k3
        P.ip[4 + k] = (int)intr.dist.total() > k ? intr.dist.at<double>(k) : 0.0;
    const bool optIntr = opt.optimizeIntr && N >= 10; // 站位少时内参病态, 强制关
    P.dG.assign(N, Eigen::Matrix4d::Identity());
    P.boards.resize(N);
    out.boards.resize(N);
    Intrinsics tmp = intr;
    for (int s = 0; s < N; ++s) {
        const std::vector<cv::Point3f> objS(boardPts.begin(), boardPts.begin() + imagePoints[s].size());
        if (!solveBoardPose(imagePoints[s], objS, tmp, out.boards[s])) {
            out.error = "站位 " + std::to_string(s + 1) + " PnP 初值失败";
            return out;
        }
        P.boards[s] = toE(out.boards[s]);
    }
    const auto bpt = [&boardPts](int j) {
        return Eigen::Vector3d(boardPts[j].x, boardPts[j].y, boardPts[j].z);
    };
    // 机器人位姿(眼在手外取逆, 与 AX=XB 主流程同构)
    std::vector<Eigen::Matrix4d> G(N);
    for (int i = 0; i < N; ++i) {
        G[i] = toE(gripper2base[i]);
        if (!eyeInHand) G[i] = invRigid(G[i]);
    }

    // ---- 手眼参数化: 扣除锁定的旋转 / 平移方向 ----
    const int nR = opt.lockHandEyeRotation ? 0 : 3;
    Eigen::MatrixXd Tb = Eigen::Matrix3d::Identity(); // 可优化的平移方向基 (3 x nT, 正交)
    if (!opt.lockedTransDirs.empty()) {
        Eigen::MatrixXd L(3, (Eigen::Index)opt.lockedTransDirs.size());
        int nl = 0;
        for (const auto& d : opt.lockedTransDirs)
            if (d.norm() > 1e-9) L.col(nl++) = d.normalized();
        if (nl > 0) {
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(L.leftCols(nl), Eigen::ComputeFullU);
            const auto sv = svd.singularValues();
            int rank = 0;
            for (int k = 0; k < (int)sv.size(); ++k)
                if (sv(k) > 1e-3) ++rank;
            Tb = svd.matrixU().rightCols(3 - rank);
        }
    }
    const int nT = (int)Tb.cols();
    const int nHE = nR + nT;
    const int nIntr = optIntr ? 8 : 0;
    const int offIntr = nHE, offBoard = nHE + nIntr, offDG = offBoard + 6 * N;
    const int nParam = offDG + 6 * N;

    // ---- 残差布局: [重投影 2*Σn_i] [链约束 6*N(N-1)/2] [机器人修正正则 6*N] ----
    std::vector<int> featOff(N + 1, 0);
    for (int i = 0; i < N; ++i) featOff[i + 1] = featOff[i] + 2 * (int)imagePoints[i].size();
    const int chainStart = featOff[N];
    std::vector<int> pa, pb;
    std::vector<std::vector<int>> pid(N, std::vector<int>(N, -1));
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            pid[i][j] = pid[j][i] = (int)pa.size();
            pa.push_back(i);
            pb.push_back(j);
        }
    const int nChain = (int)pa.size();
    const int regStart = chainStart + 6 * nChain;
    const int nResid = regStart + 6 * N;

    const double regTransMm = 0.5;   // 机器人修正 1σ 先验: 0.5mm(典型重复定位)
    const double regRotDeg = 0.05;   // 0.05deg
    const double chainKernel = 0.5;  // 链约束 Cauchy 核(deg/mm)
    // 链约束权重: 全连接 N(N-1)/2 对, 每站参与 N-1 对; 残差按 1/sqrt(N-1) 缩放, 使链项总量随 N 线性增长, 与重投影同阶
    const double handEyeW = 1.0 / std::sqrt((double)std::max(1, N - 1));

    // ---- 局部残差块 ----
    auto stationM = [&](const BaParams& Q, int i, const Eigen::Matrix4d* Xo = nullptr,
                        const Eigen::Matrix4d* Bo = nullptr, const Eigen::Matrix4d* dGo = nullptr) {
        // M_i = dG_i * G_i * X * B_i: 板在世界(眼在手外: 法兰)系位姿, 所有站应一致
        return Eigen::Matrix4d((dGo ? *dGo : Q.dG[i]) * G[i] * (Xo ? *Xo : Q.X) * (Bo ? *Bo : Q.boards[i]));
    };
    auto chainRes = [&](const Eigen::Matrix4d& Mi, const Eigen::Matrix4d& Mj) {
        const Eigen::Matrix4d D = Mj * invRigid(Mi);
        Eigen::Matrix<double, 6, 1> r;
        r.head<3>() = logSO3(D.topLeftCorner<3, 3>()) * (180.0 / M_PI) * handEyeW;
        r.tail<3>() = D.block<3, 1>(0, 3) * 1000.0 * handEyeW;
        return r;
    };
    auto reprojRes = [&](const double* ip, const Eigen::Matrix4d& B, int i, double* dst) {
        for (int j = 0; j < (int)imagePoints[i].size(); ++j) {
            const Eigen::Vector2d p = projectPt(ip, B, bpt(j));
            dst[2 * j] = p[0] - imagePoints[i][j].x;
            dst[2 * j + 1] = p[1] - imagePoints[i][j].y;
        }
    };
    auto regRes = [&](const Eigen::Matrix4d& dG, double* dst) {
        const Eigen::Vector3d w = logSO3(dG.topLeftCorner<3, 3>()) * (180.0 / M_PI) / regRotDeg;
        const Eigen::Vector3d t = dG.block<3, 1>(0, 3) * 1000.0 / regTransMm;
        for (int k = 0; k < 3; ++k) { dst[k] = w[k]; dst[3 + k] = t[k]; }
    };
    auto fullResid = [&](const BaParams& Q, Eigen::VectorXd& r) {
        r.resize(nResid);
        for (int i = 0; i < N; ++i) reprojRes(Q.ip, Q.boards[i], i, r.data() + featOff[i]);
        std::vector<Eigen::Matrix4d> M(N);
        for (int i = 0; i < N; ++i) M[i] = stationM(Q, i);
        for (int k = 0; k < nChain; ++k) r.segment<6>(chainStart + 6 * k) = chainRes(M[pa[k]], M[pb[k]]);
        for (int i = 0; i < N; ++i) regRes(Q.dG[i], r.data() + regStart + 6 * i);
    };
    auto reprojRms = [&](const BaParams& Q) {
        double s = 0;
        std::vector<double> buf;
        for (int i = 0; i < N; ++i) {
            buf.resize(2 * imagePoints[i].size());
            reprojRes(Q.ip, Q.boards[i], i, buf.data());
            for (double v : buf) s += v * v;
        }
        return std::sqrt(s / std::max(1, chainStart / 2));
    };

    // Cauchy 核尺度 (自动: 初值重投影残差中位数 * 2.5, 下限 0.1px)
    double c = opt.cauchyParam;
    if (c <= 0) {
        std::vector<double> rr;
        std::vector<double> buf;
        for (int i = 0; i < N; ++i) {
            buf.resize(2 * imagePoints[i].size());
            reprojRes(P.ip, P.boards[i], i, buf.data());
            for (size_t j = 0; j + 1 < buf.size(); j += 2) rr.push_back(std::hypot(buf[j], buf[j + 1]));
        }
        std::sort(rr.begin(), rr.end());
        c = std::max(0.1, rr[rr.size() / 2] * 2.5);
    }
    // 标准 Cauchy: rho = 0.5 c^2 log(1 + r^2/c^2), IRLS 行缩放 sqrt(w), w = 1/(1+r^2/c^2); 正则项为二次型
    auto kernelOf = [&](int k) { return k < chainStart ? c : chainKernel; };
    auto rhoOf = [&](int k, double rn) {
        if (k >= regStart) return 0.5 * rn * rn;
        const double cc = kernelOf(k);
        return 0.5 * cc * cc * std::log(1.0 + rn * rn / (cc * cc));
    };
    auto costOf = [&](const Eigen::VectorXd& r) {
        double s = 0;
        for (int k = 0; k < nResid; ++k) s += rhoOf(k, std::abs(r(k)));
        return s;
    };

    // 整步更新
    auto applyStep = [&](const BaParams& Q, const Eigen::VectorXd& dp, BaParams& Q2) {
        Q2 = Q;
        const Eigen::Vector3d dw = nR ? Eigen::Vector3d(dp.segment<3>(0)) : Eigen::Vector3d::Zero();
        const Eigen::Vector3d dt = nT ? Eigen::Vector3d(Tb * dp.segment(nR, nT)) : Eigen::Vector3d::Zero();
        applyPose(Q2.X, dt, dw);
        for (int k = 0; k < nIntr; ++k) Q2.ip[k] += dp(offIntr + k);
        for (int i = 0; i < N; ++i)
            applyPose(Q2.boards[i], dp.segment<3>(offBoard + 6 * i), dp.segment<3>(offBoard + 6 * i + 3));
        for (int i = 0; i < N; ++i)
            applyPose(Q2.dG[i], dp.segment<3>(offDG + 6 * i), dp.segment<3>(offDG + 6 * i + 3));
    };

    // ---- 稀疏数值雅可比(中心差分, 只重算受影响的残差块), 行已乘 sqrt-IRLS 权 ----
    // 旧实现: 稠密 J(nResid x nParam) 且每列重算全部残差, N=30 时每轮 ~750 次全量计算 + 上百 MB 内存
    const double eps = 1e-7;
    auto buildJ = [&](const BaParams& Q, const Eigen::VectorXd& w, Eigen::SparseMatrix<double>& J) {
        std::vector<Eigen::Triplet<double>> trip;
        trip.reserve((size_t)chainStart * (6 + nIntr) + (size_t)nChain * 6 * (nHE + 24) + (size_t)N * 36);
        auto push = [&](int row0, const double* rp, const double* rm, int n, int col) {
            for (int q = 0; q < n; ++q) {
                const double v = (rp[q] - rm[q]) / (2 * eps) * w(row0 + q);
                if (v != 0.0) trip.emplace_back(row0 + q, col, v);
            }
        };
        std::vector<Eigen::Matrix4d> M(N);
        for (int i = 0; i < N; ++i) M[i] = stationM(Q, i);

        // 手眼: 只影响链约束
        for (int k = 0; k < nHE; ++k) {
            Eigen::Vector3d dw = Eigen::Vector3d::Zero(), dt = Eigen::Vector3d::Zero();
            if (k < nR) dw[k] = eps; else dt = Tb.col(k - nR) * eps;
            Eigen::Matrix4d Xp = Q.X, Xm = Q.X;
            applyPose(Xp, dt, dw);
            applyPose(Xm, -dt, -dw);
            std::vector<Eigen::Matrix4d> Mp(N), Mm(N);
            for (int i = 0; i < N; ++i) { Mp[i] = stationM(Q, i, &Xp); Mm[i] = stationM(Q, i, &Xm); }
            for (int q = 0; q < nChain; ++q) {
                const auto rp = chainRes(Mp[pa[q]], Mp[pb[q]]);
                const auto rm = chainRes(Mm[pa[q]], Mm[pb[q]]);
                push(chainStart + 6 * q, rp.data(), rm.data(), 6, k);
            }
        }
        // 内参: 只影响重投影
        std::vector<double> bp, bm;
        for (int k = 0; k < nIntr; ++k) {
            double ipp[9], ipm[9];
            std::copy(Q.ip, Q.ip + 9, ipp);
            std::copy(Q.ip, Q.ip + 9, ipm);
            ipp[k] += eps;
            ipm[k] -= eps;
            for (int i = 0; i < N; ++i) {
                const int n = 2 * (int)imagePoints[i].size();
                bp.resize(n); bm.resize(n);
                reprojRes(ipp, Q.boards[i], i, bp.data());
                reprojRes(ipm, Q.boards[i], i, bm.data());
                push(featOff[i], bp.data(), bm.data(), n, offIntr + k);
            }
        }
        // 站 s 的位姿扰动 -> 所有含 s 的链约束
        auto pushChainOfStation = [&](int s, const Eigen::Matrix4d& Msp, const Eigen::Matrix4d& Msm, int col) {
            for (int j = 0; j < N; ++j) {
                if (j == s) continue;
                const int q = pid[s][j];
                const auto rp = (s < j) ? chainRes(Msp, M[j]) : chainRes(M[j], Msp);
                const auto rm = (s < j) ? chainRes(Msm, M[j]) : chainRes(M[j], Msm);
                push(chainStart + 6 * q, rp.data(), rm.data(), 6, col);
            }
        };
        for (int s = 0; s < N; ++s) {
            const int n = 2 * (int)imagePoints[s].size();
            for (int k = 0; k < 6; ++k) {
                Eigen::Vector3d dt = Eigen::Vector3d::Zero(), dw = Eigen::Vector3d::Zero();
                if (k < 3) dt[k] = eps; else dw[k - 3] = eps;
                // 板位姿: 重投影 + 链约束
                {
                    Eigen::Matrix4d Bp = Q.boards[s], Bm = Q.boards[s];
                    applyPose(Bp, dt, dw);
                    applyPose(Bm, -dt, -dw);
                    bp.resize(n); bm.resize(n);
                    reprojRes(Q.ip, Bp, s, bp.data());
                    reprojRes(Q.ip, Bm, s, bm.data());
                    const int col = offBoard + 6 * s + k;
                    push(featOff[s], bp.data(), bm.data(), n, col);
                    pushChainOfStation(s, stationM(Q, s, nullptr, &Bp), stationM(Q, s, nullptr, &Bm), col);
                }
                // 机器人修正: 链约束 + 正则
                {
                    Eigen::Matrix4d Gp = Q.dG[s], Gm = Q.dG[s];
                    applyPose(Gp, dt, dw);
                    applyPose(Gm, -dt, -dw);
                    const int col = offDG + 6 * s + k;
                    pushChainOfStation(s, stationM(Q, s, nullptr, nullptr, &Gp),
                                       stationM(Q, s, nullptr, nullptr, &Gm), col);
                    double rp[6], rm[6];
                    regRes(Gp, rp);
                    regRes(Gm, rm);
                    push(regStart + 6 * s, rp, rm, 6, col);
                }
            }
        }
        J.resize(nResid, nParam);
        J.setFromTriplets(trip.begin(), trip.end());
    };

    out.rmsBefore = reprojRms(P);

    // ---- LM ----
    double lambda = 1e-3;
    Eigen::VectorXd r;
    fullResid(P, r);
    double cost = costOf(r);
    for (int iter = 0; iter < 60; ++iter) {
        Eigen::VectorXd w(nResid);
        for (int k = 0; k < nResid; ++k) {
            if (k >= regStart) { w(k) = 1.0; continue; }
            const double cc = kernelOf(k);
            w(k) = std::sqrt(1.0 / (1.0 + r(k) * r(k) / (cc * cc)));
        }
        Eigen::SparseMatrix<double> J;
        buildJ(P, w, J);
        const Eigen::VectorXd rw = r.cwiseProduct(w);
        const Eigen::MatrixXd H0 = Eigen::MatrixXd(Eigen::SparseMatrix<double>(J.transpose() * J));
        const Eigen::VectorXd g = -(J.transpose() * rw);
        // 标准 LM: 被拒则 λ×10 重解, 接受则 λ×0.4
        bool accepted = false;
        BaParams Pn;
        Eigen::VectorXd dp, rn;
        double costN = cost;
        for (int tries = 0; tries < 10 && !accepted; ++tries) {
            Eigen::MatrixXd H = H0;
            H.diagonal().array() += lambda * H0.diagonal().array().max(1e-12);
            dp = H.ldlt().solve(g);
            if (dp.hasNaN()) { lambda = std::min(lambda * 10.0, 1e8); continue; }
            const double ndp = dp.norm();
            if (ndp > 1.0) dp *= 1.0 / ndp;
            applyStep(P, dp, Pn);
            fullResid(Pn, rn);
            costN = costOf(rn);
            accepted = costN < cost;
            if (!accepted) lambda = std::min(lambda * 10.0, 1e8);
        }
        if (!accepted) break; // λ 已很大仍无法下降: 视为收敛
        P = Pn;
        r = rn;
        const double rel = (cost - costN) / std::max(cost, 1e-300);
        cost = costN;
        lambda = std::max(lambda * 0.4, 1e-9);
        out.nIter = iter + 1;
        if (dp.norm() < 1e-10 || rel < 1e-10) break;
    }

    // ---- 输出 ----
    out.rmsAfter = reprojRms(P);
    out.handEye = toC(P.X);
    out.K = cv::Mat::eye(3, 3, CV_64F);
    out.K.at<double>(0, 0) = P.ip[0];
    out.K.at<double>(1, 1) = P.ip[1];
    out.K.at<double>(0, 2) = P.ip[2];
    out.K.at<double>(1, 2) = P.ip[3];
    out.dist = (cv::Mat_<double>(1, 5) << P.ip[4], P.ip[5], P.ip[6], P.ip[7], P.ip[8]);
    for (int i = 0; i < N; ++i) out.boards[i] = toC(P.boards[i]);
    for (int i = 0; i < N; ++i) {
        const double rt = logSO3(P.dG[i].topLeftCorner<3, 3>()).norm() * 180.0 / M_PI;
        const double tt = P.dG[i].block<3, 1>(0, 3).norm() * 1000.0;
        out.dGmaxRotDeg = std::max(out.dGmaxRotDeg, rt);
        out.dGmaxTransMm = std::max(out.dGmaxTransMm, tt);
        out.dGrmsTransMm += tt * tt;
    }
    out.dGrmsTransMm = std::sqrt(out.dGrmsTransMm / std::max(1, N));
    out.nParam = nParam;
    out.nLockedTransDirs = 3 - nT;
    out.handEyeRotLocked = (nR == 0);
    out.timeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    out.ok = true;
    return out;
}

JointBaResult jointBundleAdjust(const Intrinsics& intr,
                                const cv::Matx44d& X0,
                                const std::vector<cv::Matx44d>& gripper2base,
                                const std::vector<std::vector<cv::Point2f>>& imagePoints,
                                const std::vector<cv::Point3f>& boardPts,
                                bool eyeInHand,
                                bool optimizeIntr,
                                double cauchyParam)
{
    JointBaOptions o;
    o.optimizeIntr = optimizeIntr;
    o.cauchyParam = cauchyParam;
    return jointBundleAdjust(intr, X0, gripper2base, imagePoints, boardPts, eyeInHand, o);
}

} // namespace hc
