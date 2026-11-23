#define _USE_MATH_DEFINES
#include <hccore/HandEyeRefiner.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>

namespace hc {

namespace {

Eigen::Matrix3d skewVec(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

Eigen::Matrix4d toE(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}

double rotAngleDeg(const Eigen::Matrix3d& R)
{
    return std::acos(std::min(1.0, std::max(-1.0, (R.trace() - 1.0) / 2.0))) * 180.0 / M_PI;
}

// Cauchy 权: w = 1/(1+(r/c)^2), r 为归一化残差范数
double cauchyWeight(double r2, double c)
{
    return 1.0 / (1.0 + r2 / (c * c));
}

// Cauchy 代价: rho(s) = 0.5 c^2 log(1 + s/c^2), s = r^2 (标准 M 估计, 对应 IRLS 权 w = 1/(1+s/c^2))
double cauchyCost(double r2, double c)
{
    return 0.5 * c * c * std::log(1.0 + r2 / (c * c));
}

struct Increments {
    std::vector<Eigen::Matrix4d> A, B;
    std::vector<int> pi, pj;   // 每对对应的站位索引
};

// allPairs=true: 全部 i<j 组合 N(N-1)/2 对; false: 相邻 N-1 对
Increments buildIncrements(const HandEyeInput& in, bool eyeInHand, bool allPairs)
{
    Increments out;
    std::vector<Eigen::Matrix4d> G(in.gripper2base.size());
    for (size_t i = 0; i < G.size(); ++i) {
        G[i] = toE(in.gripper2base[i]);
        if (!eyeInHand) G[i] = G[i].inverse().eval();
    }
    const int N = (int)G.size();
    if (allPairs) {
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) { out.pi.push_back(i); out.pj.push_back(j); }
    } else {
        for (int i = 0; i + 1 < N; ++i) { out.pi.push_back(i); out.pj.push_back(i + 1); }
    }
    for (size_t k = 0; k < out.pi.size(); ++k) {
        const Eigen::Matrix4d Ci = toE(in.target2cam[out.pi[k]]);
        const Eigen::Matrix4d Cj = toE(in.target2cam[out.pj[k]]);
        out.A.push_back(G[out.pi[k]].inverse() * G[out.pj[k]]);
        out.B.push_back(Ci * Cj.inverse());
    }
    return out;
}

// 残差向量: 每对 6 维(旋转对数向量3 + 平移3), LM 状态 x=[w(3),t(3)] 增量左乘
auto makeResidual = [](const std::vector<Eigen::Matrix4d>& A,
                       const std::vector<Eigen::Matrix4d>& B,
                       const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                       std::vector<int> active, Eigen::VectorXd& r,
                       std::vector<double>* rotOut = nullptr, std::vector<double>* trOut = nullptr) {
    r.setZero();
    for (size_t k = 0; k < active.size(); ++k) {
        const int i = active[k];
        const Eigen::Matrix3d Ra = A[i].topLeftCorner<3, 3>();
        const Eigen::Matrix3d Rb = B[i].topLeftCorner<3, 3>();
        const Eigen::Vector3d ta = A[i].block<3, 1>(0, 3);
        const Eigen::Vector3d tb = B[i].block<3, 1>(0, 3);
        // 旋转残差: Log(Rb^T R^T Ra R) (解处=0, 梯度处处非零), deg
        Eigen::Matrix3d Elog = Rb.transpose() * R.transpose() * Ra * R;
        Eigen::AngleAxisd aaLog(Elog);
        Eigen::Vector3d rot;
        if (aaLog.angle() < 1e-12)
            rot.setZero();
        else
            rot = aaLog.angle() * aaLog.axis();
        Eigen::Vector3d tr = (Ra - Eigen::Matrix3d::Identity()) * t - R * tb + ta;
        // 旋转残差转 deg, 平移残差转 mm, 使雅可比各列量纲均衡
        r.segment<3>(k * 6) = rot * 180.0 / M_PI;
        r.segment<3>(k * 6 + 3) = tr * 1000.0;
        if (rotOut) (*rotOut)[k] = rotAngleDeg(Elog);
        if (trOut) (*trOut)[k] = tr.norm() * 1000;
    }
};

// 判定用的每对残差(带配对站号), 供"按站位聚合"打分
struct PairResiduals {
    std::vector<int> pi, pj;
    std::vector<double> rotDeg, transMm;
};

// 在给定解 X 处用"全对"(全部 i<j)重算每对残差。求解配对模式(allPairs)只决定解本身,
// 判定口径必须与它解耦: 相邻对模式下每站只出现在 1~2 对里, 取中位数等于取较大值,
// 与坏站配对的好站(只有那 1 对被抬高)得分会和坏站一样超阈, 谁先被删取决于序号 ->
// 误删邻站。全对聚合下坏站的所有对都偏大(中位数≈坏偏移), 好站只占 1/(N-1) 的对,
// 中位数仍是噪声水平。
PairResiduals fullPairResiduals(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X)
{
    PairResiduals out;
    const auto inc = buildIncrements(in, eyeInHand, true);
    const int n = (int)inc.A.size();
    if (n <= 0) return out;
    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);
    Eigen::Matrix4d Xe = toE(X);
    Eigen::VectorXd r(n * 6);
    out.rotDeg.assign(n, 0.0);
    out.transMm.assign(n, 0.0);
    makeResidual(inc.A, inc.B, Xe.topLeftCorner<3, 3>(), Xe.block<3, 1>(0, 3), active, r,
                 &out.rotDeg, &out.transMm);
    out.pi = inc.pi;
    out.pj = inc.pj;
    return out;
}

// 固定旋转场合的同类判定残差: 旋转已锁定, 只有平移方程 (Ra-I)t = Rx*tb - ta 可用
PairResiduals fullPairTranslationResiduals(const HandEyeInput& in, bool eyeInHand,
                                           const Eigen::Matrix3d& Rx, const Eigen::Vector3d& t)
{
    PairResiduals out;
    const int N = (int)in.gripper2base.size();
    if (N < 2) return out;
    std::vector<Eigen::Matrix4d> G(N);
    for (int i = 0; i < N; ++i) {
        G[i] = toE(in.gripper2base[i]);
        if (!eyeInHand) G[i] = G[i].inverse().eval();
    }
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            const Eigen::Matrix4d A = G[i].inverse() * G[j];
            const Eigen::Matrix4d B = toE(in.target2cam[i]) * toE(in.target2cam[j]).inverse();
            const Eigen::Vector3d res = (A.topLeftCorner<3, 3>() - Eigen::Matrix3d::Identity()) * t
                                        - Rx * B.block<3, 1>(0, 3) + A.block<3, 1>(0, 3);
            out.pi.push_back(i);
            out.pj.push_back(j);
            out.rotDeg.push_back(0.0);
            out.transMm.push_back(res.norm() * 1000.0);
        }
    return out;
}

} // namespace

RefineReport refineHandEye(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                           double cauchyParam, bool allPairs)
{
    RefineReport rep;
    if (in.gripper2base.size() < 3 || in.gripper2base.size() != in.target2cam.size()) {
        rep.error = "站位不足";
        return rep;
    }
    const auto inc = buildIncrements(in, eyeInHand, allPairs);
    const int n = (int)inc.A.size();
    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);

    Eigen::Matrix4d X = toE(X0);
    Eigen::VectorXd r(n * 6);
    std::vector<double> rot(n), tr(n);
    double c = cauchyParam;
    if (c <= 0) {
        // 自动核尺度: 以初值残差中位数*2.5 (mm), 下限 0.05mm
        makeResidual(inc.A, inc.B, X.topLeftCorner<3, 3>(), X.block<3, 1>(0, 3), active, r, &rot, &tr);
        std::vector<double> trSorted = tr;
        std::sort(trSorted.begin(), trSorted.end());
        c = std::max(0.1, trSorted[n / 2] * 2.0);
    }
    const double c0 = c; // 保存核尺度(后续不动)

    const double eps = 1e-6;
    double cost = std::numeric_limits<double>::max();
    for (int it = 0; it < 100; ++it) {
        Eigen::Matrix3d R = X.topLeftCorner<3, 3>();
        Eigen::Vector3d t = X.block<3, 1>(0, 3);
        makeResidual(inc.A, inc.B, R, t, active, r, &rot, &tr);
        // 鲁棒权(残差已统一 deg/mm 量纲)
        Eigen::VectorXd w((Eigen::Index)active.size());
        double costNew = 0;
        for (int k = 0; k < (int)active.size(); ++k) {
            const double rn = r.segment<3>(k * 6).norm();
            const double tn = r.segment<3>(k * 6 + 3).norm();
            const double rk = rn * rn + tn * tn;
            const double wk = cauchyWeight(rk, c);
            w(k) = wk;
            costNew += cauchyCost(rk, c);
        }
        // 数值雅可比(对活跃对)
        Eigen::MatrixXd J(active.size() * 6, 6);
        for (int k = 0; k < 6; ++k) {
            Eigen::Matrix3d R2 = R;
            Eigen::Vector3d t2 = t;
            if (k < 3) {
                const Eigen::Vector3d dw = Eigen::Vector3d::Unit(k) * eps;
                R2 = (Eigen::Matrix3d::Identity() + Eigen::Matrix3d(skewVec(dw))) * R;
            } else {
                t2[k - 3] += eps;
            }
            Eigen::VectorXd r2(active.size() * 6);
            r2.setZero();
            makeResidual(inc.A, inc.B, R2, t2, active, r2);
            J.col(k) = (r2 - r) / eps;
        }
        // IRLS: 正规方程 J^T W J dx = -J^T W r, 行缩放乘 sqrt(w) (旧实现乘 w 等价于 W^2)
        Eigen::VectorXd rw2(active.size() * 6);
        for (int q = 0; q < (int)active.size(); ++q) {
            rw2.segment<6>(q * 6) = r.segment<6>(q * 6) * std::sqrt(w(q));
        }
        // 加权雅可比行
        Eigen::MatrixXd Jw = J;
        for (int q = 0; q < (int)active.size(); ++q)
            Jw.middleRows<6>((Eigen::Index)q * 6) *= std::sqrt(w(q));
        const Eigen::Matrix<double, 6, 1> dx =
            (Jw.transpose() * Jw).ldlt().solve(-(Jw.transpose() * rw2));
        // 限步长 + 候选解
        Eigen::Matrix<double, 6, 1> step = dx;
        const double ndx = step.norm();
        if (ndx > 0.5) step *= 0.5 / ndx;
        // 雅可比列 0-2=旋转(dw), 3-5=平移(dt): 平移取 tail, 旋转取 head
        Eigen::Vector3d tn2 = t + step.tail<3>();
        const double wn = step.head<3>().norm();
        Eigen::Matrix3d Rn2 = R;
        if (wn > 1e-15)
            Rn2 = Eigen::AngleAxisd(wn, step.head<3>().normalized()).toRotationMatrix() * R;
        // 候选代价评估, 仅接受下降
        Eigen::VectorXd rc(active.size() * 6);
        rc.setZero();
        makeResidual(inc.A, inc.B, Rn2, tn2, active, rc);
        double costCand = 0;
        for (int k = 0; k < (int)active.size(); ++k) {
            const double rn = rc.segment<3>(k * 6).norm();
            const double tn3 = rc.segment<3>(k * 6 + 3).norm();
            const double rk = rn * rn + tn3 * tn3;
            costCand += cauchyCost(rk, c);
        }
        if (costCand >= costNew || std::isnan(costCand)) {
            // 步长逐步减半重试, 最多 8 次
            bool accepted = false;
            for (int h = 0; h < 8 && !accepted; ++h) {
                step *= 0.5;
                tn2 = t + step.tail<3>();
                const double wn3 = step.head<3>().norm();
                Rn2 = R;
                if (wn3 > 1e-15)
                    Rn2 = Eigen::AngleAxisd(wn3, step.head<3>().normalized()).toRotationMatrix() * R;
                makeResidual(inc.A, inc.B, Rn2, tn2, active, rc);
                costCand = 0;
                for (int k = 0; k < (int)active.size(); ++k) {
                    const double rn = rc.segment<3>(k * 6).norm();
                    const double tn3 = rc.segment<3>(k * 6 + 3).norm();
                    const double rk = rn * rn + tn3 * tn3;
                    costCand += cauchyCost(rk, c);
                }
                if (costCand < costNew) accepted = true;
            }
            if (!accepted) break; // 收敛
        }
        X.topLeftCorner<3, 3>() = Rn2;
        X.block<3, 1>(0, 3) = tn2;
        rep.nIter = it + 1;
        cost = costCand;
        if (ndx < 1e-12) break;
    }

    // 最终残差
    Eigen::Matrix3d R = X.topLeftCorner<3, 3>();
    Eigen::Vector3d t = X.block<3, 1>(0, 3);
    rep.rotDeg.resize(n);
    rep.transMm.resize(n);
    rep.weight.resize(n);
    rep.outlier.assign(n, false);
    rep.pairI = inc.pi;
    rep.pairJ = inc.pj;
    double sr = 0, st = 0;
    int nValid = 0;
    for (int i = 0; i < n; ++i) {
        const Eigen::Matrix3d Ra = inc.A[i].topLeftCorner<3, 3>();
        const Eigen::Matrix3d Rb = inc.B[i].topLeftCorner<3, 3>();
        const Eigen::Vector3d ta = inc.A[i].block<3, 1>(0, 3);
        const Eigen::Vector3d tb = inc.B[i].block<3, 1>(0, 3);
        Eigen::Matrix3d Elog = Rb.transpose() * R.transpose() * Ra * R;
        Eigen::AngleAxisd aaLog(Elog);
        rep.rotDeg[i] = aaLog.angle() * 180.0 / M_PI;
        const Eigen::Vector3d trE = (Ra - Eigen::Matrix3d::Identity()) * t - R * tb + ta;
        rep.transMm[i] = trE.norm() * 1000.0;
        rep.weight[i] = cauchyWeight(rep.rotDeg[i] * rep.rotDeg[i] + rep.transMm[i] * rep.transMm[i], c);
    }
    // 粗差判定: 残差 > 中位数*4 (旋转) 或 > 中位数*4 (平移)
    std::vector<double> rotS = rep.rotDeg, trS = rep.transMm;
    std::sort(rotS.begin(), rotS.end());
    std::sort(trS.begin(), trS.end());
    const double medR = rotS[n / 2], medT = trS[n / 2];
    for (int i = 0; i < n; ++i) {
        const bool o = rep.rotDeg[i] > std::max(0.05, medR * 4) || rep.transMm[i] > std::max(0.2, medT * 4);
        rep.outlier[i] = o;
        if (o) ++rep.nOutliers;
        else {
            sr += rep.rotDeg[i] * rep.rotDeg[i];
            st += rep.transMm[i] * rep.transMm[i];
            ++nValid;
        }
    }
    if (nValid > 0) {
        rep.rmsRotDeg = std::sqrt(sr / nValid);
        rep.rmsTransMm = std::sqrt(st / nValid);
    }
    for (int r = 0; r < 4; ++r)
        for (int cc = 0; cc < 4; ++cc)
            rep.T(r, cc) = X(r, cc);

    // ---- 不确定度: 收敛处重新算一次加权雅可比, cov = s0^2 * (Jw^T Jw)^-1 ----
    // 残差量纲已统一为 deg/mm, 对角开方直接就是各分量 1σ。
    // 自由度 = 残差数 - 6(参数); s0^2 用加权残差平方和归一。
    {
        Eigen::Matrix3d Rf = X.topLeftCorner<3, 3>();
        Eigen::Vector3d tf = X.block<3, 1>(0, 3);
        std::vector<int> allIdx(n);
        std::iota(allIdx.begin(), allIdx.end(), 0);
        Eigen::VectorXd rf(n * 6);
        rf.setZero();
        makeResidual(inc.A, inc.B, Rf, tf, allIdx, rf);
        // 收敛处的 Cauchy 权
        Eigen::VectorXd wf(n);
        // s0 用"保留对"的未加权残差估计: IRLS 的 Cauchy 权重会把大残差对压向 0,
        // 若用 w^2 r^2 累计, s0 会被系统性低估(实测小 3 个数量级) -> 区间过窄不可信。
        // 只剔除被核判定为粗差的对(w<0.25), 保留对按原残差计入。
        double s2 = 0;
        int nEff = 0;
        for (int k = 0; k < n; ++k) {
            const double rn = rf.segment<3>(k * 6).norm();
            const double tn = rf.segment<3>(k * 6 + 3).norm();
            wf(k) = cauchyWeight(rn * rn + tn * tn, c);
            if (wf(k) > 0.25) {
                s2 += rn * rn + tn * tn;
                ++nEff;
            }
        }
        Eigen::MatrixXd Jf(n * 6, 6);
        for (int k = 0; k < 6; ++k) {
            // 中心差分: 前向差分在此处会把平移列高估 ~2 个数量级(O(eps)截断误差
            // 在 deg/mm 混合量纲下不平衡), 导致协方差过小(实测 vs LOO 差 370 倍)
            Eigen::Matrix3d Rp = Rf, Rm = Rf;
            Eigen::Vector3d tp = tf, tm = tf;
            if (k < 3) {
                const Eigen::Vector3d dw = Eigen::Vector3d::Unit(k) * eps;
                Rp = (Eigen::Matrix3d::Identity() + Eigen::Matrix3d(skewVec(dw))) * Rf;
                Rm = (Eigen::Matrix3d::Identity() - Eigen::Matrix3d(skewVec(dw))) * Rf;
            } else {
                tp[k - 3] += eps;
                tm[k - 3] -= eps;
            }
            Eigen::VectorXd rp(n * 6), rm(n * 6);
            rp.setZero();
            rm.setZero();
            makeResidual(inc.A, inc.B, Rp, tp, allIdx, rp);
            makeResidual(inc.A, inc.B, Rm, tm, allIdx, rm);
            Jf.col(k) = (rp - rm) / (2 * eps);
        }
        // IRLS 等效加权: 正规方程为 J^T W J, 行缩放应乘 sqrt(w) (旧实现乘 w 相当于 W^2)
        for (int q = 0; q < n; ++q)
            Jf.middleRows<6>((Eigen::Index)q * 6) *= std::sqrt(wf(q));
        const Eigen::MatrixXd H = Jf.transpose() * Jf;
        // 自由度按"残差分量"计: 每对 6 个分量, 减 6 个参数 (旧实现按"对"计, 与 s2 口径不一致)
        const int dof = nEff * 6 - 6;
        if (dof > 0 && H.fullPivLu().isInvertible()) {
            const double s0sq = s2 / (double)dof;      // 单分量方差, 量纲 deg^2 / mm^2 混合
            const Eigen::MatrixXd cov = s0sq * H.inverse();
            // 单位换算: 参数是 rad(旋转增量) / m(平移), 残差是 deg / mm,
            // 故 cov 为参数单位 (rad^2, m^2), 需换算回 deg / mm (旧实现漏换算, 旋转小 57.3 倍, 平移小 1000 倍)
            const double kRot = 180.0 / M_PI, kTr = 1000.0;
            for (int k = 0; k < 3; ++k) {
                if (cov(k, k) >= 0) rep.sigmaRotDeg[k] = std::sqrt(cov(k, k)) * kRot;
                if (cov(k + 3, k + 3) >= 0) rep.sigmaTransMm[k] = std::sqrt(cov(k + 3, k + 3)) * kTr;
            }
            // 95% 置信半径: 3 自由度 chi2(0.95)=7.815 -> sqrt=2.795, 乘 1σ 范数
            const double k95 = std::sqrt(7.815);
            const Eigen::Vector3d sr2(rep.sigmaRotDeg[0], rep.sigmaRotDeg[1], rep.sigmaRotDeg[2]);
            const Eigen::Vector3d st2(rep.sigmaTransMm[0], rep.sigmaTransMm[1], rep.sigmaTransMm[2]);
            if ((sr2.array() >= 0).all()) rep.sigmaRot95Deg = k95 * sr2.norm();
            if ((st2.array() >= 0).all()) rep.sigmaTrans95Mm = k95 * st2.norm();
        }
    }
    rep.ok = true;
    return rep;
}

void looEstimateSigma(const HandEyeInput& in, bool eyeInHand, bool allPairs,
                      double& sigmaTransMm, double& sigmaRotDeg)
{
    sigmaTransMm = -1;
    sigmaRotDeg = -1;
    const int N = (int)in.gripper2base.size();
    if (N < 6 || (int)in.target2cam.size() != N) return; // 站太少, LOO 不稳
    const auto base = refineHandEye(in, eyeInHand,
                                    [&]{
                                        const auto c = solveHandEye(in, eyeInHand, allPairs);
                                        return c.ok ? c.T : cv::Matx44d::eye();
                                    }(), 0.0, allPairs);
    if (!base.ok) return;
    Eigen::Matrix3d R0;
    Eigen::Vector3d t0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) R0(r, c) = base.T(r, c);
        t0(r) = base.T(r, 3);
    }
    Eigen::Matrix3d Rt0 = R0.transpose();
    const double rot0 = std::acos(std::min(1.0, std::max(-1.0, (Rt0.trace() - 1) / 2)));
    double sT = 0, sR = 0;
    for (int k = 0; k < N; ++k) {
        HandEyeInput loo;
        for (int i = 0; i < N; ++i)
            if (i != k) {
                loo.gripper2base.push_back(in.gripper2base[i]);
                loo.target2cam.push_back(in.target2cam[i]);
            }
        const auto c = solveHandEye(loo, eyeInHand, allPairs);
        if (!c.ok) return;
        const auto f = refineHandEye(loo, eyeInHand, c.T, 0.0, allPairs);
        if (!f.ok) return;
        Eigen::Matrix3d R;
        Eigen::Vector3d t;
        for (int r = 0; r < 3; ++r) {
            for (int cc = 0; cc < 3; ++cc) R(r, cc) = f.T(r, cc);
            t(r) = f.T(r, 3);
        }
        sT += (t - t0).squaredNorm();
        const double dAng = std::acos(std::min(1.0, std::max(-1.0,
            ((R.transpose() * R0).trace() - 1) / 2)));
        sR += dAng * dAng;
    }
    (void)rot0;
    // LOO 传播: 去掉一站的解变化 δ_k ≈ 单站噪声的影响; 全解 sigma ≈ rms(δ_k)*sqrt((N-1)/N)?
    // 实用口径: sigma = rms(δ_k) * sqrt(N/(N-1)) * sqrt((N-1)/2) 系数有争议,
    // 取保守简单口径 sigma = rms(δ_k) (单站影响即解对该站噪声的敏感度, 1σ 量级)
    sigmaTransMm = std::sqrt(sT / N) * 1000.0;
    sigmaRotDeg = std::sqrt(sR / N) * 180.0 / M_PI;
}

OutlierResult rejectOutliers(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                             double threshRotDeg, double threshTransMm, bool allPairs)
{
    OutlierResult out;
    // 迭代剔除: 每轮从当前子集的闭式解重跑, 按"站位"聚合残差判定(一个坏站会污染 N-1 对)
    HandEyeInput in2 = in;
    std::vector<int> map2orig;
    for (size_t i = 0; i < in.gripper2base.size(); ++i) map2orig.push_back((int)i);
    // 每轮只删 1 站; 轮数上限 = 原站数 1/3 (超过说明数据整体有问题, 不应继续删)
    const int maxRounds = std::max(1, (int)in.gripper2base.size() / 3);
    for (int round = 0; round < maxRounds; ++round) {
        const auto closedIter = solveHandEye(in2, eyeInHand, allPairs);
        const cv::Matx44d Xstart = closedIter.ok ? closedIter.T : X0;
        RefineReport rp = refineHandEye(in2, eyeInHand, Xstart, 0.0, allPairs);
        if (!rp.ok) break;
        // 判定残差一律用全对在该解处重算(求解仍按 allPairs), 见 fullPairResiduals 注释
        const PairResiduals pr = fullPairResiduals(in2, eyeInHand, rp.T);
        const int np = (int)pr.rotDeg.size();
        if (np <= 0) break;
        // 阈值: 自动 = 中位数*4 (保底 0.05deg/0.2mm)
        double tr2 = threshRotDeg, tt2 = threshTransMm;
        if (tr2 <= 0 || tt2 <= 0) {
            std::vector<double> rotS = pr.rotDeg, trS = pr.transMm;
            std::sort(rotS.begin(), rotS.end());
            std::sort(trS.begin(), trS.end());
            if (tr2 <= 0) tr2 = std::max(0.05, rotS[np / 2] * 4);
            if (tt2 <= 0) tt2 = std::max(0.2, trS[np / 2] * 4);
        }
        // 按站位聚合: 该站参与所有对的残差取中位数(坏站的所有对都会偏大)
        const int ns = (int)in2.gripper2base.size();
        std::vector<std::vector<double>> rotOf(ns), trOf(ns);
        for (int k = 0; k < np; ++k) {
            rotOf[pr.pi[k]].push_back(pr.rotDeg[k]);
            trOf[pr.pi[k]].push_back(pr.transMm[k]);
            rotOf[pr.pj[k]].push_back(pr.rotDeg[k]);
            trOf[pr.pj[k]].push_back(pr.transMm[k]);
        }
        auto medOf = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::vector<bool> drop(ns, false);
        bool any = false;
        // 每轮只剔除"超阈最严重"的一个站(按 残差/阈值 归一化取最大), 再重解:
        // 一次全删会连锁误删 -- 坏站把相邻好站的对残差一起抬高(相邻对模式下尤甚)
        int worst = -1;
        double worstScore = 1.0;
        for (int s = 0; s < ns; ++s) {
            const double rs = medOf(rotOf[s]);
            const double ts = medOf(trOf[s]);
            const double score = std::max(rs / tr2, ts / tt2);
            if (score > worstScore) { worstScore = score; worst = s; }
        }
        if (worst >= 0) {
            drop[worst] = true;
            any = true;
        }
        if (!any) break;
        HandEyeInput in3;
        std::vector<int> map3;
        for (int i = 0; i < ns; ++i) {
            if (!drop[i]) {
                in3.gripper2base.push_back(in2.gripper2base[i]);
                in3.target2cam.push_back(in2.target2cam[i]);
                map3.push_back(map2orig[i]);
            }
        }
        if (in3.gripper2base.size() < 3) break; // 剔除后不足, 保留上一轮
        in2 = in3;
        map2orig = map3;
    }
    // 记录被剔除的原始站位
    std::vector<bool> kept(in.gripper2base.size(), false);
    for (int v : map2orig) kept[v] = true;
    for (size_t i = 0; i < in.gripper2base.size(); ++i)
        if (kept[i]) out.keepIdx.push_back((int)i);
        else out.outlierIdx.push_back((int)i);
    // 干净子集闭式解重跑 + 平差(初值不受粗差污染)
    if (in2.gripper2base.size() >= 3) {
        const auto closed2 = solveHandEye(in2, eyeInHand, allPairs);
        if (closed2.ok)
            out.final = refineHandEye(in2, eyeInHand, closed2.T, 0.0, allPairs);
        else
            out.final = refineHandEye(in2, eyeInHand, X0, 0.0, allPairs);
        // final 在 in2(干净子集) 上算: map2orig 把子集下标还原到原始输入下标
        out.finalSrcIdx = map2orig;
    } else {
        out.final = refineHandEye(in, eyeInHand, X0, 0.0, allPairs); // 剔除后站位不足, 保留全体结果
        out.finalSrcIdx.resize(in.gripper2base.size());
        std::iota(out.finalSrcIdx.begin(), out.finalSrcIdx.end(), 0);
    }
    return out;
}

// 锁定旋转模式的粗差剔除: 每轮从当前子集重解 solveTranslationWithFixedRotation,
// 按站位聚合"该站参与所有对"的平移残差中位数判定(旋转固定, 无旋转残差可用)。
// 每对平移残差 = AX=XB 平移方程 (Ra-I)t = Rx*tb - ta 的范数; 少轴场合 (Ra-I)
// 秩亏, 沿旋转轴分量对任何 t 都无法压低, 但所有站同病, 不影响按站位比较的相对大小。
OutlierResult rejectOutliersFixedRotation(const HandEyeInput& in, bool eyeInHand,
                                          const cv::Matx33d& Rfixed,
                                          const Eigen::Vector3d& priorT,
                                          double threshTransMm, bool allPairs)
{
    OutlierResult out;
    HandEyeInput in2 = in;
    std::vector<int> map2orig;
    for (size_t i = 0; i < in.gripper2base.size(); ++i) map2orig.push_back((int)i);

    Eigen::Matrix3d Rx;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) Rx(r, c) = Rfixed(r, c);

    for (int round = 0; round < 8; ++round) {
        const int ns = (int)in2.gripper2base.size();
        // 当前解
        const auto sol = solveTranslationWithFixedRotation(in2, eyeInHand, Rfixed, allPairs, priorT);
        if (!sol.ok) break;
        Eigen::Vector3d t(0, 0, 0);
        for (int r = 0; r < 3; ++r) t(r) = sol.T(r, 3);
        // 判定残差同样用全对重算(求解仍按 allPairs), 理由见 fullPairResiduals
        const PairResiduals pr = fullPairTranslationResiduals(in2, eyeInHand, Rx, t);
        const int np = (int)pr.transMm.size();
        if (np <= 0) break;
        std::vector<std::vector<double>> trOf(ns);
        for (int k = 0; k < np; ++k) {
            trOf[pr.pi[k]].push_back(pr.transMm[k]);
            trOf[pr.pj[k]].push_back(pr.transMm[k]);
        }
        double tt2 = threshTransMm;
        if (tt2 <= 0) {
            std::vector<double> s = pr.transMm;
            std::sort(s.begin(), s.end());
            tt2 = std::max(0.2, s[np / 2] * 4);
        }
        auto medOf = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::vector<bool> drop(ns, false);
        bool any = false;
        int worst = -1;
        double worstScore = 1.0; // 每轮只删最差的一个(同 rejectOutliers)
        for (int s = 0; s < ns; ++s) {
            const double score = medOf(trOf[s]) / tt2;
            if (score > worstScore) { worstScore = score; worst = s; }
        }
        if (worst >= 0) { drop[worst] = true; any = true; }
        if (!any) break;
        HandEyeInput in3;
        std::vector<int> map3;
        for (int i = 0; i < ns; ++i)
            if (!drop[i]) {
                in3.gripper2base.push_back(in2.gripper2base[i]);
                in3.target2cam.push_back(in2.target2cam[i]);
                map3.push_back(map2orig[i]);
            }
        if (in3.gripper2base.size() < 3) break;
        in2 = in3;
        map2orig = map3;
    }

    std::vector<bool> kept(in.gripper2base.size(), false);
    for (int v : map2orig) kept[v] = true;
    for (size_t i = 0; i < in.gripper2base.size(); ++i)
        if (kept[i]) out.keepIdx.push_back((int)i);
        else out.outlierIdx.push_back((int)i);

    // final 报告: 旋转=Rfixed、平移为干净子集的重解(不 refineHandEye --
    // 那是全 6DOF 的优化器, 对不可观构型会把旋转/平移拉向垃圾值, 见 H1)
    const HandEyeInput& inF = in2.gripper2base.size() >= 3 ? in2 : in;
    const auto solF = solveTranslationWithFixedRotation(inF, eyeInHand, Rfixed, allPairs, priorT);
    out.final.ok = solF.ok;
    out.final.error = solF.error;
    out.final.T = solF.T;
    out.final.rmsTransMm = solF.rmsTransMm;
    if (in2.gripper2base.size() >= 3) {
        out.finalSrcIdx = map2orig;
    } else {
        out.finalSrcIdx.resize(in.gripper2base.size());
        std::iota(out.finalSrcIdx.begin(), out.finalSrcIdx.end(), 0);
    }
    return out;
}

} // namespace hc
