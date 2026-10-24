#define _USE_MATH_DEFINES
#include "HandEyeRefiner.h"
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

struct Increments {
    std::vector<Eigen::Matrix4d> A, B;
};

Increments buildIncrements(const HandEyeInput& in, bool eyeInHand)
{
    Increments out;
    for (size_t i = 1; i < in.gripper2base.size(); ++i) {
        Eigen::Matrix4d Gprev = toE(in.gripper2base[i - 1]);
        Eigen::Matrix4d G = toE(in.gripper2base[i]);
        if (!eyeInHand) { Gprev = Gprev.inverse(); G = G.inverse(); }
        Eigen::Matrix4d Cprev = toE(in.target2cam[i - 1]);
        Eigen::Matrix4d C = toE(in.target2cam[i]);
        out.A.push_back(Gprev.inverse() * G);
        out.B.push_back(Cprev * C.inverse());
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

} // namespace

RefineReport refineHandEye(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                           double cauchyParam)
{
    RefineReport rep;
    if (in.gripper2base.size() < 3 || in.gripper2base.size() != in.target2cam.size()) {
        rep.error = "站位不足";
        return rep;
    }
    const auto inc = buildIncrements(in, eyeInHand);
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
            costNew += 0.5 * wk * (rn * rn + tn * tn + c * c * std::log(1.0 + (rn * rn + tn * tn) / (c * c)));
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
        Eigen::VectorXd rw2(active.size() * 6);
        for (int q = 0; q < (int)active.size(); ++q) {
            rw2.segment<6>(q * 6) = r.segment<6>(q * 6) * w(q);
        }
        // 加权雅可比行
        Eigen::MatrixXd Jw = J;
        for (int q = 0; q < (int)active.size(); ++q)
            Jw.middleRows<6>((Eigen::Index)q * 6) *= w(q);
        const Eigen::Matrix<double, 6, 1> dx =
            (Jw.transpose() * Jw).ldlt().solve(-(Jw.transpose() * rw2));
        // 限步长 + 候选解
        Eigen::Matrix<double, 6, 1> step = dx;
        const double ndx = step.norm();
        if (ndx > 0.5) step *= 0.5 / ndx;
        Eigen::Vector3d tn2 = t + step.head<3>();
        const double wn = step.tail<3>().norm();
        Eigen::Matrix3d Rn2 = R;
        if (wn > 1e-15)
            Rn2 = Eigen::AngleAxisd(wn, step.tail<3>().normalized()).toRotationMatrix() * R;
        // 候选代价评估, 仅接受下降
        Eigen::VectorXd rc(active.size() * 6);
        rc.setZero();
        makeResidual(inc.A, inc.B, Rn2, tn2, active, rc);
        double costCand = 0;
        for (int k = 0; k < (int)active.size(); ++k) {
            const double rn = rc.segment<3>(k * 6).norm();
            const double tn3 = rc.segment<3>(k * 6 + 3).norm();
            const double rk = rn * rn + tn3 * tn3;
            const double wk = cauchyWeight(rk, c);
            costCand += 0.5 * wk * (rk + c * c * std::log(1.0 + rk / (c * c)));
        }
        if (costCand >= costNew || std::isnan(costCand)) {
            // 步长逐步减半重试, 最多 8 次
            bool accepted = false;
            for (int h = 0; h < 8 && !accepted; ++h) {
                step *= 0.5;
                tn2 = t + step.head<3>();
                const double wn3 = step.tail<3>().norm();
                Rn2 = R;
                if (wn3 > 1e-15)
                    Rn2 = Eigen::AngleAxisd(wn3, step.tail<3>().normalized()).toRotationMatrix() * R;
                makeResidual(inc.A, inc.B, Rn2, tn2, active, rc);
                costCand = 0;
                for (int k = 0; k < (int)active.size(); ++k) {
                    const double rn = rc.segment<3>(k * 6).norm();
                    const double tn3 = rc.segment<3>(k * 6 + 3).norm();
                    const double rk = rn * rn + tn3 * tn3;
                    const double wk = cauchyWeight(rk, c);
                    costCand += 0.5 * wk * (rk + c * c * std::log(1.0 + rk / (c * c)));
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
    rep.ok = true;
    return rep;
}

OutlierResult rejectOutliers(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X0,
                             double threshRotDeg, double threshTransMm)
{
    OutlierResult out;
    // 第一轮: 全体平差(仅用于识别粗差; 自动核尺度)
    RefineReport rep = refineHandEye(in, eyeInHand, X0, 0.0);
    const int n = (int)rep.rotDeg.size();
    // 阈值: 自动 = 中位数*4 (保底 0.05deg/0.2mm)
    double thR = threshRotDeg, thT = threshTransMm;
    if (thR <= 0 || thT <= 0) {
        std::vector<double> rotS = rep.rotDeg, trS = rep.transMm;
        std::sort(rotS.begin(), rotS.end());
        std::sort(trS.begin(), trS.end());
        if (thR <= 0) thR = std::max(0.05, rotS[n / 2] * 4);
        if (thT <= 0) thT = std::max(0.2, trS[n / 2] * 4);
    }
    // 构建剔除后的输入: 粗差对 -> 标记两端站位; 迭代剔除直到无新粗差
    HandEyeInput in2 = in;
    std::vector<int> map2orig;
    for (size_t i = 0; i < in.gripper2base.size(); ++i) map2orig.push_back((int)i);
    for (int round = 0; round < 5; ++round) {
        const auto closedIter = solveHandEye(in2, eyeInHand);
        const cv::Matx44d Xstart = closedIter.ok ? closedIter.T : X0;
        RefineReport rp = refineHandEye(in2, eyeInHand, Xstart, 0.0);
        const int m = (int)rp.rotDeg.size();
        double tr2 = threshRotDeg, tt2 = threshTransMm;
        if (tr2 <= 0 || tt2 <= 0) {
            std::vector<double> rotS = rp.rotDeg, trS = rp.transMm;
            std::sort(rotS.begin(), rotS.end());
            std::sort(trS.begin(), trS.end());
            if (tr2 <= 0) tr2 = std::max(0.05, rotS[m / 2] * 4);
            if (tt2 <= 0) tt2 = std::max(0.2, trS[m / 2] * 4);
        }
        std::vector<bool> drop(in2.gripper2base.size(), false);
        bool any = false;
        for (int i = 0; i < m; ++i) {
            if (rp.rotDeg[i] > tr2 || rp.transMm[i] > tt2) {
                drop[i] = true;
                drop[i + 1] = true;
                any = true;
            }
        }
        if (!any) break;
        HandEyeInput in3;
        std::vector<int> map3;
        for (size_t i = 0; i < in2.gripper2base.size(); ++i) {
            if (!drop[i]) {
                in3.gripper2base.push_back(in2.gripper2base[i]);
                in3.target2cam.push_back(in2.target2cam[i]);
                map3.push_back(map2orig[(int)i]);
            }
        }
        if (in3.gripper2base.size() < 3) break;
        in2 = in3;
        map2orig = map3;
    }
    // 记录被剔除的原始站位
    std::vector<bool> kept(in.gripper2base.size(), false);
    for (int v : map2orig) kept[v] = true;
    for (size_t i = 0; i < in.gripper2base.size(); ++i)
        if (kept[i]) out.keepIdx.push_back((int)i);
        else out.outlierIdx.push_back((int)i);
    // 第二轮: 干净子集闭式解重跑 + 平差(初值不受粗差污染)
    if (in2.gripper2base.size() >= 3) {
        const auto closed2 = solveHandEye(in2, eyeInHand);
        if (closed2.ok)
            out.final = refineHandEye(in2, eyeInHand, closed2.T, 0.0);
        else
            out.final = refineHandEye(in2, eyeInHand, rep.T, 0.0);
    } else
        out.final = rep; // 剔除后站位不足, 保留第一轮
    return out;
}

} // namespace hc
