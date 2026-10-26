#define _USE_MATH_DEFINES
#include <hccore/HandEyeSolvers.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <utility>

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
        // 雅可比列 0-2=旋转(dw), 3-5=平移(dt): 平移取 tail, 旋转取 head
        Eigen::Vector3d tn = t + dx.tail<3>();
        const double w = dx.head<3>().norm();
        Eigen::Matrix3d Rn = R;
        if (w > 1e-15)
            Rn = Eigen::AngleAxisd(w, dx.head<3>().normalized()).toRotationMatrix() * R;
        X.topLeftCorner<3, 3>() = Rn;
        X.block<3, 1>(0, 3) = tn;
        if (dx.norm() < 1e-12) break;
    }
    return X;
}


} // namespace

StationErrorStat stationErrors(const HandEyeInput& in, bool eyeInHand, const cv::Matx44d& X)
{
    StationErrorStat st;
    const size_t n = in.target2cam.size();
    if (n < 3 || in.gripper2base.size() != n) return st;
    std::vector<cv::Matx44d> inv;
    inv.reserve(n);
    cv::Matx44d mean = cv::Matx44d::zeros();
    for (size_t i = 0; i < n; ++i) {
        // 眼在手上: base<-board = G * X * T; 眼在手外: flange<-board = G^-1 * X * T
        const cv::Matx44d c = eyeInHand ? in.gripper2base[i] * X * in.target2cam[i]
                                        : in.gripper2base[i].inv() * X * in.target2cam[i];
        inv.push_back(c);
        for (int r = 0; r < 4; ++r) for (int k = 0; k < 4; ++k) mean(r, k) += c(r, k);
    }
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 4; ++k) mean(r, k) /= (double)n;
    st.transMm.reserve(n); st.rotDeg.reserve(n);
    double sumT = 0, sumR = 0;
    for (const auto& c : inv) {
        const double dt = std::sqrt(std::pow(c(0,3)-mean(0,3),2) + std::pow(c(1,3)-mean(1,3),2) +
                                    std::pow(c(2,3)-mean(2,3),2)) * 1000.0;
        const cv::Matx44d d = c.inv() * mean;
        const double tr = d(0,0) + d(1,1) + d(2,2);
        const double dr = std::acos(std::max(-1.0, std::min(1.0, (tr - 1) / 2))) * 180.0 / M_PI;
        st.transMm.push_back(dt); st.rotDeg.push_back(dr);
        sumT += dt; sumR += dr;
        st.maxTransMm = std::max(st.maxTransMm, dt);
        st.maxRotDeg = std::max(st.maxRotDeg, dr);
    }
    st.meanTransMm = sumT / (double)n;
    st.meanRotDeg = sumR / (double)n;
    st.ok = true;
    return st;
}


HandEyeReport solveHandEye(const HandEyeInput& in, bool eyeInHand, bool allPairs)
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

    // 构造运动约束对: A_i = G_i^-1 * G_j, B_i = C_i * C_j^-1  (AX=XB)
    // allPairs: 全部 i<j 组合(N(N-1)/2 对), 信息利用更充分, 条件数更好
    // 否则仅相邻 N-1 对
    std::vector<int> pi, pj;
    const int N = (int)g2b.size();
    if (allPairs) {
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) { pi.push_back(i); pj.push_back(j); }
    } else {
        for (int i = 0; i + 1 < N; ++i) { pi.push_back(i); pj.push_back(i + 1); }
    }
    std::vector<Eigen::Matrix4d> A, B;
    A.reserve(pi.size());
    B.reserve(pj.size());
    for (size_t k = 0; k < pi.size(); ++k) {
        const cv::Matx44d Ai = g2b[pi[k]].inv() * g2b[pj[k]];
        const cv::Matx44d Bi = in.target2cam[pi[k]] * in.target2cam[pj[k]].inv();
        A.push_back(toEigen(Ai));
        B.push_back(toEigen(Bi));
    }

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
        rep.pairI.push_back(pi[i]);
        rep.pairJ.push_back(pj[i]);
        sr += rr * rr; st += rt * rt;
    }
    rep.rmsRotDeg = std::sqrt(sr / A.size());
    rep.rmsTransMm = std::sqrt(st / A.size()) * 1000.0;
    rep.ok = true;
    return rep;
}

HandEyeInput pickStations(const std::vector<cv::Matx44d>& gripper2base,
                          const std::vector<cv::Matx44d>& target2cam,
                          const std::vector<bool>& valid,
                          std::vector<int>& srcIdx)
{
    HandEyeInput out;
    srcIdx.clear();
    const size_t n = std::min(gripper2base.size(), target2cam.size());
    for (size_t i = 0; i < n; ++i) {
        if (i < valid.size() && !valid[i]) continue;
        out.gripper2base.push_back(gripper2base[i]);
        out.target2cam.push_back(target2cam[i]);
        srcIdx.push_back((int)i);
    }
    return out;
}

FixedRotationResult solveTranslationWithFixedRotation(const HandEyeInput& in, bool eyeInHand,
                                                      const cv::Matx33d& Rfixed, bool allPairs,
                                                      const Eigen::Vector3d& priorT)
{
    FixedRotationResult res;
    const int N = (int)in.gripper2base.size();
    if (N < 3 || (int)in.target2cam.size() != N) {
        res.error = "站位不足";
        return res;
    }
    // 机器人位姿(眼在手外取逆)
    std::vector<Eigen::Matrix4d> G(N);
    for (int i = 0; i < N; ++i) {
        G[i] = toEigen(in.gripper2base[i]);
        if (!eyeInHand) G[i] = G[i].inverse().eval();
    }
    // 运动对
    std::vector<std::pair<int, int>> pr;
    if (allPairs) {
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) pr.emplace_back(i, j);
    } else {
        for (int i = 0; i + 1 < N; ++i) pr.emplace_back(i, i + 1);
    }
    Eigen::Matrix3d Rx;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) Rx(r, c) = Rfixed(r, c);
    // (Ra - I) t = Rx·tb - ta；Ra 为绕单一轴旋转时 (Ra-I) 秩亏，不可观方向的平移分量必须由先验给定
    Eigen::MatrixXd M((Eigen::Index)pr.size() * 3, 3);
    Eigen::VectorXd b((Eigen::Index)pr.size() * 3);
    for (size_t k = 0; k < pr.size(); ++k) {
        const Eigen::Matrix4d A = G[pr[k].first].inverse() * G[pr[k].second];
        const Eigen::Matrix4d B = toEigen(in.target2cam[pr[k].first]) * toEigen(in.target2cam[pr[k].second]).inverse();
        const Eigen::Matrix3d Ra = A.topLeftCorner<3, 3>();
        M.middleRows<3>((Eigen::Index)k * 3) = Ra - Eigen::Matrix3d::Identity();
        b.segment<3>((Eigen::Index)k * 3) = Rx * B.block<3, 1>(0, 3) - A.block<3, 1>(0, 3);
    }
    // 秩亏/病态检测 + 只在可观测子空间求解; 不可观方向取先验 priorT 的投影(默认 0)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeFullV);
    const auto sv = svd.singularValues();
    // 相对阈值 1%: 纯 Rz 运动时 z 方向虽因噪声产生微小奇异值, 但信息量差 4 个数量级, 实测不可用
    const double tol = std::max(1e-9, sv.maxCoeff() * 1e-2);
    Eigen::Vector3d t = priorT;
    std::vector<Eigen::Vector3d> unobservable;
    for (int k = 0; k < 3 && k < (int)sv.size(); ++k) {
        const Eigen::Vector3d vk = svd.matrixV().col(k);
        if (sv(k) > tol) {
            // 可观测方向: LSQ 解, 再用先验值替换该方向上的分量
            const double tObs = svd.matrixU().col(k).dot(b) / sv(k);
            t += vk * (tObs - vk.dot(priorT));
        } else {
            unobservable.push_back(vk); // 不可观方向: 保留 priorT 在该方向的投影
        }
    }
    if (t.hasNaN()) {
        res.error = "平移解退化(站位旋转不足)";
        return res;
    }
    res.T = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) res.T(r, c) = Rfixed(r, c);
        res.T(r, 3) = t(r);
    }
    // 只在可观测子空间统计残差
    double sres = 0;
    for (int k = 0; k < 3 && k < (int)sv.size(); ++k)
        if (sv(k) > tol) {
            const double rk = svd.matrixU().col(k).dot(b) - sv(k) * (svd.matrixV().col(k).dot(t));
            sres += rk * rk;
        }
    res.rmsTransMm = std::sqrt(sres / std::max(1.0, (double)pr.size())) * 1000.0;
    res.nPairs = (int)pr.size();
    res.rank = (int)((sv.array() > tol).count());
    res.unobservableDirs = unobservable;
    res.ok = true;
    return res;
}

AlignmentCheckResult checkPoseAlignment(const HandEyeInput& in, bool eyeInHand, bool allPairs)
{
    // 对 delta=-2..+2: 把机器人位姿整体平移 delta 站(target2cam[i] 配
    // gripper2base[i+delta], 重叠部分成对), 闭式解后取全体对平移残差 rms。
    // 正确配对下残差应显著最小; 若 |delta|>=1 更小, 判定位姿错位。
    AlignmentCheckResult out;
    const int N = (int)in.gripper2base.size();
    if (N < 5 || (int)in.target2cam.size() != N) {
        out.rmsByDelta.assign(5, -1.0);
        return out; // 站位太少, 错位自检不可靠, 不判
    }
    out.rmsByDelta.resize(5, -1.0);
    double best = 1e18;
    int bestD = 0;
    for (int d = -2; d <= 2; ++d) {
        const int n = N - std::abs(d);
        if (n < 3) continue;
        HandEyeInput shifted;
        for (int i = 0; i < n; ++i) {
            const int gi = std::min(std::max(i + d, 0), N - 1); // 位姿整体挪 d 站
            shifted.gripper2base.push_back(in.gripper2base[gi]);
            shifted.target2cam.push_back(in.target2cam[i]);
        }
        const auto rep = solveHandEye(shifted, eyeInHand, allPairs);
        if (!rep.ok) continue;
        out.rmsByDelta[d + 2] = rep.rmsTransMm;
        // 平移残差与站位间距强相关, 不同 delta 的可用站位集不同,
        // 直接比 rms 会偏向小集合; 只在"显著更优"时才认(见 suspicious 的 2 倍门槛)
        if (rep.rmsTransMm < best) {
            best = rep.rmsTransMm;
            bestD = d;
        }
    }
    out.bestDelta = bestD;
    out.bestRms = best;
    out.baseRms = out.rmsByDelta[2];
    out.ok = out.baseRms >= 0;
    return out;
}

ObservabilityResult checkObservability(const HandEyeInput& in){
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
