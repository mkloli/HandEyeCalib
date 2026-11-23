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

// AX=XB 单对残差: 旋转(deg) + 平移(m)
void pairResidual(const Eigen::Matrix4d& A, const Eigen::Matrix4d& B, const Eigen::Matrix4d& X,
                  double& rd, double& tm)
{
    const Eigen::Matrix3d Ra = A.topLeftCorner<3,3>();
    const Eigen::Matrix3d Rb = B.topLeftCorner<3,3>();
    const Eigen::Matrix3d Rx = X.topLeftCorner<3,3>();
    const Eigen::Matrix3d E = Rb.transpose() * Rx.transpose() * Ra * Rx;   // Ra*Rx = Rx*Rb 时 E = I
    rd = std::acos(std::min(1.0, std::max(-1.0, (E.trace() - 1.0) / 2.0))) * 180.0 / M_PI;
    const Eigen::Vector3d dtr = (Ra - Eigen::Matrix3d::Identity()) * X.block<3,1>(0,3)
                              - Rx * B.block<3,1>(0,3) + A.block<3,1>(0,3);
    tm = dtr.norm();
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

// ---------- Park (旋转对数向量最小二乘) ----------
// αi,βi 为 A,B 的旋转对数向量 θ·n (Park-Martin 原式), M = Σ α β^T, Rx = U V^T 使 Rx β ≈ α (Ra Rx = Rx Rb)。
// 用 θ·n 而非单位轴: 小转角对的轴噪声大, 自然按转角降权; 转角 <0.5° 的对直接跳过(轴无定义)
Eigen::Matrix3d solveRotationPark(const std::vector<Eigen::Matrix4d>& A, const std::vector<Eigen::Matrix4d>& B)
{
    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
    const double kMinAng = 0.5 * M_PI / 180.0;
    for (size_t i = 0; i < A.size(); ++i) {
        Eigen::AngleAxisd a(A[i].topLeftCorner<3, 3>());
        Eigen::AngleAxisd b(B[i].topLeftCorner<3, 3>());
        if (a.angle() < kMinAng || b.angle() < kMinAng) continue;
        M += (a.angle() * a.axis()) * (b.angle() * b.axis()).transpose();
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
    // 非线性精化(GN): 只接受统一口径代价(旋转 deg^2 + 平移 mm^2) 下降的解。
    // 旧判据 ||AX-XB||_F^2 把无量纲旋转块和米制平移块混加, 平移(m)几乎不起作用
    {
        auto unifiedCost = [&](const Eigen::Matrix4d& X) {
            double s = 0, rd, tm;
            for (size_t i = 0; i < A.size(); ++i) {
                pairResidual(A[i], B[i], X, rd, tm);
                s += rd * rd + (tm * 1000.0) * (tm * 1000.0);
            }
            return s;
        };
        const double r0 = unifiedCost(xTsai);
        const Eigen::Matrix4d xH = solveHoraud(A, B, xTsai);
        const double r1 = unifiedCost(xH);
        if (r1 < r0 && !xH.hasNaN()) xHoraud = xH; // 只接受下降的解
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

    // AX-XB 残差 (统一口径: 旋转用 Log(Rb^T Rx^T Ra Rx), 旧实现 rotAngle(I + d) 中 I+d 不是旋转矩阵)
    double sr = 0, st = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        double rr, rt;
        pairResidual(A[i], B[i], Xsolved, rr, rt);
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

static OrderFlipResult fixOrderFlipsImpl(HandEyeInput& in, bool eyeInHand,
                                         const std::vector<cv::Matx44d>& cands, bool majorityInvert)
{
    OrderFlipResult res;
    const int N = (int)in.gripper2base.size();
    if (N < 3 || (int)in.target2cam.size() != N || cands.empty()) return res;
    std::vector<Eigen::Matrix4d> Ms(cands.size());
    for (size_t k = 0; k < cands.size(); ++k) Ms[k] = toEigen(cands[k]);
    std::vector<Eigen::Matrix4d> G(N), C(N), Cinit(N);
    for (int i = 0; i < N; ++i) {
        G[i] = toEigen(in.gripper2base[i]);
        if (!eyeInHand) G[i] = G[i].inverse().eval();
        C[i] = toEigen(in.target2cam[i]);
        Cinit[i] = C[i];
    }
    // 机器人侧相对转角(deg), 与点序无关
    std::vector<std::vector<double>> angA(N, std::vector<double>(N, 0));
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            angA[i][j] = angA[j][i] = rotAngleDeg((G[i].inverse() * G[j]).topLeftCorner<3, 3>());
    // 站 s 取 Cs 时与其它站的转角不一致度中位数
    auto stationCost = [&](int s, const Eigen::Matrix4d& Cs) {
        std::vector<double> d;
        d.reserve(N - 1);
        for (int j = 0; j < N; ++j) {
            if (j == s) continue;
            const double angB = rotAngleDeg((Cs * C[j].inverse()).topLeftCorner<3, 3>());
            d.push_back(std::abs(angA[s][j] - angB));
        }
        std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
        return d[d.size() / 2];
    };
    res.costBeforeDeg.resize(N);
    for (int s = 0; s < N; ++s) res.costBeforeDeg[s] = stationCost(s, C[s]);
    // 贪心多轮: 每轮改收益最大的一站(纠正一站后其它站的代价随之改善, 避免一次性误判)
    for (int round = 0; round <= N; ++round) {
        int bestS = -1, bestK = -1;
        double bestGain = 0;
        for (int s = 0; s < N; ++s) {
            const double c0 = stationCost(s, C[s]);
            for (int k = 0; k < (int)Ms.size(); ++k) {
                const double c1 = stationCost(s, Eigen::Matrix4d(C[s] * Ms[k]));
                // 显著更好才改: 改后代价 < 1/3 且绝对改善 > 2°
                if (c1 < c0 / 3.0 && c0 - c1 > 2.0 && c0 - c1 > bestGain) {
                    bestGain = c0 - c1; bestS = s; bestK = k;
                }
            }
        }
        if (bestS < 0) break;
        C[bestS] = (C[bestS] * Ms[bestK]).eval();
    }
    // 净变换 = Cinit^-1 * C(右乘累积): 用来报告每站实际施了哪个候选
    std::vector<int> net(N, -1);
    for (int i = 0; i < N; ++i) {
        const Eigen::Matrix4d acc = Cinit[i].inverse() * C[i];
        for (int k = 0; k < (int)Ms.size(); ++k)
            if ((acc - Ms[k]).norm() < 1e-6) { net[i] = k; break; }
    }
    if (majorityInvert) {
        const int nCh = (int)std::count_if(net.begin(), net.end(), [](int v) { return v >= 0; });
        // 过半站被改(单候选取反自身): 说明多数站原本是"另一种"点序, 整体取反保持多数站原样
        // 两种口径只差一次共同板内变换(= 板系定义不同), 对手眼等价
        if (2 * nCh > N)
            for (int i = 0; i < N; ++i) {
                C[i] = (C[i] * Ms[0]).eval();
                net[i] = (net[i] >= 0) ? -1 : 0;
            }
    }
    res.costAfterDeg.resize(N);
    res.appliedCand.assign(N, -1);
    for (int i = 0; i < N; ++i) {
        res.costAfterDeg[i] = stationCost(i, C[i]);
        if (net[i] < 0) continue;
        res.appliedCand[i] = net[i];
        res.flipped.push_back(i);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) in.target2cam[i](r, c) = C[i](r, c);
    }
    res.ok = true;
    return res;
}

OrderFlipResult fixBoardOrderFlips(HandEyeInput& in, bool eyeInHand, const cv::Matx44d& F)
{
    return fixOrderFlipsImpl(in, eyeInHand, std::vector<cv::Matx44d>{ F }, true);
}

OrderFlipResult fixBoardOrderFlips(HandEyeInput& in, bool eyeInHand,
                                   const std::vector<cv::Matx44d>& candidates)
{
    return fixOrderFlipsImpl(in, eyeInHand, candidates, false);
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
        // target2cam[i] 配 gripper2base[i+d], 只取两侧都在范围内的重叠段:
        // i ∈ [max(0,-d), min(N,N-d)). 旧实现用 clamp, d<0 时前 |d| 站全配 G[0], 制造 A=I 的假对,
        // 负方向错位永远测不出来。
        const int i0 = std::max(0, -d), i1 = std::min(N, N - d);
        if (i1 - i0 < 3) continue;
        HandEyeInput shifted;
        for (int i = i0; i < i1; ++i) {
            shifted.gripper2base.push_back(in.gripper2base[i + d]);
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
    // 注意: 签名未带 eyeInHand, 这里的判据只看机器人旋转轴的"方向分布", 对 A=G_i^-1 G_j 和
    // 眼在手外的 G_i G_j^-1 而言轴方向集合只差一个整体旋转(逆的轴取反), 分布/秩/角度覆盖不变, 故结论两种模式通用。
    ObservabilityResult obs;
    if (in.gripper2base.size() < 3) { obs.advice = "站位不足"; return obs; }
    // 与求解一致: 用全连接对; 跳过转角 <1° 的对(纯平移对的轴是任意值, 会伪造"轴分布良好")
    const int N = (int)in.gripper2base.size();
    const double kMinAng = 1.0 * M_PI / 180.0;
    std::vector<Eigen::Vector3d> axList;
    double maxRot = 0;
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            const Eigen::Matrix3d dR = toEigen(in.gripper2base[i].inv() * in.gripper2base[j]).topLeftCorner<3, 3>();
            const Eigen::AngleAxisd aa(dR);
            maxRot = std::max(maxRot, aa.angle() * 180 / M_PI);
            if (aa.angle() < kMinAng) continue;
            axList.push_back(aa.axis());
        }
    obs.rotCoverageDeg = maxRot;
    if (axList.size() < 2) {
        obs.advice = "有效旋转对不足(几乎全为纯平移), 旋转不可观; 若为 4 轴机构请改用单轴/锁定旋转模式";
        obs.singleAxis = axList.size() == 1;
        if (obs.singleAxis) obs.dominantAxis = axList[0];
        return obs;
    }
    // 轴方向散布矩阵 S = Σ n n^T (对 n/-n 符号无关, 比直接 SVD 轴矩阵稳)
    Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
    for (const auto& v : axList) S += v * v.transpose();
    S /= (double)axList.size();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(S);
    const Eigen::Vector3d ev = eig.eigenvalues(); // 升序, 和为 1
    obs.cond = ev[0] > 1e-12 ? std::sqrt(ev[2] / ev[0]) : 1e12;
    // 单轴判定: 次大特征值 <1% (所有旋转轴平行, 典型 SCARA/xyzrz)
    if (ev[1] < 0.01) {
        obs.singleAxis = true;
        obs.dominantAxis = eig.eigenvectors().col(2).normalized();
        if (obs.dominantAxis.z() < 0) obs.dominantAxis = -obs.dominantAxis;
        obs.advice = "检测到单轴旋转(所有旋转轴平行, 如 SCARA/xyzrz): 通用 AX=XB 不适用, 应使用单轴模式(沿轴平移需先验)";
        return obs;
    }
    if (maxRot < 10.0) {
        obs.advice = "旋转覆盖不足 10°, 建议站位间加大姿态变化";
    } else if (ev[0] < 0.01) {
        obs.advice = "旋转轴分布退化(某方向缺旋转), 对应手眼分量不可观, 建议多方向变换姿态";
    } else {
        obs.ok = true;
        obs.advice = "可观测性良好";
    }
    return obs;
}

namespace {

// SO(3) 对数映射：旋转矩阵 -> 旋转向量(rad)
Eigen::Vector3d so3Log(const Eigen::Matrix3d& R)
{
    const Eigen::AngleAxisd aa(R);
    return aa.axis() * aa.angle();
}

double rotAngleRad(const Eigen::Matrix3d& R)
{
    return std::acos(std::min(1.0, std::max(-1.0, (R.trace() - 1.0) / 2.0)));
}

// 一组旋转的均值（逐元素平均后投影回 SO(3)）
Eigen::Matrix3d averageRotation(const std::vector<Eigen::Matrix4d>& Ts)
{
    Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
    for (const auto& T : Ts) sum += T.topLeftCorner<3, 3>();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(sum, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1;
        R = U * svd.matrixV().transpose();
    }
    return R;
}

// R 绕 axis 的安装角（带符号，rad）：取一条垂直于 axis 的参考向量看它被转到哪
double twistAboutAxis(const Eigen::Matrix3d& R, const Eigen::Vector3d& axis)
{
    Eigen::Vector3d e = (std::abs(axis.x()) < 0.9) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d v = axis.cross(e).normalized();
    const Eigen::Vector3d rv = R * v;
    return std::atan2(v.cross(rv).dot(axis), v.dot(rv));
}

} // namespace

SingleAxisReport solveSingleAxis(const HandEyeInput& in, bool eyeInHand,
                                 const Eigen::Vector3d& axis, const Eigen::Vector3d& priorT,
                                 bool allPairs)
{
    SingleAxisReport rep;
    const int N = (int)in.gripper2base.size();
    if (N < 3 || (int)in.target2cam.size() != N) {
        rep.error = "站位不足(至少 3 组位姿对)";
        return rep;
    }
    Eigen::Vector3d a = axis;
    if (!(a.norm() > 1e-9)) {
        rep.error = "回转轴方向为零向量";
        return rep;
    }
    a.normalize();

    // 眼在手外: 机器人位姿取逆后与眼在手上同构
    std::vector<Eigen::Matrix4d> G(N), C(N);
    for (int i = 0; i < N; ++i) {
        G[i] = toEigen(in.gripper2base[i]);
        if (!eyeInHand) G[i] = G[i].inverse().eval();
        C[i] = toEigen(in.target2cam[i]);
    }

    struct SolveOut {
        bool ok = false;
        std::string error;
        Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
        int nTransPairs = 0;
    };

    // 站位子集 -> 解 X。留一法 (LOO) 复用同一流程，保证口径一致。
    auto solveFrom = [&](const std::vector<int>& idx) -> SolveOut {
        SolveOut out;
        const size_t n = idx.size();
        if (n < 3) {
            out.error = "站位不足(至少 3 站)";
            return out;
        }
        // AX=XB 的运动对: A_i = G_i^-1 G_j, B_i = C_i C_j^-1
        std::vector<std::pair<size_t, size_t>> pr;
        if (allPairs) {
            for (size_t i = 0; i < n; ++i)
                for (size_t j = i + 1; j < n; ++j) pr.emplace_back(i, j);
        } else {
            for (size_t i = 0; i + 1 < n; ++i) pr.emplace_back(i, i + 1);
        }

        // ① 纯平移对：R_A ≈ I 时 (R_A - I)t_X = R_X t_B - t_A 退化为 R_X t_B = t_A，
        //    平移向量对应即可解出完整安装旋转（这是单轴机构唯一可观测 R 的来源）。
        std::vector<Eigen::Vector3d> tB, tA;
        const double kTransAngleRad = 0.02 * M_PI / 180.0;
        const double kCamAngleRad = 1.0 * M_PI / 180.0;
        for (const auto& p : pr) {
            const Eigen::Matrix4d A = G[idx[p.first]].inverse() * G[idx[p.second]];
            const Eigen::Matrix4d B = C[idx[p.first]] * C[idx[p.second]].inverse();
            if (rotAngleRad(A.topLeftCorner<3, 3>()) > kTransAngleRad) continue;
            if (rotAngleRad(B.topLeftCorner<3, 3>()) > kCamAngleRad) continue;
            tB.push_back(B.block<3, 1>(0, 3));
            tA.push_back(A.block<3, 1>(0, 3));
        }
        out.nTransPairs = (int)tB.size();
        if (tB.size() < 2) {
            out.error = "纯平移站位不足(至少 2 对，建议 >=3 站同角度纯平移)；单轴标定的安装旋转只能由纯平移解出";
            return out;
        }
        // 共线检查：平移方向若近似一条线，旋转就成了二义解
        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        for (const auto& v : tB) cov += v * v.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
        const Eigen::Vector3d sv = eig.eigenvalues();   // 升序
        if (!(sv[1] > 1e-2 * std::max(sv[2], 1e-12))) {
            out.error = "纯平移向量近似共线，安装旋转不可观(请增加不同方向的平移站)";
            return out;
        }

        // Wahba/Kabsch: 求 R 使 R·t_B ≈ t_A
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        for (size_t k = 0; k < tB.size(); ++k) H += tB[k] * tA[k].transpose();
        Eigen::JacobiSVD<Eigen::Matrix3d> hsvd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d R0 = hsvd.matrixV() * hsvd.matrixU().transpose();
        if (R0.determinant() < 0) {
            Eigen::Matrix3d V = hsvd.matrixV();
            V.col(2) *= -1;
            R0 = V * hsvd.matrixU().transpose();
        }

        // ② 全站位精解，只 3 个参数：p[0] = 绕 a 的角(rad)，p[1..2] = 平移在垂直于 a 平面内的两个分量(m)。
        //    沿回转轴 a 的平移分量在纯单轴运动下严格不可观测(雅可比列恒为 0), 固定为先验 priorT·a,
        //    否则 LM 中该方向只受噪声驱动(漂移或 ldlt 出 NaN 提前退出), 且污染 LOO 不确定度。
        //    R(θ) = Rot(a,θ)·R0 正是「单轴旋转时 R 绕 a 不可观」的补正方向（Rot(a,θ)·R0 ≡ R0·Rot(R0⁻¹a,θ)）。
        const double wRot = 0.5;   // m/rad：把角度残差折算到与平移同量级，避免被平移压制
        const int rows = (int)(n - 1) * 6;
        Eigen::Vector3d u1 = a.cross((std::abs(a.x()) < 0.9) ? Eigen::Vector3d::UnitX()
                                                               : Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d u2 = a.cross(u1).normalized();
        const double tAxis = priorT.dot(a); // 不可观测分量: 取先验
        auto makeX = [&](const Eigen::Vector3d& p) {
            Eigen::Matrix4d X = Eigen::Matrix4d::Identity();
            X.topLeftCorner<3, 3>() = Eigen::AngleAxisd(p[0], a).toRotationMatrix() * R0;
            X.block<3, 1>(0, 3) = p[1] * u1 + p[2] * u2 + tAxis * a;
            return X;
        };
        auto residual = [&](const Eigen::Matrix4d& X, Eigen::VectorXd& r) {
            std::vector<Eigen::Matrix4d> Ts(n);
            for (size_t k = 0; k < n; ++k) Ts[k] = G[idx[k]] * X * C[idx[k]];
            const Eigen::Matrix4d inv0 = Ts[0].inverse();
            for (size_t k = 1; k < n; ++k) {
                const Eigen::Matrix4d D = inv0 * Ts[k];
                r.segment<3>((int)(k - 1) * 6) = so3Log(D.topLeftCorner<3, 3>()) * wRot;
                r.segment<3>((int)(k - 1) * 6 + 3) = D.block<3, 1>(0, 3);
            }
        };

        Eigen::Vector3d p(0.0, priorT.dot(u1), priorT.dot(u2));
        Eigen::VectorXd r(rows), r2(rows);
        residual(makeX(p), r);
        double cost = r.squaredNorm();
        Eigen::MatrixXd J(rows, 3);
        double lambda = 1e-3;
        for (int it = 0; it < 60; ++it) {
            const double epsA = 1e-7;
            const double epsT = 1e-7;
            for (int k = 0; k < 3; ++k) {
                Eigen::Vector3d pp = p;
                pp[k] += (k == 0) ? epsA : epsT;
                residual(makeX(pp), r2);
                J.col(k) = (r2 - r) / ((k == 0) ? epsA : epsT);
            }
            const Eigen::Matrix3d JtJ = J.transpose() * J;
            Eigen::Matrix3d A = JtJ;
            for (int k = 0; k < 3; ++k) A(k, k) += lambda * std::max(JtJ(k, k), 1e-12);
            const Eigen::Vector3d g = J.transpose() * r;
            const Eigen::Vector3d dp = A.ldlt().solve(-g);
            if (dp.hasNaN()) break;
            const Eigen::Vector3d pn = p + dp;
            residual(makeX(pn), r2);
            const double cost2 = r2.squaredNorm();
            if (cost2 < cost) {
                p = pn;
                r = r2;
                cost = cost2;
                lambda = std::max(lambda * 0.3, 1e-9);
                if (dp.norm() < 1e-12) break;
            } else {
                lambda = std::min(lambda * 10.0, 1e6);
                if (lambda >= 1e6) break;
            }
        }
        out.X = makeX(p);
        out.ok = true;
        return out;
    };

    std::vector<int> allIdx(N);
    for (int i = 0; i < N; ++i) allIdx[i] = i;
    const SolveOut full = solveFrom(allIdx);
    if (!full.ok) {
        rep.error = full.error;
        return rep;
    }

    rep.T = cv::Matx44d::eye();
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            rep.T(r, c) = full.X(r, c);
    rep.axisAngleDeg = twistAboutAxis(full.X.topLeftCorner<3, 3>(), a) * 180.0 / M_PI;
    rep.nStations = N;
    rep.nTranslationPairs = full.nTransPairs;

    // 回转轴一致性: 从旋转对估计法兰系下的实际回转轴, 与输入 axis 比对。
    // 用户给的 axis 偏了(如法兰 Z 与机构 J4 不平行、或眼在手外取逆后轴方向变了)会被 θ/倾角吸收, 不报错但结果有偏。
    {
        Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
        int nr = 0;
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) {
                const Eigen::AngleAxisd aa((G[i].inverse() * G[j]).topLeftCorner<3, 3>());
                if (aa.angle() < 2.0 * M_PI / 180.0) continue;
                S += aa.axis() * aa.axis().transpose();
                ++nr;
            }
        if (nr > 0) {
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(S);
            Eigen::Vector3d est = eig.eigenvectors().col(2).normalized();
            if (est.dot(a) < 0) est = -est;
            rep.estimatedAxis = est;
            rep.axisDevDeg = std::acos(std::min(1.0, std::abs(est.dot(a)))) * 180.0 / M_PI;
            if (rep.axisDevDeg > 0.5)
                rep.warning = "输入回转轴与数据估计轴偏差 " + std::to_string(rep.axisDevDeg).substr(0, 5) +
                              "°, 建议改用估计轴 estimatedAxis 重解";
        }
    }

    // 逐站误差：T_i = G_i·X·C_i（base<-board）应恒定，偏离均值的量就是每站误差(与原软件同口径)
    {
        std::vector<Eigen::Matrix4d> Ts(N);
        Eigen::Vector3d tmean = Eigen::Vector3d::Zero();
        for (int i = 0; i < N; ++i) {
            Ts[i] = G[i] * full.X * C[i];
            tmean += Ts[i].block<3, 1>(0, 3);
        }
        tmean /= (double)N;
        const Eigen::Matrix3d Rmean = averageRotation(Ts);
        double st = 0, sr = 0;
        rep.stationTransMm.reserve(N);
        rep.stationRotDeg.reserve(N);
        for (int i = 0; i < N; ++i) {
            const double dt = (Ts[i].block<3, 1>(0, 3) - tmean).norm() * 1000.0;
            const double dr = rotAngleRad(Rmean.transpose() * Ts[i].topLeftCorner<3, 3>()) * 180.0 / M_PI;
            rep.stationTransMm.push_back(dt);
            rep.stationRotDeg.push_back(dr);
            st += dt * dt;
            sr += dr * dr;
        }
        rep.rmsTransMm = std::sqrt(st / (double)N);
        rep.rmsRotDeg = std::sqrt(sr / (double)N);
    }

    // 留一法：去掉任一站重解，最大偏移即不确定度（站位本身有系统偏差时这里会明显变差）
    {
        double maxT = 0, maxR = 0;
        bool any = false;
        for (int drop = 0; drop < N; ++drop) {
            std::vector<int> idx;
            idx.reserve(N - 1);
            for (int i = 0; i < N; ++i)
                if (i != drop) idx.push_back(i);
            const SolveOut loo = solveFrom(idx);
            if (!loo.ok) continue;
            const Eigen::Matrix4d D = full.X.inverse() * loo.X;
            maxT = std::max(maxT, D.block<3, 1>(0, 3).norm() * 1000.0);
            maxR = std::max(maxR, rotAngleRad(D.topLeftCorner<3, 3>()) * 180.0 / M_PI);
            any = true;
        }
        if (any) {
            rep.looTransMm = maxT;
            rep.looRotDeg = maxR;
        }
    }

    rep.ok = true;
    return rep;
}


