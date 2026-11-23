// hccore 合成数据单测 (无第三方测试框架, 单文件)
// 已知真值 X -> 生成六轴 / SCARA 位姿 + 噪声 -> 校验 2026-11-23 修复项。
// 编译(VS x64 Native Tools 命令行, 路径按本机调整):
//   cl /EHsc /O2 /std:c++17 /utf-8 /I..\include /I%EIGEN% /I%OPENCV%\include hccore_tests.cpp ^
//      /link ..\x64\Release\hccore.lib %OPENCV%\x64\vc15\lib\opencv_world344.lib
// 运行: hccore_tests.exe (需 hccore.dll / opencv_world344.dll 在同目录或 PATH); 返回值 = 失败数
#define _USE_MATH_DEFINES
#include <hccore/HandEyeSolvers.h>
#include <hccore/HandEyeRefiner.h>
#include <hccore/PoseConvert.h>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

using namespace hc;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (cond) { ++g_pass; }                                                 \
        else { ++g_fail; std::printf("  [FAIL] %s:%d  ", __FILE__, __LINE__);   \
               std::printf(__VA_ARGS__); std::printf("\n"); }                   \
    } while (0)

// ---------------- 工具 ----------------
static std::mt19937 rng(20261123);
static double urand(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static double nrand(double s) { return s > 0 ? std::normal_distribution<double>(0, s)(rng) : 0.0; }

static Eigen::Matrix4d makeT(const Eigen::Matrix3d& R, const Eigen::Vector3d& t)
{
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.topLeftCorner<3, 3>() = R;
    T.block<3, 1>(0, 3) = t;
    return T;
}
static Eigen::Matrix3d rotAA(const Eigen::Vector3d& w)
{
    const double a = w.norm();
    return a < 1e-15 ? Eigen::Matrix3d::Identity() : Eigen::AngleAxisd(a, w / a).toRotationMatrix();
}
static Eigen::Matrix4d noiseT(double rotDeg, double transMm)
{
    const double k = rotDeg * M_PI / 180.0;
    return makeT(rotAA({ nrand(k), nrand(k), nrand(k) }),
                 { nrand(transMm * 1e-3), nrand(transMm * 1e-3), nrand(transMm * 1e-3) });
}
static cv::Matx44d toCv(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}
static Eigen::Matrix4d toEi(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}
static double rotErrDeg(const Eigen::Matrix4d& A, const Eigen::Matrix4d& B)
{
    const Eigen::Matrix3d D = A.topLeftCorner<3, 3>().transpose() * B.topLeftCorner<3, 3>();
    return std::acos(std::min(1.0, std::max(-1.0, (D.trace() - 1) / 2))) * 180.0 / M_PI;
}
static double transErrMm(const Eigen::Matrix4d& A, const Eigen::Matrix4d& B)
{
    return (A.block<3, 1>(0, 3) - B.block<3, 1>(0, 3)).norm() * 1000.0;
}

// 眼在手上: base<-board W 固定, G_i * X * C_i = W  =>  C_i = X^-1 G_i^-1 W
struct Scene {
    Eigen::Matrix4d X, W;
    std::vector<Eigen::Matrix4d> G, C;
    HandEyeInput in() const
    {
        HandEyeInput h;
        for (size_t i = 0; i < G.size(); ++i) {
            h.gripper2base.push_back(toCv(G[i]));
            h.target2cam.push_back(toCv(C[i]));
        }
        return h;
    }
};
static void synthCam(Scene& s, double camRotDeg, double camTransMm)
{
    s.C.clear();
    for (const auto& g : s.G)
        s.C.push_back(noiseT(camRotDeg, camTransMm) * s.X.inverse() * g.inverse() * s.W);
}

// 六轴: 姿态在 ±rotSpan 内任意方向变化
static Scene sixAxisScene(int N, double rotSpanDeg, double camRotDeg, double camTransMm)
{
    Scene s;
    s.X = makeT(rotAA({ 0.05, -0.08, 1.3 }), { 0.032, -0.051, 0.087 });
    s.W = makeT(rotAA({ M_PI, 0, 0 }), { 0.60, 0.05, 0.02 });
    const double k = rotSpanDeg * M_PI / 180.0;
    for (int i = 0; i < N; ++i) {
        // 相机大致朝下看板: 法兰位于板上方 ~0.4m
        const Eigen::Matrix3d R = rotAA({ M_PI, 0, 0 }) * rotAA({ urand(-k, k), urand(-k, k), urand(-k, k) });
        const Eigen::Vector3d t(0.60 + urand(-0.08, 0.08), 0.05 + urand(-0.08, 0.08), 0.42 + urand(-0.05, 0.05));
        s.G.push_back(makeT(R, t));
    }
    synthCam(s, camRotDeg, camTransMm);
    return s;
}

// SCARA: 法兰只有 xyz + 绕基座 Z 的 Rz; 前 nTrans 站同角度纯平移(单轴模式解安装旋转用)
static Scene scaraScene(int N, int nTrans, double camRotDeg, double camTransMm, const Eigen::Vector3d& X_t)
{
    Scene s;
    // 相机相对法兰带小倾角(2°/-1.5°), 绕 Z 安装角 35°
    s.X = makeT(rotAA({ 0, 0, 35 * M_PI / 180 }) * rotAA({ 2 * M_PI / 180, -1.5 * M_PI / 180, 0 }), X_t);
    s.W = makeT(rotAA({ M_PI, 0, 0.3 }), { 0.40, -0.10, 0.0 });
    const Eigen::Matrix3d down = rotAA({ M_PI, 0, 0 }); // 法兰 Z 朝下, 与基座 Z 平行(反向)
    for (int i = 0; i < N; ++i) {
        const double rz = (i < nTrans) ? 0.2 : urand(-1.2, 1.2);
        const Eigen::Vector3d t(0.40 + urand(-0.06, 0.06), -0.10 + urand(-0.06, 0.06),
                                0.30 + ((i < nTrans) ? urand(-0.03, 0.03) : 0.0));
        s.G.push_back(makeT(rotAA({ 0, 0, rz }) * down, t));
    }
    synthCam(s, camRotDeg, camTransMm);
    return s;
}

// ---------------- 1. 欧拉角 ----------------
static void testEuler()
{
    std::printf("[1] 欧拉角 Intrinsic/Extrinsic\n");
    auto Rx = [](double t) { return Eigen::AngleAxisd(t, Eigen::Vector3d::UnitX()).toRotationMatrix(); };
    auto Ry = [](double t) { return Eigen::AngleAxisd(t, Eigen::Vector3d::UnitY()).toRotationMatrix(); };
    auto Rz = [](double t) { return Eigen::AngleAxisd(t, Eigen::Vector3d::UnitZ()).toRotationMatrix(); };
    const double a = 0.3, b = -0.7, c = 1.1;
    // 定义: Intrinsic 按轴序右乘
    const Eigen::Matrix3d refXYZ = Rx(a) * Ry(b) * Rz(c);
    const Eigen::Matrix3d refZYX = Rz(a) * Ry(b) * Rx(c);
    const Eigen::Matrix3d refZXZ = Rz(a) * Rx(b) * Rz(c);
    CHECK((rpyToRotation(a, b, c, EulerOrder::XYZ, AxisFrame::Intrinsic) - refXYZ).norm() < 1e-12, "Intrinsic XYZ 定义不符");
    CHECK((rpyToRotation(a, b, c, EulerOrder::ZYX, AxisFrame::Intrinsic) - refZYX).norm() < 1e-12, "Intrinsic ZYX 定义不符");
    CHECK((rpyToRotation(a, b, c, EulerOrder::ZXZ, AxisFrame::Intrinsic) - refZXZ).norm() < 1e-12, "Intrinsic ZXZ 定义不符");
    // 静轴 XYZ = Rz Ry Rx
    CHECK((rpyToRotation(a, b, c, EulerOrder::XYZ, AxisFrame::Extrinsic) - Rz(c) * Ry(b) * Rx(a)).norm() < 1e-12,
          "Extrinsic XYZ 定义不符");
    // SCARA 关键: 纯 Rz 两种约定都必须给出 +Rz
    for (auto fr : { AxisFrame::Intrinsic, AxisFrame::Extrinsic })
        CHECK((rpyToRotation(0, 0, 0.8, EulerOrder::XYZ, fr) - Rz(0.8)).norm() < 1e-12, "纯 Rz 符号错误(frame=%d)", (int)fr);
    // 往返: 随机角 (避开万向锁)
    for (int k = 0; k < 200; ++k)
        for (auto ord : { EulerOrder::XYZ, EulerOrder::ZYX, EulerOrder::ZXZ })
            for (auto fr : { AxisFrame::Intrinsic, AxisFrame::Extrinsic }) {
                const double x = urand(-3, 3), y = (ord == EulerOrder::ZXZ) ? urand(0.1, 3.0) : urand(-1.4, 1.4), z = urand(-3, 3);
                const Eigen::Matrix3d R = rpyToRotation(x, y, z, ord, fr);
                const Eigen::Vector3d v = rotationToRpy(R, ord, fr);
                const Eigen::Matrix3d R2 = rpyToRotation(v[0], v[1], v[2], ord, fr);
                CHECK((R - R2).norm() < 1e-9, "往返失败 ord=%d fr=%d", (int)ord, (int)fr);
            }
}

// ---------------- 2. 六轴 AX=XB ----------------
static void testSixAxis()
{
    std::printf("[2] 六轴求解 + 平差 + 不确定度\n");
    // 无噪声: 必须精确
    {
        Scene s = sixAxisScene(15, 30, 0, 0);
        const auto rep = solveHandEye(s.in(), true, true);
        CHECK(rep.ok, "solveHandEye 失败: %s", rep.error.c_str());
        CHECK(rotErrDeg(toEi(rep.T), s.X) < 1e-6 && transErrMm(toEi(rep.T), s.X) < 1e-4,
              "无噪声误差过大 rot=%.2e deg trans=%.2e mm", rotErrDeg(toEi(rep.T), s.X), transErrMm(toEi(rep.T), s.X));
        const auto st = stationErrors(s.in(), true, rep.T);
        CHECK(st.ok && st.maxTransMm < 1e-3 && st.maxRotDeg < 1e-4, "无噪声逐站误差不为 0");
        const auto obs = checkObservability(s.in());
        CHECK(obs.ok && !obs.singleAxis, "六轴数据可观测性误判: %s", obs.advice.c_str());
    }
    // 有噪声: 误差有界 + 协方差 σ 与 LOO 同量级 (修复前差 2~3 个数量级)
    {
        Scene s = sixAxisScene(20, 30, 0.02, 0.1);
        const auto c0 = solveHandEye(s.in(), true, true);
        const auto rf = refineHandEye(s.in(), true, c0.T, 0.0, true);
        CHECK(rf.ok, "refine 失败");
        const double er = rotErrDeg(toEi(rf.T), s.X), et = transErrMm(toEi(rf.T), s.X);
        CHECK(er < 0.05 && et < 1.0, "噪声下误差过大 rot=%.4f deg trans=%.3f mm", er, et);
        double looT, looR;
        looEstimateSigma(s.in(), true, true, looT, looR);
        const double sigT = std::sqrt(rf.sigmaTransMm[0] * rf.sigmaTransMm[0] + rf.sigmaTransMm[1] * rf.sigmaTransMm[1] +
                                      rf.sigmaTransMm[2] * rf.sigmaTransMm[2]);
        std::printf("    rot=%.4f deg trans=%.3f mm | sigmaT=%.4f mm LOO_T=%.4f mm\n", er, et, sigT, looT);
        CHECK(sigT > 0 && looT > 0 && sigT / looT > 0.05 && sigT / looT < 20,
              "协方差 σ 与 LOO 不在同一量级: sigT=%.4g looT=%.4g", sigT, looT);
    }
    // 眼在手外: 对偶构造, X = cam->base
    {
        Scene s = sixAxisScene(15, 30, 0, 0);
        // 眼在手外: 板装在法兰上 flange<-board = F 固定, base<-cam = Xo:  G_i^-1 * Xo * C_i = F
        const Eigen::Matrix4d Xo = makeT(rotAA({ M_PI * 0.9, 0.1, 0.2 }), { 0.6, 0.0, 1.0 });
        const Eigen::Matrix4d F = makeT(rotAA({ 0, 0, 0.4 }), { 0.0, 0.02, 0.08 });
        HandEyeInput h;
        for (auto& g : s.G) {
            h.gripper2base.push_back(toCv(g));
            h.target2cam.push_back(toCv(Xo.inverse() * g * F));
        }
        const auto rep = solveHandEye(h, false, true);
        CHECK(rep.ok && rotErrDeg(toEi(rep.T), Xo) < 1e-6 && transErrMm(toEi(rep.T), Xo) < 1e-4,
              "眼在手外无噪声不精确 rot=%.2e trans=%.2e", rotErrDeg(toEi(rep.T), Xo), transErrMm(toEi(rep.T), Xo));
    }
}

// ---------------- 3. 粗差剔除 ----------------
static void testOutliers()
{
    std::printf("[3] 粗差剔除(每轮删 1 站, 不连锁误删)\n");
    Scene s = sixAxisScene(20, 30, 0.01, 0.05);
    const int bad = 7;
    s.C[bad] = noiseT(0, 0) * makeT(rotAA({ 0.03, 0, 0 }), { 0.004, 0, 0 }) * s.C[bad]; // 1.7° + 4mm 粗差
    for (bool allPairs : { true, false }) {
        const auto c0 = solveHandEye(s.in(), true, allPairs);
        const auto o = rejectOutliers(s.in(), true, c0.T, 0, 0, allPairs);
        const bool hit = o.outlierIdx.size() == 1 && o.outlierIdx[0] == bad;
        CHECK(hit, "allPairs=%d: 期望只剔除站 %d, 实际剔除 %d 站%s%d", (int)allPairs, bad, (int)o.outlierIdx.size(),
              o.outlierIdx.empty() ? "" : " 首个=", o.outlierIdx.empty() ? -1 : o.outlierIdx[0]);
        CHECK(o.final.ok && transErrMm(toEi(o.final.T), s.X) < 0.5, "剔除后结果仍偏 %.3f mm",
              transErrMm(toEi(o.final.T), s.X));
    }
}

// ---------------- 4. 位姿错位自检 ----------------
static void testAlignment()
{
    std::printf("[4] 位姿错位自检 (含 d<0)\n");
    {
        Scene s = sixAxisScene(16, 30, 0.01, 0.05);
        const auto a = checkPoseAlignment(s.in(), true, true);
        CHECK(a.ok && !a.suspicious(), "正确配对被误报 bestDelta=%d", a.bestDelta);
    }
    for (int shift : { +1, -1, +2, -2 }) {
        Scene s = sixAxisScene(16, 30, 0.01, 0.05);
        // 人为错位: target2cam[i] 实际对应 G[i - shift] ⇒ 正确修正量 delta = -shift
        HandEyeInput h;
        const int N = (int)s.G.size();
        for (int i = 0; i < N; ++i) {
            const int src = i - shift;
            if (src < 0 || src >= N) continue;
            h.gripper2base.push_back(toCv(s.G[i]));
            h.target2cam.push_back(toCv(s.C[src]));
        }
        // 上面 h 中: target(i) 来自站 src=i-shift, 要配 gripper(src) 即 gripper[idx - shift]
        const auto a = checkPoseAlignment(h, true, true);
        CHECK(a.ok && a.bestDelta == -shift && a.suspicious(),
              "错位 shift=%+d 未检出: bestDelta=%d base=%.3f best=%.3f", shift, a.bestDelta, a.baseRms, a.bestRms);
    }
}

// ---------------- 5. SCARA ----------------
static void testScara()
{
    std::printf("[5] SCARA / xyzrz 单轴\n");
    const Eigen::Vector3d Xt(0.045, -0.030, 0.120);
    // 5a 可观测性: 必须识别单轴 + 回转轴
    {
        Scene s = scaraScene(20, 4, 0, 0, Xt);
        const auto obs = checkObservability(s.in());
        CHECK(obs.singleAxis, "SCARA 未识别为单轴: %s", obs.advice.c_str());
        CHECK(std::abs(std::abs(obs.dominantAxis.z()) - 1.0) < 1e-6, "单轴方向估计错误 (%.4f,%.4f,%.4f)",
              obs.dominantAxis.x(), obs.dominantAxis.y(), obs.dominantAxis.z());
    }
    // 5b 无噪声 + 正确先验 => 精确
    {
        Scene s = scaraScene(20, 4, 0, 0, Xt);
        const Eigen::Vector3d prior(0, 0, Xt.z());
        const auto rep = solveSingleAxis(s.in(), true, Eigen::Vector3d::UnitZ(), prior, true);
        CHECK(rep.ok, "solveSingleAxis 失败: %s", rep.error.c_str());
        if (rep.ok) {
            CHECK(rotErrDeg(toEi(rep.T), s.X) < 1e-4 && transErrMm(toEi(rep.T), s.X) < 1e-3,
                  "无噪声不精确 rot=%.2e deg trans=%.2e mm", rotErrDeg(toEi(rep.T), s.X), transErrMm(toEi(rep.T), s.X));
            CHECK(rep.axisDevDeg >= 0 && rep.axisDevDeg < 0.01 && rep.warning.empty(), "正确轴被误报偏差 %.3f°", rep.axisDevDeg);
        }
    }
    // 5c tz 严格锁定为先验 (修复前 tz 随噪声漂移/NaN)
    {
        Scene s = scaraScene(20, 4, 0.02, 0.1, Xt);
        for (double tzPrior : { 0.0, 0.1, 0.2 }) {
            const auto rep = solveSingleAxis(s.in(), true, Eigen::Vector3d::UnitZ(), { 0, 0, tzPrior }, true);
            CHECK(rep.ok, "噪声下失败: %s", rep.error.c_str());
            if (!rep.ok) continue;
            CHECK(std::abs(rep.T(2, 3) - tzPrior) < 1e-12, "tz 未锁定: 先验 %.3f 得 %.6f", tzPrior, rep.T(2, 3));
            CHECK(!std::isnan(rep.T(0, 3)) && !std::isnan(rep.looTransMm), "出现 NaN");
            const double exy = std::hypot(rep.T(0, 3) - Xt.x(), rep.T(1, 3) - Xt.y()) * 1000;
            if (tzPrior == 0.1) // 先验 tz=0.1 时 xy 仍应准(xy 与 tz 解耦, 但相机倾角会耦合少量)
                std::printf("    tzPrior=%.2f  xy误差=%.3f mm  LOO=%.3f mm\n", tzPrior, exy, rep.looTransMm);
            if (tzPrior == Xt.z() || std::abs(tzPrior - 0.1) < 1e-9)
                CHECK(exy < 1.0, "xy 误差过大 %.3f mm (tzPrior=%.2f)", exy, tzPrior);
        }
    }
    // 5d 输入回转轴偏 2° 必须告警
    {
        Scene s = scaraScene(20, 4, 0, 0, Xt);
        const Eigen::Vector3d tilted = rotAA({ 2 * M_PI / 180, 0, 0 }) * Eigen::Vector3d::UnitZ();
        const auto rep = solveSingleAxis(s.in(), true, tilted, { 0, 0, Xt.z() }, true);
        CHECK(rep.ok && rep.axisDevDeg > 1.5 && rep.axisDevDeg < 2.5 && !rep.warning.empty(),
              "回转轴偏差未告警 dev=%.3f", rep.axisDevDeg);
    }
    // 5e 用 SCARA 数据跑通用 AX=XB: 至少平移沿轴方向不可观, 不应"看起来很好"
    {
        Scene s = scaraScene(20, 4, 0.02, 0.1, Xt);
        const auto obs = checkObservability(s.in());
        CHECK(!obs.ok, "SCARA 数据被判为可观测性良好");
    }
}

int main()
{
    testEuler();
    testSixAxis();
    testOutliers();
    testAlignment();
    testScara();
    std::printf("\n通过 %d, 失败 %d\n", g_pass, g_fail);
    return g_fail;
}
