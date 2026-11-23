// hccore 合成数据单测 (无第三方测试框架, 单文件)
// 已知真值 X -> 生成六轴 / SCARA 位姿 + 噪声 -> 校验 2026-11-23 修复项。
// 编译(VS x64 Native Tools 命令行, 路径按本机调整):
//   cl /EHsc /O2 /std:c++17 /utf-8 /I..\include /I%EIGEN% /I%OPENCV%\include hccore_tests.cpp ^
//      /link ..\x64\Release\hccore.lib %OPENCV%\x64\vc15\lib\opencv_world344.lib
// 运行: hccore_tests.exe (需 hccore.dll / opencv_world344.dll 在同目录或 PATH); 返回值 = 失败数
#define _USE_MATH_DEFINES
#include <hccore/HandEyeSolvers.h>
#include <hccore/BoardDetector.h>
#include <hccore/HandEyeRefiner.h>
#include <hccore/JointBA.h>
#include <hccore/IntrinsicsSolver.h>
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

// ---------------- 6. JointBA ----------------
// 用真值 X / W / K 生成像素观测 (C_i 为 cam->board 即 target2cam)
static void makeImages(const Scene& s, const cv::Mat& K, std::vector<std::vector<cv::Point2f>>& img,
                       std::vector<cv::Point3f>& obj, double pxNoise)
{
    obj.clear();
    for (int r = 0; r < 7; ++r)
        for (int c = 0; c < 9; ++c) obj.emplace_back((float)(c * 0.015), (float)(r * 0.015), 0.f);
    img.assign(s.C.size(), {});
    for (size_t i = 0; i < s.C.size(); ++i)
        for (const auto& p : obj) {
            const Eigen::Vector3d pc = s.C[i].topLeftCorner<3, 3>() * Eigen::Vector3d(p.x, p.y, p.z) + s.C[i].block<3, 1>(0, 3);
            img[i].emplace_back((float)(K.at<double>(0, 0) * pc.x() / pc.z() + K.at<double>(0, 2) + nrand(pxNoise)),
                                (float)(K.at<double>(1, 1) * pc.y() / pc.z() + K.at<double>(1, 2) + nrand(pxNoise)));
        }
}
static Intrinsics makeIntr()
{
    Intrinsics in;
    in.K = (cv::Mat_<double>(3, 3) << 2400, 0, 1224, 0, 2400, 1024, 0, 0, 1);
    in.dist = cv::Mat::zeros(5, 1, CV_64F);
    in.imageSize = cv::Size(2448, 2048);
    in.valid = true;
    return in;
}
static void testJointBA()
{
    std::printf("[6] JointBA (六轴 / SCARA 锁定 / k3 保留)\n");
    const Intrinsics intr = makeIntr();
    // 6a 六轴: 从扰动初值收敛回真值附近, 重投影下降
    {
        Scene s = sixAxisScene(12, 25, 0, 0);
        std::vector<std::vector<cv::Point2f>> img;
        std::vector<cv::Point3f> obj;
        makeImages(s, intr.K, img, obj, 0.1);
        std::vector<cv::Matx44d> g2b;
        for (auto& g : s.G) g2b.push_back(toCv(g));
        const Eigen::Matrix4d X0 = makeT(rotAA({ 0.003, -0.002, 0.004 }), { 0.001, -0.001, 0.0015 }) * s.X;
        JointBaOptions o;
        o.optimizeIntr = false;
        const auto ba = jointBundleAdjust(intr, toCv(X0), g2b, img, obj, true, o);
        CHECK(ba.ok, "JointBA 失败: %s", ba.error.c_str());
        if (ba.ok) {
            const double er = rotErrDeg(toEi(ba.handEye), s.X), et = transErrMm(toEi(ba.handEye), s.X);
            std::printf("    六轴: rms %.3f -> %.3f px, rot=%.4f deg trans=%.3f mm, 参数 %d, %.2f s\n",
                        ba.rmsBefore, ba.rmsAfter, er, et, ba.nParam, ba.timeMs / 1000);
            CHECK(er < 0.05 && et < 0.5, "六轴 BA 未收敛到真值 rot=%.4f trans=%.3f", er, et);
            CHECK(ba.rmsAfter < 0.2, "重投影 rms 过大 %.3f", ba.rmsAfter);
            CHECK(!ba.handEyeRotLocked && ba.nLockedTransDirs == 0, "六轴不应锁定");
        }
    }
    // 6b SCARA: 锁定沿 Z 平移, tz 必须严格保持初值
    {
        const Eigen::Vector3d Xt(0.045, -0.030, 0.120);
        Scene s = scaraScene(14, 4, 0, 0, Xt);
        std::vector<std::vector<cv::Point2f>> img;
        std::vector<cv::Point3f> obj;
        makeImages(s, intr.K, img, obj, 0.1);
        std::vector<cv::Matx44d> g2b;
        for (auto& g : s.G) g2b.push_back(toCv(g));
        Eigen::Matrix4d X0 = s.X;
        X0(0, 3) += 0.001; X0(1, 3) -= 0.001;   // xy 扰动 1mm, tz 用真值作"先验"
        JointBaOptions o;
        o.optimizeIntr = false;
        o.lockedTransDirs = { Eigen::Vector3d::UnitZ() };
        const auto ba = jointBundleAdjust(intr, toCv(X0), g2b, img, obj, true, o);
        CHECK(ba.ok, "SCARA BA 失败: %s", ba.error.c_str());
        if (ba.ok) {
            CHECK(std::abs(ba.handEye(2, 3) - X0(2, 3)) < 1e-12, "tz 未锁定: %.6f -> %.6f", X0(2, 3), ba.handEye(2, 3));
            CHECK(ba.nLockedTransDirs == 1, "锁定方向数 %d", ba.nLockedTransDirs);
            const double exy = std::hypot(ba.handEye(0, 3) - Xt.x(), ba.handEye(1, 3) - Xt.y()) * 1000;
            std::printf("    SCARA: xy误差 %.3f mm, 参数 %d, %.2f s\n", exy, ba.nParam, ba.timeMs / 1000);
            CHECK(exy < 0.5, "SCARA xy 未收敛 %.3f mm", exy);
        }
        // 锁定旋转: 旋转严格不变
        o.lockHandEyeRotation = true;
        const auto ba2 = jointBundleAdjust(intr, toCv(X0), g2b, img, obj, true, o);
        CHECK(ba2.ok && ba2.handEyeRotLocked && rotErrDeg(toEi(ba2.handEye), X0) < 1e-9, "旋转锁定失效");
    }
    // 6c k3 保留
    {
        Intrinsics in2 = intr;
        in2.dist.at<double>(4) = 0.0123;
        Scene s = sixAxisScene(6, 25, 0, 0);
        std::vector<std::vector<cv::Point2f>> img;
        std::vector<cv::Point3f> obj;
        makeImages(s, in2.K, img, obj, 0.0);
        std::vector<cv::Matx44d> g2b;
        for (auto& g : s.G) g2b.push_back(toCv(g));
        const auto ba = jointBundleAdjust(in2, toCv(s.X), g2b, img, obj, true, false, 0.0);
        CHECK(ba.ok && ba.dist.total() == 5 && std::abs(ba.dist.at<double>(4) - 0.0123) < 1e-12, "k3 未保留");
    }
}

// ---------------- 7. 圆点偏心校正 / PnP ----------------
// 观测 = 每个圆投影区域的真实面积质心 (密集采样 shoelace), 模拟 blob 检测
static cv::Point2f areaCentroid(const Eigen::Matrix4d& T, const cv::Mat& K, const cv::Point3f& c, double r)
{
    const int n = 4000;
    double A = 0, cx = 0, cy = 0;
    auto pj = [&](double a) {
        const Eigen::Vector3d pc = T.topLeftCorner<3, 3>() * Eigen::Vector3d(c.x + r * std::cos(a), c.y + r * std::sin(a), 0)
                                   + T.block<3, 1>(0, 3);
        return Eigen::Vector2d(K.at<double>(0, 0) * pc.x() / pc.z() + K.at<double>(0, 2),
                               K.at<double>(1, 1) * pc.y() / pc.z() + K.at<double>(1, 2));
    };
    for (int k = 0; k < n; ++k) {
        const Eigen::Vector2d p0 = pj(2 * M_PI * k / n), p1 = pj(2 * M_PI * (k + 1) / n);
        const double cr = p0.x() * p1.y() - p1.x() * p0.y();
        A += cr; cx += (p0.x() + p1.x()) * cr; cy += (p0.y() + p1.y()) * cr;
    }
    return { (float)(cx / (3 * A)), (float)(cy / (3 * A)) };
}
static void testCircleAndPnP()
{
    std::printf("[7] 圆点偏心校正 / PnP\n");
    const Intrinsics intr = makeIntr();
    std::vector<cv::Point3f> obj;
    for (int r = 0; r < 7; ++r)
        for (int c = 0; c < 7; ++c) obj.emplace_back((float)(c * 0.02), (float)(r * 0.02), 0.f);
    const double rad = 0.006; // 直径 12mm
    double worstNo = 0, worstFix = 0;
    for (double tiltDeg : { 20.0, 40.0, 55.0 }) {
        const Eigen::Matrix4d T = makeT(rotAA({ tiltDeg * M_PI / 180, 0.2, 0.1 }), { -0.06, -0.05, 0.40 });
        std::vector<cv::Point2f> obs;
        for (const auto& p : obj) obs.push_back(areaCentroid(T, intr.K, p, rad));
        cv::Matx44d T0, T1;
        std::vector<cv::Point2f> corr;
        CHECK(solveBoardPose(obs, obj, intr, T0), "PnP 失败");
        CHECK(correctCircleEccentricity(obs, obj, rad, intr, T1, corr), "偏心校正失败");
        const double e0 = transErrMm(toEi(T0), T), e1 = transErrMm(toEi(T1), T);
        worstNo = std::max(worstNo, e0);
        worstFix = std::max(worstFix, e1);
        std::printf("    倾斜 %.0f°: 未校正 %.4f mm, 校正后 %.4f mm\n", tiltDeg, e0, e1);
        CHECK(e1 < 0.02, "偏心校正后位姿误差仍大 %.4f mm (倾斜 %.0f°)", e1, tiltDeg);
    }
    CHECK(worstFix < worstNo * 0.2, "偏心校正收益不足: %.4f -> %.4f mm", worstNo, worstFix);

    // 内参标定(圆点): 用面积质心观测, 迭代校正后 fx 应接近真值
    {
        std::vector<std::vector<cv::Point2f>> ips;
        std::vector<std::vector<cv::Point3f>> ops;
        for (int v = 0; v < 12; ++v) {
            const Eigen::Matrix4d T = makeT(rotAA({ urand(-0.7, 0.7), urand(-0.7, 0.7), urand(-0.5, 0.5) }),
                                            { urand(-0.08, 0.02), urand(-0.08, 0.02), urand(0.33, 0.45) });
            std::vector<cv::Point2f> o;
            for (const auto& p : obj) o.push_back(areaCentroid(T, intr.K, p, rad));
            ips.push_back(o);
            ops.push_back(obj);
        }
        Intrinsics est;
        const auto per = calibrateIntrinsics(ips, ops, intr.imageSize, est, true, rad);
        CHECK(!per.empty() && est.valid, "圆点内参标定失败");
        if (est.valid) {
            const double dfx = std::abs(est.K.at<double>(0, 0) - 2400), dcx = std::abs(est.K.at<double>(0, 2) - 1224);
            std::printf("    圆点内参: fx 误差 %.3f px, cx 误差 %.3f px, k3=%.2e\n", dfx, dcx, est.dist.at<double>(4));
            CHECK(dfx < 1.0 && dcx < 1.0, "圆点内参偏差大 dfx=%.3f dcx=%.3f", dfx, dcx);
            CHECK(est.dist.at<double>(4) == 0.0, "默认应固定 k3");
        }
    }
    // 输入检查
    {
        cv::Matx44d T;
        std::vector<cv::Point2f> few(3);
        CHECK(!solveBoardPose(few, obj, intr, T), "点数不匹配应返回 false");
        CHECK(reprojectionError(few, obj, intr, cv::Matx44d::eye()) < 0, "点数不匹配应返回 -1");
    }
}

// ---------------- 8. 点序 180° 翻转 ----------------
static void testOrderFlip()
{
    std::printf("[8] 点序 180° 翻转自检\n");
    BoardParams bp;
    bp.type = BoardType::Chessboard;
    bp.cols = 8; bp.rows = 6; bp.spacing = 15.0; // 行列同偶: 存在二义性
    cv::Matx44d F;
    CHECK(boardFlipTransform(bp, 0.001, F), "棋盘格应有翻转变换");
    // F 的物理含义: 点 k 与点 N-1-k 互换
    {
        const auto obj = boardObjectPoints(bp, 0.001);
        const int n = (int)obj.size();
        double e = 0;
        for (int k = 0; k < n; ++k) {
            const cv::Point3f& p = obj[k];
            const cv::Point3f& q = obj[n - 1 - k];
            e = std::max(e, std::hypot(F(0, 0) * p.x + F(0, 3) - q.x, F(1, 1) * p.y + F(1, 3) - q.y));
        }
        CHECK(e < 1e-6, "F 不等于点序反转 (%.2e)", e);
    }
    BoardParams asym = bp;
    asym.type = BoardType::Circles; asym.asymmetric = true;
    CHECK(!boardFlipTransform(asym, 0.001, F), "交错圆点板不应有翻转变换");
    CHECK(boardFlipTransform(bp, 0.001, F), "");
    for (int nf : { 0, 1, 3 }) {
        Scene s = sixAxisScene(16, 30, 0.01, 0.05);
        HandEyeInput in = s.in();
        const std::vector<int> bad = { 2, 9, 13 };
        for (int k = 0; k < nf; ++k) in.target2cam[bad[k]] = in.target2cam[bad[k]] * F;
        const auto r = fixBoardOrderFlips(in, true, F);
        CHECK(r.ok && (int)r.flipped.size() == nf, "翻转 %d 站, 检出 %d 站", nf, (int)r.flipped.size());
        for (int k = 0; k < nf && k < (int)r.flipped.size(); ++k)
            CHECK(r.flipped[k] == bad[k], "检出站位错误 %d != %d", r.flipped[k], bad[k]);
        const auto rep = solveHandEye(in, true, true);
        CHECK(rep.ok && transErrMm(toEi(rep.T), s.X) < 1.0, "纠正后手眼仍偏 %.3f mm (nf=%d)",
              transErrMm(toEi(rep.T), s.X), nf);
    }
    // 过半翻转: 整体取反, 只报少数站
    {
        Scene s = sixAxisScene(10, 30, 0, 0);
        HandEyeInput in = s.in();
        for (int i = 0; i < 7; ++i) in.target2cam[i] = in.target2cam[i] * F;
        const auto r = fixBoardOrderFlips(in, true, F);
        CHECK(r.ok && r.flipped.size() == 3, "过半翻转应报 3 站, 实际 %d", (int)r.flipped.size());
    }
}

// ---------------- 9. 交错板行距比 ----------------
static void testRowRatio()
{
    std::printf("[9] 交错圆点板行距比\n");
    BoardParams bp;
    bp.type = BoardType::Circles; bp.asymmetric = true;
    bp.cols = 4; bp.rows = 11; bp.spacing = 20.0;
    CHECK(std::abs(bp.rowSpacingRatio - 0.5) < 1e-12, "默认行距比应为 0.5 (OpenCV 标准)");
    // 与 OpenCV 标准一致: ((2j + i%2)*s', i*s'), s' = spacing/2
    const auto obj = boardObjectPoints(bp, 0.001);
    CHECK(std::abs(obj[1].x - 0.020) < 1e-6 && std::abs(obj[4].x - 0.010) < 1e-6 && std::abs(obj[4].y - 0.010) < 1e-6,
          "交错板模型与 OpenCV 不一致");
    // 已知内参: 1.0 应被判错
    const Intrinsics intr = makeIntr();
    std::vector<std::vector<cv::Point2f>> ips;
    for (int v = 0; v < 8; ++v) {
        const Eigen::Matrix4d T = makeT(rotAA({ urand(-0.5, 0.5), urand(-0.5, 0.5), urand(-0.3, 0.3) }),
                                        { urand(-0.05, 0), urand(-0.08, 0), urand(0.35, 0.45) });
        std::vector<cv::Point2f> o;
        for (const auto& p : obj) {
            const Eigen::Vector3d pc = T.topLeftCorner<3, 3>() * Eigen::Vector3d(p.x, p.y, 0) + T.block<3, 1>(0, 3);
            o.emplace_back((float)(2400 * pc.x() / pc.z() + 1224 + nrand(0.1)), (float)(2400 * pc.y() / pc.z() + 1024 + nrand(0.1)));
        }
        ips.push_back(o);
    }
    BoardParams wrong = bp;
    wrong.rowSpacingRatio = 1.0;
    const auto rc = checkAsymmetricRowRatio(ips, wrong, intr, true, intr.imageSize);
    std::printf("    当前 1.0: rms %.2f px, 最优 %.2f: rms %.3f px\n", rc.currentRmsPx, rc.bestRatio, rc.bestRmsPx);
    CHECK(rc.ok && std::abs(rc.bestRatio - 0.5) < 1e-9 && rc.currentRmsPx > 10 * rc.bestRmsPx, "行距比自检未识别");
}

// ---------------- 10. 点序对称(方板 90°/270° / 镜像) ----------------
static void testOrderSymmetry()
{
    std::printf("[10] 点序对称候选(方板 90° / 镜像)\n");
    BoardParams bp;
    bp.type = BoardType::Chessboard;
    bp.cols = 7; bp.rows = 7; bp.spacing = 15.0; // 方板: 90° 也有二义性
    const double sc = 0.001;
    const auto syms = boardSymmetries(bp, sc);
    CHECK(syms.size() == 7, "方板应有 7 个非单位对称, 实际 %d", (int)syms.size());
    const auto obj = boardObjectPoints(bp, sc);
    const int n = (int)obj.size();
    int nRot = 0, nMir = 0;
    for (const auto& sy : syms) {
        const cv::Matx33d R(sy.T(0, 0), sy.T(0, 1), sy.T(0, 2),
                            sy.T(1, 0), sy.T(1, 1), sy.T(1, 2),
                            sy.T(2, 0), sy.T(2, 1), sy.T(2, 2));
        CHECK(std::abs(cv::determinant(R) - 1.0) < 1e-9, "%s 不是刚体变换 det=%.3f",
              sy.label.c_str(), cv::determinant(R));
        int mapped = 0;
        for (int k = 0; k < n; ++k) {
            const double qx = sy.T(0, 0) * obj[k].x + sy.T(0, 1) * obj[k].y + sy.T(0, 3);
            const double qy = sy.T(1, 0) * obj[k].x + sy.T(1, 1) * obj[k].y + sy.T(1, 3);
            for (int m = 0; m < n; ++m)
                if (std::hypot(qx - obj[m].x, qy - obj[m].y) < 1e-6) { ++mapped; break; }
        }
        CHECK(mapped == n, "%s 未把点集映射回自身 (%d/%d)", sy.label.c_str(), mapped, n);
        if (sy.mirrored) ++nMir;
        else if (std::abs(sy.rotDeg - 90.0) < 1e-9) ++nRot;
    }
    CHECK(nRot == 1 && nMir == 4, "方板对称数不对: 90°=%d, 镜像=%d", nRot, nMir);
    // 非方板: 只剩 180° + 上下/左右镜像
    BoardParams rect = bp; rect.cols = 9; rect.rows = 7;
    CHECK(boardSymmetries(rect, sc).size() == 3, "矩形板应有 3 个非单位对称, 实际 %d",
          (int)boardSymmetries(rect, sc).size());
    cv::Matx44d F180;
    CHECK(boardFlipTransform(rect, sc, F180), "boardFlipTransform 应仍返回 180° 元素");
    // 交错圆点板: 无对称
    BoardParams asym; asym.type = BoardType::Circles; asym.asymmetric = true; asym.cols = 4; asym.rows = 11;
    CHECK(boardSymmetries(asym, sc).empty(), "交错板不应有对称候选");

    // 每个候选当"错点序"注入, 多候选自检都应纠回来, 纠正后手眼回到真值
    std::vector<cv::Matx44d> cands;
    for (const auto& sy : syms) cands.push_back(sy.T);
    for (int ci = 0; ci < (int)cands.size(); ++ci) {
        Scene s = sixAxisScene(16, 30, 0.01, 0.05);
        HandEyeInput in = s.in();
        for (int k : { 2, 9, 13 }) in.target2cam[k] = in.target2cam[k] * cands[ci];
        const auto r = fixBoardOrderFlips(in, true, cands);
        CHECK(r.ok && (int)r.flipped.size() == 3, "[%s] 应纠正 3 站, 实际 %d 站",
              syms[ci].label.c_str(), (int)r.flipped.size());
        CHECK(r.appliedCand.size() == in.target2cam.size(), "appliedCand 未按站填写");
        const auto rep = solveHandEye(in, true, true);
        CHECK(rep.ok && transErrMm(toEi(rep.T), s.X) < 1.0, "[%s] 纠正后手眼仍偏 %.3f mm",
              syms[ci].label.c_str(), transErrMm(toEi(rep.T), s.X));
    }
    // 无错点序: 不许乱改
    {
        Scene s = sixAxisScene(12, 30, 0.0, 0.0);
        HandEyeInput in = s.in();
        const auto r = fixBoardOrderFlips(in, true, cands);
        CHECK(r.ok && r.flipped.empty(), "无错点序被误纠 %d 站", (int)r.flipped.size());
    }
}

int main()
{
    testEuler();
    testSixAxis();
    testOutliers();
    testAlignment();
    testScara();
    testJointBA();
    testCircleAndPnP();
    testOrderFlip();
    testRowRatio();
    testOrderSymmetry();
    std::printf("\n通过 %d, 失败 %d\n", g_pass, g_fail);
    return g_fail;
}
