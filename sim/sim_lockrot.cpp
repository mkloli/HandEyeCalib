// 锁定旋转只解平移的验证: 4 轴 SCARA 场景
#define _USE_MATH_DEFINES
#include "HandEyeSolvers.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <cmath>
#include <random>


static cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}
static Eigen::Matrix4d toE2(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}

int main()
{
    std::mt19937 rng(77);
    std::uniform_real_distribution<double> tr(-0.12, 0.12), u01(0, 1);
    std::normal_distribution<double> nPoseT(0, 0.0001);
    std::normal_distribution<double> nPoseR(0, 0.0003);
    std::normal_distribution<double> nCamT(0, 0.0002);
    std::normal_distribution<double> nCamR(0, 0.0002);

    // 相机安装: 光轴朝下(绕 X 转 180°), 即 X 的旋转部分
    // 法兰系 Z 向上, 相机光轴朝下 => R = Rx(180°)
    Eigen::Matrix3d Rmount = Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitX()).toRotationMatrix();
    Eigen::Matrix4d Xt = Eigen::Matrix4d::Identity();
    Xt.topLeftCorner<3, 3>() = Rmount;
    Xt.block<3, 1>(0, 3) = Eigen::Vector3d(0.03, -0.02, 0.09); // 相机相对法兰的平移(含高度)

    const int N = 15;
    double sumT = 0, sumR = 0;
    int nOk = 0;
    for (int trial = 0; trial < 40; ++trial) {
        HandEyeInput in;
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
            // SCARA: 只有 Rz + XYZ
            const double rz = (u01(rng) * 2 - 1) * 60 * M_PI / 180;
            G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(rz, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
            Eigen::Matrix4d C = (G * Xt).inverse();
            // 噪声
            Eigen::Vector3d w1(nPoseR(rng), nPoseR(rng), nPoseR(rng));
            if (w1.norm() > 1e-15)
                G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(w1.norm(), w1.normalized()).toRotationMatrix() * G.topLeftCorner<3, 3>();
            G.block<3, 1>(0, 3) += Eigen::Vector3d(nPoseT(rng), nPoseT(rng), nPoseT(rng));
            Eigen::Vector3d w2(nCamR(rng), nCamR(rng), nCamR(rng));
            if (w2.norm() > 1e-15)
                C.topLeftCorner<3, 3>() = Eigen::AngleAxisd(w2.norm(), w2.normalized()).toRotationMatrix() * C.topLeftCorner<3, 3>();
            C.block<3, 1>(0, 3) += Eigen::Vector3d(nCamT(rng), nCamT(rng), nCamT(rng));
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        // 用已知安装旋转(实际中由用户填写/机械设计给出)做锁定平移解
        cv::Matx33d Rf;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rf(r, c) = Rmount(r, c);
        Eigen::Vector3d priorT(0, 0, 0); // 先验: 高度未知时取 0
        const auto res = solveTranslationWithFixedRotation(in, true, Rf, true, priorT);
        const auto resPrior = solveTranslationWithFixedRotation(in, true, Rf, true, Eigen::Vector3d(0, 0, 0.09));
        if (!res.ok) continue;
        const Eigen::Matrix4d Xe = toE2(res.T);
        const double dt = (Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3)).norm() * 1000;
        // 只统计可观测子空间(与不可观方向正交)的误差
        Eigen::Vector3d dtv = Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3);
        for (const auto& u : res.unobservableDirs) dtv -= u.dot(dtv) * u;
        const double dtObs = dtv.norm() * 1000;
        double dr = std::acos(std::min(1.0, std::max(-1.0,
            ((Xe.topLeftCorner<3, 3>().transpose() * Rmount).trace() - 1) / 2))) * 180 / M_PI;
        sumT += dtObs;
        sumR += dr;
        ++nOk;
        if (trial < 3) {
            printf("  试 %d: 秩=%d 不可观方向数=%zu | 可观测子空间平移误差 %.4f mm (全 3D %.1f mm), rms %.4f\n",
                   trial, res.rank, res.unobservableDirs.size(), dtObs, dt, res.rmsTransMm);
            printf("        解 t = [%.4f %.4f %.4f] 真值 [%.4f %.4f %.4f]\n",
                   Xe(0,3), Xe(1,3), Xe(2,3), Xt(0,3), Xt(1,3), Xt(2,3));
        }
    }
    printf("\n4轴 SCARA 锁定旋转模式(高度先验=0): 可观测子空间平移误差 %.4f mm (40 次平均), 成功 %d/40\n",
           nOk ? sumT / nOk : -1, nOk);
    printf("说明: 沿旋转轴(Z)的平移分量不可观, 需按机械设计填写; 平面内(XY)精度即上值\n");
    // 对比: 不锁定时的手眼解(应完全不可用)
    {
        HandEyeInput in;
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix4d G = Eigen::Matrix4d::Identity();
            const double rz = (u01(rng) * 2 - 1) * 60 * M_PI / 180;
            G.topLeftCorner<3, 3>() = Eigen::AngleAxisd(rz, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            G.block<3, 1>(0, 3) = Eigen::Vector3d(tr(rng) + 0.4, tr(rng), tr(rng) + 0.5);
            Eigen::Matrix4d C = (G * Xt).inverse();
            in.gripper2base.push_back(toC(G));
            in.target2cam.push_back(toC(C));
        }
        const auto rep = solveHandEye(in, true, true);
        const Eigen::Matrix4d Xe = toE2(rep.T);
        printf("对照: 全6DOF手眼解(4轴数据) 平移误差 %.1f mm —— 证实不可用\n",
               (Xe.block<3, 1>(0, 3) - Xt.block<3, 1>(0, 3)).norm() * 1000);
    }
    return 0;
}
