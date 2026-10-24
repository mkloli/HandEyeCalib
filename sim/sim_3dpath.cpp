// 3D 结构光路径回归
// 1) 刚体配准方向: refineRigid 求 obs->model(cam->board), 初值必须是 umeyama(obs, model)
//    旧写法 umeyama(model, obs) 是反方向, 会收敛到错解
// 2) 每站必须用自己的点云: 两个不同深度的 organized PLY, 各自采样应得到各自深度
//    (旧写法复用一个采样器 → 后面所有站位都采第一站的点云)
#define _USE_MATH_DEFINES
#include "CloudSampler.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <random>

using namespace hc;

// 写一个 organized ascii PLY: 深度为 depth 的平面
static bool writePlanePly(const std::string& path, int rows, int cols, float step, float depth)
{
    std::ofstream o(path);
    if (!o) return false;
    o << "ply\nformat ascii 1.0\n";
    o << "obj_info num_rows " << rows << "\n";
    o << "obj_info num_cols " << cols << "\n";
    o << "element vertex " << (rows * cols) << "\n";
    o << "property float x\nproperty float y\nproperty float z\nend_header\n";
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const float x = (c - cols / 2) * step;
            const float y = (r - rows / 2) * step;
            o << x << " " << y << " " << depth << "\n";
        }
    return true;
}

int main()
{
    bool pass = true;

    // ---------- 1) 刚体精化: 从带扰动的初值必须收敛回真值 ----------
    // (关键: 雅可比是体坐标增量 -R[p]x, 旋转更新必须右乘 R*exp([w]x);
    //  更新与雅可比不同框时 GN 发散, 这里用"扰动初值收敛"钉住)
    {
        std::mt19937 rng(9);
        std::normal_distribution<double> nz(0, 0.00005); // 0.05mm 噪声
        Eigen::Matrix4d Tt = Eigen::Matrix4d::Identity();
        Tt.topLeftCorner<3, 3>() =
            (Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(-0.15, Eigen::Vector3d::UnitY())).toRotationMatrix();
        Tt.block<3, 1>(0, 3) = Eigen::Vector3d(0.03, -0.02, 0.65);
        // 非平面 3D 点集(条件数好, 便于看收敛)
        std::vector<cv::Point3f> model, obs;
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b)
                for (int c = 0; c < 4; ++c) {
                    const cv::Point3f p((float)((a - 2) * 0.015), (float)((b - 2) * 0.015), (float)((c - 1.5) * 0.012));
                    model.push_back(p);
                    const Eigen::Vector3d q = Tt.block<3, 3>(0, 0) * Eigen::Vector3d(p.x, p.y, p.z) + Tt.block<3, 1>(0, 3);
                    obs.push_back(cv::Point3f((float)(q[0] + nz(rng)), (float)(q[1] + nz(rng)), (float)(q[2] + nz(rng))));
                }
        // refineRigid 求的是 obs->model, 真值应是 Tt 的逆
        Eigen::Matrix4d TtInv = Tt.inverse();
        auto errT = [&](const cv::Matx44d& T) {
            Eigen::Matrix3d R;
            Eigen::Vector3d t;
            for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) R(i, j) = T(i, j); t(i) = T(i, 3); }
            const double tr = (R.transpose() * TtInv.block<3, 3>(0, 0)).trace();
            const double dR = std::acos(std::min(1.0, std::max(-1.0, (tr - 1.0) / 2.0))) * 180 / M_PI;
            const double dT = (t - TtInv.block<3, 1>(0, 3)).norm() * 1000;
            return std::make_pair(dR, dT);
        };
        auto toC = [](const Eigen::Matrix4d& e) {
            cv::Matx44d m;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
            return m;
        };
        // 体坐标扰动初值: 20deg + 50mm (大扰动: 更新与雅可比不同框时 GN 会走偏/发散)
        Eigen::Matrix4d dP = Eigen::Matrix4d::Identity();
        dP.topLeftCorner<3, 3>() = Eigen::AngleAxisd(20.0 * M_PI / 180, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        dP.block<3, 1>(0, 3) = Eigen::Vector3d(0.050, -0.040, 0.030);
        const Eigen::Matrix4d Tinit = TtInv * dP;

        const auto eStart = errT(toC(Tinit));
        const cv::Matx44d Tconv = refineRigid(obs, model, toC(Tinit));
        const auto eConv = errT(Tconv);
        printf("精化: 扰动初值 %.4fdeg/%.3fmm -> 收敛后 %.5fdeg/%.5fmm\n",
               eStart.first, eStart.second, eConv.first, eConv.second);
        // 注意: 目标 z 向只有 36mm 跨度, 0.05mm 噪声 -> 旋转误差 ~0.024deg,
        // 经 0.65m 力臂放大成 ~0.27mm 平移差, 判据按此量级给
        if (!(eConv.first < 0.05 && eConv.second < 0.5)) {
            printf("[FAIL] 从扰动初值没有收敛回真值(旋转更新与雅可比可能不同框)\n");
            pass = false;
        }
        if (!(eConv.second < eStart.second * 0.2)) {
            printf("[FAIL] 精化没有显著改善初值\n"); pass = false;
        }
        // umeyama 初值方向必须与目标一致(obs->model)
        const auto eU = errT(umeyama(obs, model));
        printf("umeyama 初值: %.5fdeg/%.5fmm (应为 obs->model)\n", eU.first, eU.second);
        if (!(eU.second < 0.5)) { printf("[FAIL] umeyama(obs,model) 方向错误\n"); pass = false; }
    }

    // ---------- 2) 每站自己的点云 ----------
    {
        const int rows = 60, cols = 80;
        const float step = 0.005f;
        const std::string p1 = "sim_tmp_cloud1.ply", p2 = "sim_tmp_cloud2.ply";
        if (!writePlanePly(p1, rows, cols, step, 0.5f) || !writePlanePly(p2, rows, cols, step, 0.9f)) {
            printf("[FAIL] 临时 PLY 写入失败\n"); pass = false;
        } else {
            CloudSampler s1, s2;
            if (!s1.load(p1, 0, 0) || !s2.load(p2, 0, 0)) {
                printf("[FAIL] PLY 加载失败\n"); pass = false;
            } else {
                cv::Point3f o1, o2;
                const bool k1 = s1.sample(40.5, 30.5, o1);
                const bool k2 = s2.sample(40.5, 30.5, o2);
                printf("点云采样: 站1 z=%.4f (期望 0.5) | 站2 z=%.4f (期望 0.9)\n", o1.z, o2.z);
                if (!k1 || !k2) { printf("[FAIL] 采样失败\n"); pass = false; }
                if (std::fabs(o1.z - 0.5f) > 0.002f || std::fabs(o2.z - 0.9f) > 0.002f) {
                    printf("[FAIL] 采样深度不对\n"); pass = false;
                }
                if (std::fabs(o1.z - o2.z) < 1e-4f) {
                    printf("[FAIL] 两个采样器返回同一个深度(说明点云没真正按站切换)\n"); pass = false;
                }
            }
            std::remove(p1.c_str());
            std::remove(p2.c_str());
        }
    }

    printf(pass ? "PASS sim_3dpath\n" : "FAIL sim_3dpath\n");
    return pass ? 0 : 1;
}
