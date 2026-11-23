#pragma once
// 全局标定配置与站位数据(工程数据模型)
#include <hccore/BoardDetector.h>
#include <hccore/IntrinsicsSolver.h>
#include <hccore/PoseConvert.h>
#include <Eigen/Dense>
#include <QString>
#include <vector>

enum class CalibMode { EyeInHand, EyeToHand };
enum class CameraType { Cam2D, Cam3D };

struct AppConfig {
    CalibMode mode = CalibMode::EyeInHand;
    CameraType camType = CameraType::Cam2D;
    hc::BoardParams board;
    hc::PoseFormat poseFmt;
    bool lengthUnitMm = true;   // 显示单位
    std::vector<bool> activeAxes = { true, true, true, true, true, true }; // 3-6轴有效轴
    // 少轴/平面标定(4轴 SCARA 等旋转轴单一的机械臂): 锁定相机安装旋转, 只解平移
    bool lockRotation = false;
    double mountRpyDeg[3] = { 0.0, 0.0, 0.0 };   // 相机安装旋转 RPY(deg, XYZ 静轴; 眼在手上= cam->末端法兰)
    double mountPriorTMm[3] = { 0.0, 0.0, 0.0 }; // 不可观平移分量先验(mm, 如安装高度)
    // 单轴标定(桁架/4 轴: 机构只有一个回转自由度): 只解「绕轴角 + 3 个平移」4 参数。
    // 安装旋转由纯平移站位的平移向量对应解出; 纯平移站不足 2 对时必须报错, 不能退化成装角手填。
    bool singleAxis = false;
    double axisDir[3] = { 0.0, 0.0, 1.0 };       // 机构回转轴方向(法兰/基座系, 单位无关)
    bool useAllPairs = true;   // 全连接增量对(精度更高)
    bool autoRefine = true;    // 求解后自动鲁棒平差(关掉则第4步给纯闭式解)
    // 手动内参(2D): 工业相机通常有 SDK 给的内参, 自标定会因视角单调给出假各向异性
    bool useManualIntr = false;
    // 估计 k3(广角/鱼眼前的大畸变镜头): 默认关 = 固定 k3=0, 普通工业镜头 + 少视角时 k3 易与 k1/k2 耦合过拟合
    bool estimateK3 = false;
    double k3 = 0.0;           // 手动内参的 k3 (仅 estimateK3 或已知 5 参数畸变时使用)
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    bool cloudUnitMm = true;   // 3D 点云单位(mm; 内部统一转米)
    double k1 = 0.0, k2 = 0.0, p1 = 0.0, p2 = 0.0;   // 畸变; 全 0 时若勾选手动内参则自动估
};

struct Station {
    QString imagePath;          // 2D: 图片; 3D: RGB 对齐图
    std::vector<QString> frames; // 同站位附加帧(可选, 同姿态多帧平均)
    QString cloudPath;          // 3D: organized 点云(PLY/PCD)
    Eigen::Matrix4d robotPose = Eigen::Matrix4d::Identity(); // base->flange (m)
    QString poseRaw;            // 原始位姿文本
    bool hasImage = false, hasPose = false, detectOk = false;
    bool excluded = false;      // 被平差判定粗差剔除(非破坏: 保留数据, 求解/平差自动跳过, 可恢复)
    std::vector<cv::Point2f> features;      // 检测特征(亚像素; 多帧时为平均值)
    cv::Matx44d T_cb;                      // cam->board
    double reprojErr = 0.0;                 // px 或 3D 残差 mm
    int framesUsed = 0;                     // 参与平均的帧数(0/1=单帧)
    double frameDevPx = 0.0;                // 多帧特征间最大偏差(px), 反映稳定性
};

struct CalibProject {
    AppConfig cfg;
    hc::Intrinsics intr;
    std::vector<Station> stations;
    Eigen::Matrix4d handEye = Eigen::Matrix4d::Identity();
    bool solved = false;
    bool refined = false;
};
