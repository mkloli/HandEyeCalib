#pragma once
#include <hccore/Export.h>
// 3D 结构光路径: organized 点云按像素索引 + 亚像素采样(双线性+局部平面) + Umeyama 求板位姿
#include <opencv2/core.hpp>
#include <Eigen/Dense>
#include <vector>
#include <string>

namespace hc {

class HCCORE_API CloudSampler
{
public:
    // 加载 organized 点云 (rows x cols, CV_32FC3, 无效点=NaN), 支持 PLY/PCD
    bool load(const std::string& path, int expectRows, int expectCols);
    // 宽字符路径重载: Windows 中文路径安全
    bool load(const std::wstring& path, int expectRows, int expectCols);

    // 亚像素 3D 采样: 5x5 窗口局部平面拟合, 双线性初值投影到平面; 失败(NaN过多/拟合差)返回 false
    bool sample(double u, double v, cv::Point3f& out) const;
    bool sample(double u, double v, Eigen::Vector3d& out) const;

    bool valid() const { return !m_cloud.empty(); }
    int rows() const { return m_cloud.rows; }
    int cols() const { return m_cloud.cols; }
    // 最近一次 load 的失败原因(人可读, 含实际点数与期望宽高)
    const std::string& lastError() const { return m_error; }

private:
    cv::Mat m_cloud; // CV_32FC3
    std::string m_error;
};

// Umeyama 刚体配准: src->dst 最小二乘 4x4; withScale=false
HCCORE_API cv::Matx44d umeyama(const std::vector<cv::Point3f>& src, const std::vector<cv::Point3f>& dst);

// LM 精化板位姿: 最小化 sum |T*p_obs - p_model|^2
HCCORE_API cv::Matx44d refineRigid(const std::vector<cv::Point3f>& obs, const std::vector<cv::Point3f>& model,
                        const cv::Matx44d& T_init);

} // namespace hc
