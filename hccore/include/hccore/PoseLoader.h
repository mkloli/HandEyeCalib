#pragma once
#include <hccore/Export.h>
// 位姿文件导入: 每行一个站位, 支持跳过注释/表头
#include <hccore/PoseConvert.h>
#include <Eigen/Dense>
#include <vector>
#include <string>

namespace hc {

struct PoseLoadResult {
    bool ok = false;
    std::string error;
    std::vector<Eigen::Matrix4d> poses; // 单位: m
    std::vector<std::string> rawLines;  // 原始行(核对用)
};

// unitScale: 0.001=文件用mm, 1.0=文件用m
HCCORE_API PoseLoadResult loadPoses(const std::string& filePath, const PoseFormat& fmt, double unitScale);
// 宽字符路径重载: Windows 中文路径安全(std::string 按 UTF-8 传入会因 ANSI 代码页乱码打不开)
HCCORE_API PoseLoadResult loadPoses(const std::wstring& filePath, const PoseFormat& fmt, double unitScale);

} // namespace hc
