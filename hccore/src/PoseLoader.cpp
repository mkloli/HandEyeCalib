#include <hccore/PoseLoader.h>
#include <fstream>
#include <sstream>
#include <cctype>
#include <codecvt>

namespace hc {

namespace {
// 归一化: 逗号/分号/制表符/引号统一成空格, 去 BOM, 便于兼容 CSV 与空白分隔
std::string normalizeLine(const std::string& in)
{
    std::string s = in;
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB &&
        (unsigned char)s[2] == 0xBF)
        s.erase(0, 3);
    for (char& ch : s) {
        const unsigned char u = (unsigned char)ch;
        if (ch == ',' || ch == ';' || ch == '\t' || ch == '"' || ch == '\'' || u == 0xA0)
            ch = ' ';
    }
    return s;
}

// 解析核心: 从已打开的流读位姿
PoseLoadResult loadPosesStream(std::istream& in, const PoseFormat& fmt, double unitScale)
{
    PoseLoadResult res;
    std::string line;
    int lineNo = 0;
    bool headerSkipped = false;
    while (std::getline(in, line)) {
        ++lineNo;
        // 去注释
        const auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = normalizeLine(line);
        std::istringstream ss(line);
        std::vector<double> v;
        double d;
        while (ss >> d) v.push_back(d);
        if (v.empty()) {
            // 全非数值行: 首行视为表头(CSV 常见 "x,y,z,qx,qy,qz,qw"), 其余忽略
            if (!headerSkipped && lineNo == 1) { headerSkipped = true; continue; }
            continue;
        }
        headerSkipped = true;
        const size_t need = (fmt.type == PoseFormat::Type::Quat) ? 7
                          : (fmt.type == PoseFormat::Type::Matrix) ? 12 : 6;
        if (v.size() != need) {
            res.error = "第 " + std::to_string(lineNo) + " 行数值个数不符(需要 " +
                        std::to_string(need) + ", 实际 " + std::to_string(v.size()) + ")";
            return res;
        }
        try {
            res.poses.push_back(poseToMatrix(v, fmt, unitScale));
        } catch (const std::exception& e) {
            res.error = std::string("第 ") + std::to_string(lineNo) + " 行: " + e.what();
            return res;
        }
        res.rawLines.push_back(line);
    }
    res.ok = !res.poses.empty();
    if (res.poses.empty()) res.error = "未解析到任何位姿";
    return res;
}
} // namespace

PoseLoadResult loadPoses(const std::string& filePath, const PoseFormat& fmt, double unitScale)
{
    PoseLoadResult res;
    std::ifstream in(filePath);
    if (!in) { res.error = "无法打开文件: " + filePath; return res; }
    return loadPosesStream(in, fmt, unitScale);
}

PoseLoadResult loadPoses(const std::wstring& filePath, const PoseFormat& fmt, double unitScale)
{
    PoseLoadResult res;
    std::ifstream in(filePath); // MSVC ifstream 支持 wstring 路径, 中文安全
    if (!in) { res.error = "无法打开文件(w)"; return res; }
    return loadPosesStream(in, fmt, unitScale);
}

} // namespace hc
