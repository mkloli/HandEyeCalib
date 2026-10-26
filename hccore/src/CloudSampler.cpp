#define _USE_MATH_DEFINES
#include <hccore/CloudSampler.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <map>
#include <limits>

namespace hc {

static Eigen::Matrix3d crossMat(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    return m;
}

static bool parsePointFile(const std::string& path, std::vector<float>& xyz, int& rows, int& cols);

static bool parsePointFile(const std::string& path, std::vector<float>& xyz, int& rows, int& cols);
static bool parsePointFileW(const std::wstring& path, std::vector<float>& xyz, int& rows, int& cols);

static bool parsePointStream(std::istream& in, std::vector<float>& xyz, int& rows, int& cols);

bool CloudSampler::load(const std::string& path, int expectRows, int expectCols)
{
    std::vector<float> xyz;
    int rows = 0, cols = 0;
    if (!parsePointFile(path, xyz, rows, cols))
        return false;
    // 很多 PLY 不写 obj_info 宽高, 只有点数: 点数 == 期望行×列 时按 organized 还原
    if (expectRows > 0 && expectCols > 0 && rows == 1 && cols == (int)(xyz.size() / 3) &&
        (long long)expectRows * expectCols == (long long)xyz.size() / 3) {
        rows = expectRows;
        cols = expectCols;
    }
    if (expectRows > 0 && (rows != expectRows || cols != expectCols))
        return false;
    m_cloud = cv::Mat(rows, cols, CV_32FC3, xyz.data()).clone();
    return true;
}

bool CloudSampler::load(const std::wstring& path, int expectRows, int expectCols)
{
    std::vector<float> xyz;
    int rows = 0, cols = 0;
    if (!parsePointFileW(path, xyz, rows, cols)) {
        m_error = "点云解析失败(不是有效 PLY/PCD, 或缺少 x/y/z 属性)";
        return false;
    }
    // 很多 PLY 不写 obj_info 宽高, 只有点数: 点数 == 期望行×列 时按 organized 还原
    if (expectRows > 0 && expectCols > 0 && rows == 1 && cols == (int)(xyz.size() / 3) &&
        (long long)expectRows * expectCols == (long long)xyz.size() / 3) {
        rows = expectRows;
        cols = expectCols;
    }
    if (expectRows > 0 && (rows != expectRows || cols != expectCols)) {
        m_error = "点云 " + std::to_string(cols) + "x" + std::to_string(rows) + "(" +
                  std::to_string(xyz.size() / 3) + " 点) 与图像 " + std::to_string(expectCols) + "x" +
                  std::to_string(expectRows) + "(" + std::to_string((long long)expectRows * expectCols) +
                  " 点) 不匹配";
        return false;
    }
    m_error.clear();
    m_cloud = cv::Mat(rows, cols, CV_32FC3, xyz.data()).clone();
    return true;
}

static bool parsePointFile(const std::string& path, std::vector<float>& xyz, int& rows, int& cols)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    return parsePointStream(in, xyz, rows, cols);
}

static bool parsePointFileW(const std::wstring& path, std::vector<float>& xyz, int& rows, int& cols)
{
    std::ifstream in(path, std::ios::binary); // MSVC ifstream 支持 wstring 路径
    if (!in) return false;
    return parsePointStream(in, xyz, rows, cols);
}

static bool parsePointStream(std::istream& in, std::vector<float>& xyz, int& rows, int& cols)
{
    std::string magic;
    in >> magic;
    if (magic == "ply") {
        int n = 0, fmt = 0;
        std::map<std::string, int> props;
        std::vector<std::string> order;
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            std::string tag; ss >> tag;
            if (tag == "format") {
                std::string f; ss >> f;
                fmt = (f == "binary_little_endian") ? 1 : 0;
            } else if (tag == "element") {
                std::string name; int cnt; ss >> name >> cnt;
                if (name == "vertex") n = cnt;
            } else if (tag == "property") {
                std::string t, name; ss >> t >> name;
                props[name] = (int)order.size();
                order.push_back(name);
            } else if (tag == "obj_info") {
                std::string k; ss >> k;
                if (k == "num_cols" || k == "cols") ss >> cols;
                if (k == "num_rows" || k == "rows") ss >> rows;
            } else if (tag == "end_header") {
                break;
            }
        }
        if (n <= 0 || !props.count("x") || !props.count("y") || !props.count("z")) return false;
        if (cols <= 0) { cols = n; rows = 1; }
        xyz.resize((size_t)n * 3, std::numeric_limits<float>::quiet_NaN());
        const int maxProp = (int)order.size();
        if (fmt == 0) {
            for (int i = 0; i < n; ++i) {
                std::string l;
                if (!std::getline(in, l)) break;
                std::istringstream ss(l);
                std::vector<double> vals;
                double d;
                while (ss >> d) vals.push_back(d);
                if ((int)vals.size() < maxProp) continue;
                xyz[(size_t)i * 3 + 0] = (float)vals[props["x"]];
                xyz[(size_t)i * 3 + 1] = (float)vals[props["y"]];
                xyz[(size_t)i * 3 + 2] = (float)vals[props["z"]];
            }
        } else {
            for (int i = 0; i < n; ++i) {
                float x = std::numeric_limits<float>::quiet_NaN();
                float y = x, z = x;
                for (int p = 0; p < maxProp; ++p) {
                    const std::string& nm = order[p];
                    float v;
                    in.read((char*)&v, 4);
                    if (nm == "x") x = v;
                    else if (nm == "y") y = v;
                    else if (nm == "z") z = v;
                }
                xyz[(size_t)i * 3 + 0] = x;
                xyz[(size_t)i * 3 + 1] = y;
                xyz[(size_t)i * 3 + 2] = z;
            }
        }
        return true;
    }
    if (magic == "#") { // PCD 首行常为 "# .PCD v0.7"
        std::string line;
        int n = 0;
        std::vector<std::string> fields;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            std::string tag; ss >> tag;
            if (tag == "POINTS") ss >> n;
            else if (tag == "WIDTH") ss >> cols;
            else if (tag == "HEIGHT") ss >> rows;
            else if (tag == "FIELDS") { std::string f; while (ss >> f) fields.push_back(f); }
            else if (tag == "DATA") break;
        }
        if (n <= 0) return false;
        if (cols <= 0) { cols = n; rows = 1; }
        xyz.resize((size_t)n * 3, std::numeric_limits<float>::quiet_NaN());
        int ix = -1, iy = -1, iz = -1;
        for (int i = 0; i < (int)fields.size(); ++i) {
            if (fields[i] == "x") ix = i;
            if (fields[i] == "y") iy = i;
            if (fields[i] == "z") iz = i;
        }
        if (ix < 0) return false;
        std::string l;
        for (int i = 0; i < n && std::getline(in, l); ++i) {
            std::istringstream ss(l);
            std::vector<double> vals; double d;
            while (ss >> d) vals.push_back(d);
            int mx = ix;
            if (iy > mx) mx = iy;
            if (iz > mx) mx = iz;
            if ((int)vals.size() <= mx) continue;
            xyz[(size_t)i * 3 + 0] = (float)vals[ix];
            xyz[(size_t)i * 3 + 1] = (float)vals[iy >= 0 ? iy : ix];
            xyz[(size_t)i * 3 + 2] = (float)vals[iz >= 0 ? iz : ix];
        }
        return true;
    }
    return false;
}

bool CloudSampler::sample(double u, double v, cv::Point3f& out) const
{
    const int r0 = (int)v, c0 = (int)u;
    if (r0 < 0 || c0 < 0 || r0 >= m_cloud.rows || c0 >= m_cloud.cols) return false;

    auto atPix = [&](int r, int c) -> Eigen::Vector3d {
        r = std::max(0, std::min(r, m_cloud.rows - 1));
        c = std::max(0, std::min(c, m_cloud.cols - 1));
        const cv::Vec3f& p = m_cloud.at<cv::Vec3f>(r, c);
        // 结构光点云用 NaN 或 (0,0,0) 表示无效点, 两种都当空洞
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            (p[0] == 0.f && p[1] == 0.f && p[2] == 0.f))
            return { std::numeric_limits<double>::quiet_NaN(), 0, 0 };
        return { p[0], p[1], p[2] };
    };

    // 5x5 窗口: 反距离加权插值 + 最小二乘平面投影(压深度量化噪声)
    // 窗口内有效点不足时(标定板反光/边缘空洞)放大到 9x9 再试
    int W = 2;
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(81);
    for (; W <= 4; W += 2) {
        pts.clear();
        for (int dr = -W; dr <= W; ++dr)
            for (int dc = -W; dc <= W; ++dc) {
                const auto p = atPix(r0 + dr, c0 + dc);
                if (std::isfinite(p[0])) pts.push_back(p);
            }
        if ((int)pts.size() >= 6) break;
    }
    if (pts.size() < 6) return false;
    if (W > 2) W -= 2;   // 下面按实际生效的窗口做加权

    // 反距离加权 亚像素插值
    Eigen::Vector3d weighted = Eigen::Vector3d::Zero();
    double sw = 0;
    for (int dr = -W; dr <= W; ++dr)
        for (int dc = -W; dc <= W; ++dc) {
            const double du = (c0 + dc) - u, dv = (r0 + dr) - v;
            const double w = 1.0 / (1.0 + du * du + dv * dv);
            const auto p = atPix(r0 + dr, c0 + dc);
            if (!std::isfinite(p[0])) continue;
            weighted += w * p;
            sw += w;
        }
    if (sw < 1e-9) return false;
    weighted /= sw;

    // 平面拟合
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : pts) mean += p;
    mean /= (double)pts.size();
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto& p : pts) cov += (p - mean) * (p - mean).transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
    const Eigen::Vector3d n = es.eigenvectors().col(0);
    const double d = n.dot(mean);
    const Eigen::Vector3d proj = weighted - (n.dot(weighted) - d) * n;

    out = cv::Point3f((float)proj[0], (float)proj[1], (float)proj[2]);
    return true;
}

bool CloudSampler::sample(double u, double v, Eigen::Vector3d& out) const
{
    cv::Point3f p;
    if (!sample(u, v, p)) return false;
    out = { p.x, p.y, p.z };
    return true;
}

cv::Matx44d umeyama(const std::vector<cv::Point3f>& src, const std::vector<cv::Point3f>& dst)
{
    const size_t n = src.size();
    Eigen::Matrix3Xd A(3, (Eigen::Index)n), B(3, (Eigen::Index)n);
    for (size_t i = 0; i < n; ++i) {
        A.col((Eigen::Index)i) = Eigen::Vector3f(src[i].x, src[i].y, src[i].z).cast<double>();
        B.col((Eigen::Index)i) = Eigen::Vector3f(dst[i].x, dst[i].y, dst[i].z).cast<double>();
    }
    const Eigen::Vector3d ma = A.rowwise().mean(), mb = B.rowwise().mean();
    A.colwise() -= ma;
    B.colwise() -= mb;
    const Eigen::Matrix3d H = A * B.transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose();
    if (R.determinant() < 0) {
        Eigen::Matrix3d V = svd.matrixV();
        V.col(2) *= -1;
        R = V * svd.matrixU().transpose();
    }
    cv::Matx44d T = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            T(r, c) = R(r, c);
    const Eigen::Vector3d t = mb - R * ma;
    for (int i = 0; i < 3; ++i) T(i, 3) = t(i);
    return T;
}

cv::Matx44d refineRigid(const std::vector<cv::Point3f>& obs, const std::vector<cv::Point3f>& model,
                        const cv::Matx44d& T_init)
{
    cv::Matx44d T = T_init;
    for (int iter = 0; iter < 30; ++iter) {
        Eigen::Matrix3d R;
        Eigen::Vector3d t;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) R(r, c) = T(r, c);
            t(r) = T(r, 3);
        }
        Eigen::MatrixXd J((Eigen::Index)obs.size() * 3, 6);
        Eigen::VectorXd r((Eigen::Index)obs.size() * 3);
        for (size_t i = 0; i < obs.size(); ++i) {
            const Eigen::Vector3d p(obs[i].x, obs[i].y, obs[i].z);
            const Eigen::Vector3d q(model[i].x, model[i].y, model[i].z);
            const Eigen::Vector3d e = R * p + t - q;
            r.block<3, 1>((Eigen::Index)i * 3, 0) = e;
            J.block<3, 3>((Eigen::Index)i * 3, 0) = Eigen::Matrix3d::Identity();
            J.block<3, 3>((Eigen::Index)i * 3, 3) = -R * crossMat(p);
        }
        const Eigen::VectorXd dx = (J.transpose() * J).ldlt().solve(-J.transpose() * r);
        t += dx.head<3>();
        const double w = dx.tail<3>().norm();
        // 雅可比是体坐标增量(∂e/∂ω = -R[p]×), 更新必须右乘: R <- R*exp([ω]×)
        // (原先左乘 exp* R, 与雅可比不同框 → GN 发散, 板位姿完全错)
        if (w > 1e-15)
            R = R * Eigen::AngleAxisd(w, dx.tail<3>().normalized()).toRotationMatrix();
        for (int rr = 0; rr < 3; ++rr) {
            for (int cc = 0; cc < 3; ++cc) T(rr, cc) = R(rr, cc);
            T(rr, 3) = t(rr);
        }
        if (dx.norm() < 1e-10) break;
    }
    return T;
}

} // namespace hc
