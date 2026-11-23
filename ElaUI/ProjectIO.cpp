#define _USE_MATH_DEFINES
#include "ProjectIO.h"
#include <hccore/PoseConvert.h>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QFile>
#include <QFileInfo>
#include <QDateTime>
#include <QTextStream>
#include <cmath>

namespace hc {

// HTML/CSV 输出用的小写入器: 关键是把 const char* 当 UTF-8 处理。
// QTextStream::operator<<(const char*) 按 Latin-1 解释, 源码里的中文字面量(UTF-8 字节)
// 会被二次编码 → 导出的 html 全是乱码, 所以这里统一 fromUtf8 后按字节写。
namespace {
class Utf8Writer
{
public:
    explicit Utf8Writer(QByteArray& buf) : m_buf(&buf) {}
    Utf8Writer& operator<<(const char* s) { m_buf->append(QString::fromUtf8(s).toUtf8()); return *this; }
    Utf8Writer& operator<<(const QString& s) { m_buf->append(s.toUtf8()); return *this; }
    Utf8Writer& operator<<(int v) { m_buf->append(QByteArray::number(v)); return *this; }
    Utf8Writer& operator<<(unsigned v) { m_buf->append(QByteArray::number(v)); return *this; }
    Utf8Writer& operator<<(long long v) { m_buf->append(QByteArray::number(v)); return *this; }
    Utf8Writer& operator<<(size_t v) { m_buf->append(QByteArray::number((qulonglong)v)); return *this; }
    Utf8Writer& operator<<(double v) { m_buf->append(QByteArray::number(v, 'g', 10)); return *this; }
private:
    QByteArray* m_buf;
};
} // namespace

static QJsonObject matToJson(const Eigen::Matrix4d& T)
{
    QJsonArray a;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) a.append(T(r, c));
    QJsonObject o;
    o["m"] = a;
    return o;
}

static Eigen::Matrix4d matFromJson(const QJsonObject& o)
{
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    const QJsonArray a = o["m"].toArray();
    for (int i = 0; i < 16 && i < a.size(); ++i)
        T(i / 4, i % 4) = a[i].toDouble();
    return T;
}

bool saveProject(const CalibProject& proj, const QString& path)
{
    QJsonObject root;
    root["version"] = 1;
    root["mode"] = proj.cfg.mode == CalibMode::EyeInHand ? "eih" : "eth";
    root["camType"] = proj.cfg.camType == CameraType::Cam2D ? "2d" : "3d";
    root["cloudUnitMm"] = proj.cfg.cloudUnitMm;
    root["boardType"] = proj.cfg.board.type == hc::BoardType::Chessboard ? "chess" : "circle";
    root["boardAsymmetric"] = proj.cfg.board.asymmetric;
    root["boardCols"] = proj.cfg.board.cols;
    root["boardRows"] = proj.cfg.board.rows;
    root["boardSpacing"] = proj.cfg.board.spacing;
    root["boardCircleDia"] = proj.cfg.board.circleDiameter;
    root["boardRowRatio"] = proj.cfg.board.rowSpacingRatio;
    root["blobMinArea"] = proj.cfg.board.blobMinArea;
    root["blobMaxArea"] = proj.cfg.board.blobMaxArea;
    root["blobMinCircularity"] = proj.cfg.board.blobMinCircularity;
    root["blobMinConvexity"] = proj.cfg.board.blobMinConvexity;
    root["blobMinInertia"] = proj.cfg.board.blobMinInertiaRatio;
    root["poseType"] = (int)proj.cfg.poseFmt.type;
    root["rpyOrder"] = (int)proj.cfg.poseFmt.order;
    root["axisFrame"] = (int)proj.cfg.poseFmt.frame;
    root["quatWFirst"] = proj.cfg.poseFmt.quatWFirst;
    root["useAllPairs"] = proj.cfg.useAllPairs;
    root["autoRefine"] = proj.cfg.autoRefine;
    root["lockRotation"] = proj.cfg.lockRotation;
    root["singleAxis"] = proj.cfg.singleAxis;
    for (int i = 0; i < 3; ++i) root[QString("axisDir%1").arg(i)] = proj.cfg.axisDir[i];
    root["unitMm"] = proj.cfg.lengthUnitMm;
    root["useManualIntr"] = proj.cfg.useManualIntr;
    root["estimateK3"] = proj.cfg.estimateK3;
    root["intrK3"] = proj.cfg.k3;
    root["intrFx"] = proj.cfg.fx;
    root["intrFy"] = proj.cfg.fy;
    root["intrCx"] = proj.cfg.cx;
    root["intrCy"] = proj.cfg.cy;
    root["distK1"] = proj.cfg.k1;
    root["distK2"] = proj.cfg.k2;
    root["distP1"] = proj.cfg.p1;
    root["distP2"] = proj.cfg.p2;
    QJsonArray axes;
    for (bool b : proj.cfg.activeAxes) axes.append(b);
    root["activeAxes"] = axes;
    root["intrK"] = [&]{ QJsonArray a; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) a.append(proj.intr.K.at<double>(r, c)); return a; }();
    QJsonArray dist;
    for (int i = 0; i < proj.intr.dist.total(); ++i) dist.append(proj.intr.dist.at<double>(i));
    root["intrDist"] = dist;
    root["intrRms"] = proj.intr.rms;
    root["intrValid"] = proj.intr.valid;
    root["handEye"] = matToJson(proj.handEye);
    root["solved"] = proj.solved;
    root["refined"] = proj.refined;

    QJsonArray stArr;
    for (const auto& s : proj.stations) {
        QJsonObject so;
        so["image"] = s.imagePath;
        QJsonArray framesArr;
        for (const auto& f : s.frames) framesArr.append(f);
        so["frames"] = framesArr;
        so["framesUsed"] = s.framesUsed;
        so["frameDevPx"] = s.frameDevPx;
        so["cloud"] = s.cloudPath;
        so["poseRaw"] = s.poseRaw;
        so["hasPose"] = s.hasPose;
        so["robotPose"] = matToJson(s.robotPose);
        if (s.detectOk) {
            QJsonArray pts;
            for (const auto& p : s.features) pts.append(QJsonArray{ p.x, p.y });
            so["features"] = pts;
            QJsonArray tcb;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) tcb.append(s.T_cb(r, c));
            so["Tcb"] = tcb;
            so["reprojErr"] = s.reprojErr;
        }
        so["detectOk"] = s.detectOk;
        so["excluded"] = s.excluded;
        stArr.append(so);
    }
    root["stations"] = stArr;

    QJsonDocument doc(root);
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly)) return false;
    f.write(doc.toJson());
    return true;
}

bool loadProject(CalibProject& proj, const QString& path, QString* err)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (err) *err = QObject::tr("无法打开工程文件");
        return false;
    }
    const QJsonObject root = QJsonDocument::fromJson(f.readAll()).object();
    proj = CalibProject{};
    proj.cfg.mode = root["mode"].toString() == "eih" ? CalibMode::EyeInHand : CalibMode::EyeToHand;
    proj.cfg.camType = root["camType"].toString() == "2d" ? CameraType::Cam2D : CameraType::Cam3D;
    proj.cfg.cloudUnitMm = root["cloudUnitMm"].toBool(true);
    proj.cfg.board.type = root["boardType"].toString() == "chess" ? hc::BoardType::Chessboard : hc::BoardType::Circles;
    proj.cfg.board.asymmetric = root["boardAsymmetric"].toBool(false);
    proj.cfg.board.cols = root["boardCols"].toInt(9);
    proj.cfg.board.rows = root["boardRows"].toInt(6);
    proj.cfg.board.spacing = root["boardSpacing"].toDouble(20);
    proj.cfg.board.circleDiameter = root["boardCircleDia"].toDouble(5);
    // 旧工程有此键则原样读取(不静默改值, 求解时自检会提示); 无此键按 OpenCV 标准 0.5
    proj.cfg.board.rowSpacingRatio = root["boardRowRatio"].toDouble(0.5);
    proj.cfg.board.blobMinArea = root["blobMinArea"].toDouble(50);
    proj.cfg.board.blobMaxArea = root["blobMaxArea"].toDouble(5000);
    proj.cfg.board.blobMinCircularity = root["blobMinCircularity"].toDouble(0.8);
    proj.cfg.board.blobMinConvexity = root["blobMinConvexity"].toDouble(0.9);
    proj.cfg.board.blobMinInertiaRatio = root["blobMinInertia"].toDouble(0.5);
    proj.cfg.poseFmt.type = (hc::PoseFormat::Type)root["poseType"].toInt(0);
    proj.cfg.poseFmt.order = (hc::EulerOrder)root["rpyOrder"].toInt(0);
    proj.cfg.poseFmt.frame = (hc::AxisFrame)root["axisFrame"].toInt(1);
    proj.cfg.poseFmt.quatWFirst = root["quatWFirst"].toBool(true);
    proj.cfg.useAllPairs = root["useAllPairs"].toBool(true);
    proj.cfg.autoRefine = root["autoRefine"].toBool(true);
    proj.cfg.lockRotation = root["lockRotation"].toBool(false);
    proj.cfg.singleAxis = root["singleAxis"].toBool(false);   // 旧工程无此键 -> 关(6DOF 行为不变)
    {
        const double def[3] = { 0.0, 0.0, 1.0 };
        for (int i = 0; i < 3; ++i)
            proj.cfg.axisDir[i] = root.contains(QString("axisDir%1").arg(i))
                ? root[QString("axisDir%1").arg(i)].toDouble(def[i]) : def[i];
    }
    proj.cfg.lengthUnitMm = root["unitMm"].toBool(true);
    proj.cfg.useManualIntr = root["useManualIntr"].toBool(false);
    proj.cfg.estimateK3 = root["estimateK3"].toBool(false);   // 旧工程无此键 -> 固定 k3
    proj.cfg.k3 = root["intrK3"].toDouble(0.0);
    proj.cfg.fx = root["intrFx"].toDouble(0);
    proj.cfg.fy = root["intrFy"].toDouble(0);
    proj.cfg.cx = root["intrCx"].toDouble(0);
    proj.cfg.cy = root["intrCy"].toDouble(0);
    proj.cfg.k1 = root["distK1"].toDouble(0);
    proj.cfg.k2 = root["distK2"].toDouble(0);
    proj.cfg.p1 = root["distP1"].toDouble(0);
    proj.cfg.p2 = root["distP2"].toDouble(0);
    const QJsonArray axes = root["activeAxes"].toArray();
    for (int i = 0; i < 6 && i < axes.size(); ++i) proj.cfg.activeAxes[i] = axes[i].toBool(true);
    const QJsonArray K = root["intrK"].toArray();
    for (int i = 0; i < 9 && i < K.size(); ++i) proj.intr.K.at<double>(i / 3, i % 3) = K[i].toDouble();
    proj.intr.dist = cv::Mat::zeros(1, 5, CV_64F);
    const QJsonArray D = root["intrDist"].toArray();
    for (int i = 0; i < (int)D.size() && i < 5; ++i) proj.intr.dist.at<double>(i) = D[i].toDouble();
    proj.intr.rms = root["intrRms"].toDouble();
    proj.intr.valid = root["intrValid"].toBool(false);
    proj.handEye = matFromJson(root["handEye"].toObject());
    proj.solved = root["solved"].toBool(false);
    proj.refined = root["refined"].toBool(false);

    const QJsonArray stArr = root["stations"].toArray();
    for (const auto& v : stArr) {
        const QJsonObject so = v.toObject();
        Station s;
        s.imagePath = so["image"].toString();
        for (const auto& v : so["frames"].toArray()) s.frames.push_back(v.toString());
        s.framesUsed = so["framesUsed"].toInt(0);
        s.frameDevPx = so["frameDevPx"].toDouble(0.0);
        s.cloudPath = so["cloud"].toString();
        s.poseRaw = so["poseRaw"].toString();
        s.hasPose = so["hasPose"].toBool(false);
        s.robotPose = matFromJson(so["robotPose"].toObject());
        s.detectOk = so["detectOk"].toBool(false);
        s.excluded = so["excluded"].toBool(false);
        s.hasImage = !s.imagePath.isEmpty() || !s.cloudPath.isEmpty();
        if (s.detectOk) {
            const QJsonArray pts = so["features"].toArray();
            for (const auto& p : pts) {
                const QJsonArray xy = p.toArray();
                if (xy.size() >= 2) s.features.emplace_back((float)xy[0].toDouble(), (float)xy[1].toDouble());
            }
            const QJsonArray tcb = so["Tcb"].toArray();
            for (int i = 0; i < 16 && i < tcb.size(); ++i)
                s.T_cb(i / 4, i % 4) = tcb[i].toDouble();
            s.reprojErr = so["reprojErr"].toDouble();
        }
        proj.stations.push_back(s);
    }
    return true;
}

bool exportReport(const CalibProject& proj, const QString& htmlPath)
{
    QFile f(htmlPath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
    QByteArray buf;
    Utf8Writer ts(buf);
    const double k = proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    const QString unit = proj.cfg.lengthUnitMm ? "mm" : "m";
    ts << "<!DOCTYPE html><html><head><meta charset='utf-8'><title>手眼标定报告</title>"
       << "<style>body{font-family:'Microsoft YaHei',sans-serif;margin:32px;color:#222}"
       << "table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #bbb;padding:6px 14px;text-align:right}"
       << "th{background:#f0f0f0}h1{font-size:20px}h2{font-size:16px;color:#1976D2}</style></head><body>"
       << "<h1>机器人手眼标定报告</h1>"
       << "<p>生成时间: " << QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss") << "</p>"
       << "<h2>配置</h2><table><tr><th>项目</th><th>值</th></tr>"
       << "<tr><td>标定模式</td><td>" << (proj.cfg.mode == CalibMode::EyeInHand ? "眼在手上" : "眼在手外") << "</td></tr>"
       << "<tr><td>相机类型</td><td>" << (proj.cfg.camType == CameraType::Cam2D ? "2D 面阵" : "3D 结构光") << "</td></tr>"
       << "<tr><td>标定板</td><td>" << (proj.cfg.board.type == hc::BoardType::Chessboard ? "棋盘格" : "圆点阵")
       << " " << proj.cfg.board.cols << "x" << proj.cfg.board.rows << " @ " << proj.cfg.board.spacing << unit << "</td></tr>"
       << "<tr><td>站位数</td><td>" << (int)proj.stations.size() << "</td></tr></table>";
    // 少轴模式: 标注不可观分量来源, 避免把先验当成标定结果使用
    if (proj.cfg.singleAxis || proj.cfg.lockRotation) {
        Eigen::Vector3d ax(proj.cfg.axisDir[0], proj.cfg.axisDir[1], proj.cfg.axisDir[2]);
        if (!(ax.norm() > 1e-9)) ax = Eigen::Vector3d::UnitZ();
        ax.normalize();
        const Eigen::Vector3d pt(proj.cfg.mountPriorTMm[0], proj.cfg.mountPriorTMm[1], proj.cfg.mountPriorTMm[2]);
        const double tAxisMm = pt.dot(ax);
        ts << "<h2>少轴标定说明</h2><p style='color:#b35900'>"
           << (proj.cfg.singleAxis ? "单轴模式" : "锁定旋转模式")
           << ": 沿回转轴 (" << QString::number(ax.x(), 'f', 3) << ", " << QString::number(ax.y(), 'f', 3)
           << ", " << QString::number(ax.z(), 'f', 3) << ") 的平移分量在该机构下不可观, 取自配置先验 "
           << QString::number(tAxisMm, 'f', 3) << " mm, 不是标定结果";
        if (std::abs(tAxisMm) < 1e-9) ts << " (先验为 0, 该分量无物理意义)";
        if (proj.cfg.lockRotation)
            ts << "; 手眼旋转取配置的安装 RPY (" << QString::number(proj.cfg.mountRpyDeg[0], 'f', 3) << ", "
               << QString::number(proj.cfg.mountRpyDeg[1], 'f', 3) << ", "
               << QString::number(proj.cfg.mountRpyDeg[2], 'f', 3) << ") deg";
        ts << "。</p>";
    }
    if (proj.intr.valid) {
        ts << "<h2>相机内参</h2><table><tr>";
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) ts << "<td>" << QString::number(proj.intr.K.at<double>(r, c), 'f', 3) << "</td>";
        ts << "</tr></table><p>标定 rms = " << QString::number(proj.intr.rms, 'f', 4) << " px</p>";
    }
    ts << "<h2>手眼矩阵 (平移单位 " << unit << ")</h2><table><tr>";
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
                    ts << "<td>" << QString::number(proj.handEye(r, c) * (r < 3 && c == 3 ? k : 1.0), 'f', 6) << "</td>";
    ts << "</tr></table>";
    // 欧拉角/四元数
    const auto q = hc::matrixToQuat(proj.handEye);
    const auto rpy = hc::rotationToRpy(proj.handEye.block<3,3>(0,0), hc::EulerOrder::XYZ, hc::AxisFrame::Extrinsic);
    ts << "<h2>姿态表示</h2><table><tr><th>RPY XYZ (deg)</th><th>四元数 (w,x,y,z)</th></tr>"
       << "<tr><td>" << QString::number(rpy[0]*180/M_PI, 'f', 4) << ", " << QString::number(rpy[1]*180/M_PI, 'f', 4)
       << ", " << QString::number(rpy[2]*180/M_PI, 'f', 4) << "</td><td>"
       << QString::number(q.w(), 'f', 6) << ", " << QString::number(q.x(), 'f', 6) << ", "
       << QString::number(q.y(), 'f', 6) << ", " << QString::number(q.z(), 'f', 6) << "</td></tr></table>";
    ts << "<h2>站位明细</h2><table><tr><th>#</th><th>图像</th><th>检测</th><th>重投影(px)</th></tr>";
    for (size_t i = 0; i < proj.stations.size(); ++i) {
        const auto& s = proj.stations[i];
        ts << "<tr><td>" << (int)i + 1 << "</td><td>" << QFileInfo(s.imagePath).fileName()
           << "</td><td>" << (s.detectOk ? "OK" : "失败") << "</td><td>"
           << QString::number(s.reprojErr, 'f', 3) << "</td></tr>";
    }
    ts << "</table></body></html>";
    f.write(buf);
    return true;
}

bool exportCsv(const CalibProject& proj, const QString& csvPath)
{
    QFile f(csvPath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
    QByteArray buf;
    Utf8Writer ts(buf);
    ts << "# HandEyeCalib Report\n";
    const double k = proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c)
            ts << (c ? "," : "") << QString::number(proj.handEye(r, c) * (r < 3 && c == 3 ? k : 1.0), 'f', 8);
        ts << "\n";
    }
    ts << "# station,image,cloud,detect,reprojPx,robotPose\n";
    for (size_t i = 0; i < proj.stations.size(); ++i) {
        const auto& s = proj.stations[i];
        ts << i + 1 << "," << s.imagePath << "," << s.cloudPath << ","
           << (s.detectOk ? "OK" : "FAIL") << "," << QString::number(s.reprojErr, 'f', 4) << ","
           << s.poseRaw << "\n";
    }
    f.write(buf);
    return true;
}

} // namespace hc
