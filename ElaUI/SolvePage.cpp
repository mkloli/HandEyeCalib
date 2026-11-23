#define _USE_MATH_DEFINES
#include "SolvePage.h"
#include "ProjectData.h"
#include <hccore/HandEyeSolvers.h>
#include <hccore/HandEyeRefiner.h>
#include <hccore/IntrinsicsSolver.h>
#include <hccore/BoardDetector.h>
#include <hccore/CloudSampler.h>
#include <hccore/PoseConvert.h>
#include <algorithm>
#include <cmath>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMessageBox>
#include <QStringList>
#include <QFile>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>

static cv::Matx44d toCv(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            m(r, c) = e(r, c);
    return m;
}
static Eigen::Matrix4d toEig(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            e(r, c) = m(r, c);
    return e;
}

// 中文路径安全读图(QFile 字节 + imdecode; OpenCV imread 路径走 ANSI 代码页, 中文路径乱码)
static cv::Mat hcReadImage(const QString& path, int flags = cv::IMREAD_COLOR)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    const QByteArray bytes = f.readAll();
    return cv::imdecode(cv::Mat(1, bytes.size(), CV_8UC1, (void*)bytes.constData()), flags);
}

SolvePage::SolvePage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QVBoxLayout(this);
    auto* topRow = new QHBoxLayout;
    m_solveBtn = new ElaPushButton(tr("求解手眼"));
    m_solveBtn->setObjectName("navNext");
    m_health = new ElaText(tr("未求解"));
    m_health->setTextStyle(ElaTextType::Body);
    m_obs = new ElaText;
    m_obs->setIsWrapAnywhere(true);
    m_obs->setTextStyle(ElaTextType::Caption);
    topRow->addWidget(m_solveBtn);
    topRow->addWidget(m_health, 1);
    root->addLayout(topRow);
    root->addWidget(m_obs);

    m_matrix = new ElaPlainTextEdit;
    m_matrix->setReadOnly(true);
    m_matrix->setMaximumHeight(140);
    m_matrix->setPlaceholderText(tr("手眼矩阵 (求解后显示)"));

    m_resModel = new QStandardItemModel(0, 4, this);
    m_resModel->setHorizontalHeaderLabels({ tr("站位对"), tr("旋转残差(deg)"), tr("平移残差(mm)"), tr("重投影max(px)") });
    m_resTable = new ElaTableView;
    m_resTable->setModel(m_resModel);
    m_resTable->horizontalHeader()->setStretchLastSection(true);
    m_resTable->verticalHeader()->setVisible(false);
    m_resTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_resTable->setSelectionBehavior(QAbstractItemView::SelectRows);

    auto* matTitle = new ElaText(tr("手眼矩阵:"));
    matTitle->setTextStyle(ElaTextType::BodyStrong);
    root->addWidget(matTitle);
    root->addWidget(m_matrix);
    auto* resTitle = new ElaText(tr("逐对残差:"));
    resTitle->setTextStyle(ElaTextType::BodyStrong);
    root->addWidget(resTitle, 0);
    root->addWidget(m_resTable, 1);

    connect(m_solveBtn, &ElaPushButton::clicked, this, &SolvePage::solve);
}

void SolvePage::refresh()
{
    m_health->setText(tr("未求解"));
    m_obs->clear();
    m_matrix->clear();
    m_resModel->setRowCount(0);
}

void SolvePage::solve()
{
    // 兜底同步: 不依赖导航信号, 求解前把配置页当前 UI 写回工程
    if (m_syncCfg) m_syncCfg();
    m_obs->clear(); // 本次求解的提示从空开始(点序纠正 + 可观测性拼接显示)
    bool ratioChecked = false; // 交错板行距比自检每次求解只做一次
    const auto& st = m_proj.stations;
    // 1. 板位姿: 已有 T_cb 则用, 否则现算
    // g2b/t2c/valid 与工程站位一一对应, 再由 pickStations 统一筛选并给出原始下标映射
    std::vector<cv::Matx44d> g2b, t2c;
    std::vector<bool> valid;
    g2b.reserve(st.size());
    t2c.reserve(st.size());
    valid.reserve(st.size());
    const double circleR = hc::circleRadiusMeters(m_proj.cfg.board); // 圆半径(米), 勿用直径
    for (size_t i = 0; i < st.size(); ++i) {
        const auto& s = st[i];
        if (!s.detectOk || !s.hasPose || s.excluded) {
            g2b.push_back(cv::Matx44d::eye());
            t2c.push_back(cv::Matx44d::eye());
            valid.push_back(false);
            continue;
        }
        cv::Matx44d T;
        if (m_proj.cfg.camType == CameraType::Cam2D) {
            if (!m_proj.intr.valid) {
                // 未标内参: 手动内参优先, 否则用全部有效站位自标定
                int imgW = 0, imgH = 0;
                cv::Mat img;
                for (const auto& q : m_proj.stations) {
                    if (q.imagePath.isEmpty()) continue;
                    img = hcReadImage(q.imagePath);
                    if (!img.empty()) { imgW = img.cols; imgH = img.rows; break; }
                }
                std::vector<std::vector<cv::Point2f>> ips;
                std::vector<std::vector<cv::Point3f>> ops;
                for (const auto& q : m_proj.stations) {
                    if (!q.detectOk) continue;
                    ips.push_back(q.features);
                    ops.push_back(hc::boardObjectPoints(m_proj.cfg.board, 0.001));
                }
                if (m_proj.cfg.useManualIntr && m_proj.cfg.fx > 0 && m_proj.cfg.fy > 0) {
                    m_proj.intr = hc::Intrinsics();
                    m_proj.intr.K = (cv::Mat_<double>(3, 3) <<
                                     m_proj.cfg.fx, 0, m_proj.cfg.cx,
                                     0, m_proj.cfg.fy, m_proj.cfg.cy,
                                     0, 0, 1);
                    m_proj.intr.dist = (cv::Mat_<double>(5, 1) << m_proj.cfg.k1, m_proj.cfg.k2,
                                        m_proj.cfg.p1, m_proj.cfg.p2, m_proj.cfg.k3);
                    m_proj.intr.imageSize = cv::Size(imgW, imgH);
                    m_proj.intr.valid = true;
                    const bool distZero = m_proj.cfg.k1 == 0 && m_proj.cfg.k2 == 0 &&
                                          m_proj.cfg.p1 == 0 && m_proj.cfg.p2 == 0;
                    if (distZero && ips.size() >= 5 && imgW > 0) {
                        // 内参已知、畸变未知: 只估畸变(固定 K), 否则板位姿会带系统偏差
                        const double rms = hc::calibrateDistortion(ips, ops, cv::Size(imgW, imgH),
                                                                  m_proj.intr.K, m_proj.intr,
                                                                  !m_proj.cfg.estimateK3);
                        m_health->setText(tr("手动内参 + 自动估畸变, rms=%1px").arg(rms, 0, 'f', 3));
                    } else {
                        m_health->setText(tr("使用手动内参"));
                    }
                } else {
                    if (img.empty() || ips.size() < 5) {
                        QMessageBox::warning(this, tr("内参缺失"),
                                             tr("2D 模式需要先有内参(≥5 个有效站位自动标定, 或在配置页填手动内参)"));
                        return;
                    }
                    auto per = hc::calibrateIntrinsics(ips, ops, img.size(), m_proj.intr,
                                                       m_proj.cfg.board.type == hc::BoardType::Circles,
                                                       circleR, !m_proj.cfg.estimateK3);
                    if (per.empty()) {
                        QMessageBox::warning(this, tr("内参标定失败"), tr("标定输入无效(视角不足或点数不匹配)"));
                        return;
                    }
                    double mean = 0; for (double e : per) mean += e;
                    m_health->setText(tr("内参已自动标定%2, rms=%1px").arg(mean / per.size(), 0, 'f', 3)
                                          .arg(m_proj.cfg.estimateK3 ? tr("(含 k3)") : QString()));
                }
            }
            const auto objPts = hc::boardObjectPoints(m_proj.cfg.board, 0.001);
            // 交错圆点板行距比自检(只在第一个有效站做一次): 填错 = 板 Y 向尺度错, 后续全部带偏
            if (m_proj.cfg.board.type == hc::BoardType::Circles && m_proj.cfg.board.asymmetric && !ratioChecked) {
                ratioChecked = true;
                std::vector<std::vector<cv::Point2f>> ips;
                for (const auto& q : m_proj.stations)
                    if (q.detectOk && !q.excluded) ips.push_back(q.features);
                // 手动内参(K 可信): 固定 K 逐站 PnP 比 rms, 区分度极高(仿真 0.2 vs 300px)。
                // 自标定内参: 行距比错会被 fy 吸收(fy/fx 偏离 1), PnP rms 区分不了 -> 改看 fy/fx 并提示
                hc::RowRatioCheck rc;
                if (m_proj.cfg.useManualIntr)
                    rc = hc::checkAsymmetricRowRatio(ips, m_proj.cfg.board, m_proj.intr, true, m_proj.intr.imageSize);
                const double fyfx = m_proj.intr.K.at<double>(1, 1) / std::max(1e-9, m_proj.intr.K.at<double>(0, 0));
                if (!m_proj.cfg.useManualIntr && std::abs(fyfx - 1.0) > 0.05) {
                    m_obs->setText(m_obs->text() +
                        tr("⚠ 自标定内参 fy/fx = %1 (方形像素应≈1): 交错板「行距比」可能填错(标准为 0.5)\n")
                            .arg(fyfx, 0, 'f', 3));
                }
                if (rc.ok && std::abs(rc.bestRatio - m_proj.cfg.board.rowSpacingRatio) > 1e-9 &&
                    rc.currentRmsPx > 3.0 * std::max(rc.bestRmsPx, 0.05)) {
                    const auto btn = QMessageBox::question(this, tr("交错板行距比疑似填错"),
                        tr("当前「交错行距比」= %1 时重投影 rms = %2 px, 而 %3 时 rms = %4 px。\n"
                           "OpenCV 标准交错板为 0.5(行内相邻圆距 2s, 行距 s)。\n\n"
                           "是: 改为 %3 并重新求解; 否: 保持当前值继续。")
                            .arg(m_proj.cfg.board.rowSpacingRatio, 0, 'f', 3).arg(rc.currentRmsPx, 0, 'f', 2)
                            .arg(rc.bestRatio, 0, 'f', 3).arg(rc.bestRmsPx, 0, 'f', 2),
                        QMessageBox::Yes | QMessageBox::No);
                    if (btn == QMessageBox::Yes) {
                        m_proj.cfg.board.rowSpacingRatio = rc.bestRatio;
                        m_proj.intr.valid = false; // 内参若由错误板模型自标定, 一并作废重标
                        if (m_cfgChanged) m_cfgChanged();
                        QMetaObject::invokeMethod(this, "solve", Qt::QueuedConnection);
                        return;
                    }
                }
            }
            if (m_proj.cfg.board.type == hc::BoardType::Circles) {
                // 圆点板: 偏心透视校正迭代后取位姿(半径必须是圆半径, 不是直径)
                std::vector<cv::Point2f> corrected;
                if (!hc::correctCircleEccentricity(s.features, objPts, circleR,
                                                   m_proj.intr, T, corrected)) {
                    QMessageBox::warning(this, tr("失败"), tr("站位 %1 偏心校正失败").arg((int)i + 1));
                    return;
                }
                const_cast<Station&>(s).reprojErr = hc::reprojectionError(
                    corrected, objPts, m_proj.intr, T);
            } else {
                if (!hc::solveBoardPose(s.features, objPts, m_proj.intr, T)) {
                    QMessageBox::warning(this, tr("失败"), tr("站位 %1 PnP 失败").arg((int)i + 1));
                    return;
                }
                const_cast<Station&>(s).reprojErr = hc::reprojectionError(
                    s.features, objPts, m_proj.intr, T);
            }
            const_cast<Station&>(s).T_cb = T;
        } else {
            // 3D: 每站用自己的 organized 点云(不能复用上一站的采样器)
            // 宽高从同名 RGB 图拿(PLY 常不写 obj_info), 否则 organized 索引对不上像素
            int cRows = 0, cCols = 0;
            if (!s.imagePath.isEmpty()) {
                cv::Mat im = hcReadImage(s.imagePath);
                if (!im.empty()) { cRows = im.rows; cCols = im.cols; }
            }
            hc::CloudSampler sampler;
            bool cloudOk = sampler.load(s.cloudPath.toStdWString(), cRows, cCols);
            if (!cloudOk && (cRows <= 0 || cCols <= 0))
                cloudOk = sampler.load(s.cloudPath.toStdWString(), 0, 0);   // 文件自带宽高时可以没有图
            if (!cloudOk || sampler.rows() <= 1) {
                QMessageBox::warning(this, tr("失败"),
                                     tr("站位 %1 点云加载失败:\n%2\n\n"
                                        "需要 organized 点云(点数 = 图像宽×高), 且该站点要有同名 RGB 图来确定宽高。")
                                         .arg((int)i + 1)
                                         .arg(sampler.lastError().empty()
                                                  ? tr("点云不是 organized(被读成 1 行)")
                                                  : QString::fromStdString(sampler.lastError())));
                return;
            }
            std::vector<cv::Point3f> obs, model;
            auto boardPts = hc::boardObjectPoints(m_proj.cfg.board, 0.001); // 米
            const double cloudToM = m_proj.cfg.cloudUnitMm ? 0.001 : 1.0;
            for (size_t k = 0; k < s.features.size(); ++k) {
                Eigen::Vector3d p;
                if (!sampler.sample(s.features[k].x, s.features[k].y, p)) continue;
                obs.push_back(cv::Point3f((float)(p[0] * cloudToM), (float)(p[1] * cloudToM),
                                          (float)(p[2] * cloudToM)));
                model.push_back(boardPts[k]);
            }
            if (obs.size() < 6) {
                QMessageBox::warning(this, tr("失败"),
                                     tr("站位 %1 有效3D特征不足(%2/%3): 检测点落在点云空洞里, "
                                        "或点云与图像未对齐(检查相机类型是否选 3D)")
                                         .arg((int)i + 1).arg((int)obs.size()).arg((int)s.features.size()));
                return;
            }
            // refineRigid 求的是 obs->model(cam->board), 初值也必须是同一方向
            T = hc::refineRigid(obs, model, hc::umeyama(obs, model)).inv();            const_cast<Station&>(s).T_cb = T;
        }
        g2b.push_back(toCv(s.robotPose));
        t2c.push_back(T);
        valid.push_back(true);
    }
    // 有效站位筛选 + 原始站位下标映射(防止后续把求解结果对错站位)
    std::vector<int> srcIdx;
    HandEyeInput in = pickStations(g2b, t2c, valid, srcIdx);
    if (in.gripper2base.size() < 3) {
        QMessageBox::warning(this, tr("站位不足"), tr("有效站位(检测OK+有位姿)不足 3 个"));
        return;
    }

    // 2.0 点序自检: 对称板(棋盘格/对称圆点板)若被检出成另一种编号(平面内 90/180/270 度, 或上下/左右镜像),
    //     板位姿照样拟合得很好(重投影正常), 但整站被绕到板系另一个朝向 -> 手眼静默整体偏一个固定角。
    //     判据不依赖手眼解: AX=XB 要求 angle(G_i^-1 G_j) == angle(C_i C_j^-1)。
    //     检出即就地纠正(候选见 hc::boardSymmetries), 并把纠正后的板位姿写回工程站位(第5步平差直接用 T_cb)
    {
        const auto syms = hc::boardSymmetries(m_proj.cfg.board, 0.001);
        if (!syms.empty()) {
            std::vector<cv::Matx44d> cands;
            cands.reserve(syms.size());
            for (const auto& sy : syms) cands.push_back(sy.T);
            const auto ofr = fixBoardOrderFlips(in, m_proj.cfg.mode == CalibMode::EyeInHand, cands);
            if (ofr.ok && !ofr.flipped.empty()) {
                QStringList items;
                double costBefore = 0, costAfter = 0;
                for (int k : ofr.flipped) {
                    const int si = (k >= 0 && k < (int)srcIdx.size()) ? srcIdx[k] : k;
                    const int ci = (k >= 0 && k < (int)ofr.appliedCand.size()) ? ofr.appliedCand[k] : -1;
                    const QString what = (ci >= 0 && ci < (int)syms.size())
                                             ? QString::fromStdString(syms[ci].label)
                                             : tr("点序与多数站不同");
                    if (si >= 0 && si < (int)m_proj.stations.size()) {
                        m_proj.stations[si].T_cb = in.target2cam[k];
                        if (si < (int)t2c.size()) t2c[si] = in.target2cam[k];
                    }
                    items << tr("站%1(%2)").arg(si + 1).arg(what);
                    if (k >= 0 && k < (int)ofr.costBeforeDeg.size() && ofr.costBeforeDeg[k] > costBefore)
                        costBefore = ofr.costBeforeDeg[k];
                }
                for (double v : ofr.costAfterDeg)
                    if (v > costAfter) costAfter = v;
                m_obs->setText(m_obs->text() +
                    tr("⚠ 点序自检: %1 的检出点序与模型差一次板内变换, 已自动纠正(转角不一致度 %2°→%3°)。"
                       "不纠正会让手眼整体偏一个固定角。\n")
                        .arg(items.join(", ")).arg(costBefore, 0, 'f', 1).arg(costAfter, 0, 'f', 1));
            }
        }
    }

    // 2. 可观测性
    const auto obs = checkObservability(in);
    QString obsText = tr("可观测性: 覆盖 %1deg, 条件数 %2 — %3")
                          .arg(obs.rotCoverageDeg, 0, 'f', 1).arg(obs.cond, 0, 'f', 1)
                          .arg(QString::fromStdString(obs.advice));
    // 2.1 单轴(SCARA/xyzrz)联动: 数据为单轴但配置是 6DOF 时, 通用 AX=XB 的沿轴平移与绕轴安装角不可观,
    //     结果"看着收敛"但实际是噪声 -> 主动提示切换单轴模式, 并用数据估计的回转轴预填
    if (obs.singleAxis && !m_proj.cfg.singleAxis && !m_proj.cfg.lockRotation) {
        const Eigen::Vector3d ax = obs.dominantAxis;
        const auto btn = QMessageBox::question(this, tr("检测到单轴机构"),
            tr("所有站位的旋转轴近似平行(典型 4 轴 SCARA / xyzrz), 通用 6 自由度手眼在该构型下不可解:\n"
               "沿回转轴的平移、绕轴安装角都不可观, 结果会是噪声。\n\n"
               "数据估计的回转轴(法兰系): (%1, %2, %3)\n\n"
               "是: 切换到单轴模式并用该轴求解(沿轴平移取配置页「不可观平移先验」);\n"
               "否: 仍按 6 自由度求解(不推荐)。")
                .arg(ax.x(), 0, 'f', 4).arg(ax.y(), 0, 'f', 4).arg(ax.z(), 0, 'f', 4),
            QMessageBox::Yes | QMessageBox::No);
        if (btn == QMessageBox::Yes) {
            m_proj.cfg.singleAxis = true;
            for (int k = 0; k < 3; ++k) m_proj.cfg.axisDir[k] = ax[k];
            if (m_cfgChanged) m_cfgChanged(); // 回填配置页 UI, 否则下次同步会把旧值写回
            obsText += tr("\n→ 已自动切换为单轴模式, 回转轴取数据估计值");
        }
    }
    if (!obs.ok && !obs.singleAxis && !m_proj.cfg.lockRotation && !m_proj.cfg.singleAxis) {
        obsText += tr("\n⚠ 旋转轴退化: 该构型下手眼旋转不可观, 建议在第2步勾选「锁定相机安装旋转, 只解平移」(4 轴 SCARA 等)");
    }
    m_obs->setText(m_obs->text().isEmpty() ? obsText : m_obs->text() + "\n" + obsText);

    // 2.5 位姿-图像错位自检(现场最常见人为错误; 错位时静默出错不报错)
    const auto align = checkPoseAlignment(in, m_proj.cfg.mode == CalibMode::EyeInHand,
                                          m_proj.cfg.useAllPairs);
    if (align.suspicious()) {
        QStringList rmsTxt;
        for (int d = -2; d <= 2; ++d) {
            const double v = align.rmsByDelta[d + 2];
            rmsTxt << tr("错位%1: %2mm").arg(d > 0 ? "+" : "").arg(d)
                      .arg(v < 0 ? tr("不可行") : QString::number(v, 'f', 2));
        }
        const auto btn = QMessageBox::question(this, tr("⚠ 疑似位姿-图像错位"),
            tr("检测到机器人位姿与站位疑似整体错开 %1 站:\n"
               "按当前配对平移残差 rms = %2mm, 整体%3 %4 站后 = %5mm。\n\n"
               "%6\n\n"
               "请回第3步检查「每站拍摄+记录位姿」是否成对出现(是否少拍/多拍/顺序颠倒)。\n"
               "是: 仍按当前配对继续求解; 否: 停止, 回数据页修正。")
                .arg(align.bestDelta)
                .arg(align.baseRms, 0, 'f', 2)
                .arg(align.bestDelta > 0 ? tr("前移") : tr("后移"))
                .arg(std::abs(align.bestDelta))
                .arg(align.bestRms, 0, 'f', 2)
                .arg(rmsTxt.join("  |  ")),
            QMessageBox::Yes | QMessageBox::No);
        if (btn != QMessageBox::Yes)
            return;
    }

    // 3. 求解
    const bool eyeInHand = (m_proj.cfg.mode == CalibMode::EyeInHand);
    if (m_proj.cfg.singleAxis) {
        // 单轴模式(桁架/4 轴): 只解绕轴角 + 3 平移; 安装旋转由纯平移站位解出。
        // 单位: hccore 内部 m, 界面/工程 mm -> 先验 ×0.001, 结果 ×1000 显示。
        Eigen::Vector3d axis(m_proj.cfg.axisDir[0], m_proj.cfg.axisDir[1], m_proj.cfg.axisDir[2]);
        if (!(axis.norm() > 1e-9)) {
            QMessageBox::warning(this, tr("求解失败"), tr("回转轴方向为零向量, 请在配置页填写轴方向。"));
            return;
        }
        const Eigen::Vector3d priorT(m_proj.cfg.mountPriorTMm[0] * 0.001,
                                     m_proj.cfg.mountPriorTMm[1] * 0.001,
                                     m_proj.cfg.mountPriorTMm[2] * 0.001);
        const auto sr = solveSingleAxis(in, eyeInHand, axis, priorT, m_proj.cfg.useAllPairs);
        if (!sr.ok) {
            QMessageBox::warning(this, tr("求解失败"), QString::fromStdString(sr.error));
            return;
        }
        Eigen::Matrix4d T;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) T(r, c) = sr.T(r, c);
        m_proj.handEye = T;
        m_proj.solved = true;
        // 逐站误差表与 6DOF 同口径(每站偏离均值), 便于横向对比两种解
        m_resModel->setRowCount(0);
        for (int i = 0; i < (int)sr.stationTransMm.size(); ++i) {
            const int row = m_resModel->rowCount();
            m_resModel->insertRow(row);
            m_resModel->setItem(row, 0, new QStandardItem(QString::number(i + 1)));
            m_resModel->setItem(row, 1, new QStandardItem(QString::number(sr.stationRotDeg[i], 'f', 4)));
            m_resModel->setItem(row, 2, new QStandardItem(QString::number(sr.stationTransMm[i], 'f', 3)));
        }
        m_health->setText(tr("单轴模式: 绕轴角 %1° | 逐站 rms: 旋转 %2deg, 平移 %3mm | "
                             "留一法不确定度: 旋转 %4deg, 平移 %5mm | 纯平移对 %6")
                              .arg(sr.axisAngleDeg, 0, 'f', 4)
                              .arg(sr.rmsRotDeg, 0, 'f', 4).arg(sr.rmsTransMm, 0, 'f', 3)
                              .arg(sr.looRotDeg, 0, 'f', 4).arg(sr.looTransMm, 0, 'f', 3)
                              .arg(sr.nTranslationPairs));
        const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
        Eigen::Matrix4d Td = m_proj.handEye;
        for (int r = 0; r < 3; ++r) Td(r, 3) *= k;
        m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(Td, 6)));
        return;
    }
    if (m_proj.cfg.lockRotation) {
        // 少轴/平面模式: 锁定安装旋转, 只解平移(不可观分量取先验)
        cv::Matx33d Rf;
        const Eigen::Matrix3d Rm = hc::rpyToRotation(m_proj.cfg.mountRpyDeg[0] * M_PI / 180,
                                                    m_proj.cfg.mountRpyDeg[1] * M_PI / 180,
                                                    m_proj.cfg.mountRpyDeg[2] * M_PI / 180,
                                                    hc::EulerOrder::XYZ, hc::AxisFrame::Extrinsic);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rf(r, c) = Rm(r, c);
        const Eigen::Vector3d priorT(m_proj.cfg.mountPriorTMm[0] * 0.001,
                                     m_proj.cfg.mountPriorTMm[1] * 0.001,
                                     m_proj.cfg.mountPriorTMm[2] * 0.001);
        const auto fr = solveTranslationWithFixedRotation(in, eyeInHand, Rf, m_proj.cfg.useAllPairs, priorT);
        if (!fr.ok) {
            QMessageBox::warning(this, tr("求解失败"), QString::fromStdString(fr.error));
            return;
        }
        Eigen::Matrix4d T;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) T(r, c) = fr.T(r, c);
        m_proj.handEye = T;
        m_proj.solved = true;
        QString extra;
        if (fr.rank < 3) {
            extra = tr(" | 平移方程秩 %1/3: 沿旋转轴的平移分量不可观, 已取先验值").arg(fr.rank);
            for (const auto& u : fr.unobservableDirs)
                extra += tr(" [方向 (%1,%2,%3)]").arg(u[0], 0, 'f', 2).arg(u[1], 0, 'f', 2).arg(u[2], 0, 'f', 2);
        }
        m_health->setText(tr("锁定旋转模式: 平移残差 rms %1mm (%2 对运动约束)%3")
                              .arg(fr.rmsTransMm, 0, 'f', 3).arg(fr.nPairs).arg(extra));
        const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
        Eigen::Matrix4d Td = m_proj.handEye;
        for (int r = 0; r < 3; ++r) Td(r, 3) *= k;
        m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(Td, 6)));
        m_resModel->setRowCount(0);
        return;
    }
    const auto rep = solveHandEye(in, eyeInHand, m_proj.cfg.useAllPairs);
    if (!rep.ok) {
        QMessageBox::warning(this, tr("求解失败"), QString::fromStdString(rep.error));
        return;
    }
    // 第4步默认附带鲁棒平差(Cauchy 核): 一个坏站不再污染最终解与三解一致性指标;
    // 结果与残差表都来自平差后的解(与第5步同一套残差定义, 第4/5步自洽)。
    // 配置页可关掉「求解后自动鲁棒平差」, 此时第4步给纯闭式解, 第5步再平差。
    const auto rf = hc::refineHandEye(in, eyeInHand, rep.T, 0.0, m_proj.cfg.useAllPairs);
    const bool refinedHere = rf.ok && m_proj.cfg.autoRefine;
    const cv::Matx44d& Tfinal = refinedHere ? rf.T : rep.T;
    const std::vector<double>& pairRot = refinedHere ? rf.rotDeg : rep.pairRotDeg;
    const std::vector<double>& pairTr = refinedHere ? rf.transMm : rep.pairTransMm;
    const std::vector<int>& pairI = refinedHere ? rf.pairI : rep.pairI;
    const std::vector<int>& pairJ = refinedHere ? rf.pairJ : rep.pairJ;
    m_proj.handEye = toEig(Tfinal);
    m_proj.solved = true;

    QString health = tr("三解一致性: 旋转差 %1deg, 平移差 %2mm | 残差 rms: 旋转 %3deg, 平移 %4mm%5")
                         .arg(rep.spreadRotDeg, 0, 'f', 4).arg(rep.spreadTransMm, 0, 'f', 3)
                         .arg(refinedHere ? rf.rmsRotDeg : rep.rmsRotDeg, 0, 'f', 4)
                         .arg(refinedHere ? rf.rmsTransMm : rep.rmsTransMm, 0, 'f', 3)
                         .arg(refinedHere ? tr("鲁棒") : QString());
    // 闭式解与平差解的差异: 平差只优化 AX=XB 自洽度, 会让 X 小幅移动(实测常见 0.1~0.6deg / 0.5~5mm)
    if (rf.ok) {
        cv::Matx44d d = rf.T.inv() * rep.T;
        const double tr2 = d(0, 0) + d(1, 1) + d(2, 2);
        health += tr(" | 平差改动: 旋转 %1deg, 平移 %2mm")
                      .arg(std::acos(std::max(-1.0, std::min(1.0, (tr2 - 1) / 2))) * 180.0 / CV_PI, 0, 'f', 4)
                      .arg(std::sqrt(d(0, 3) * d(0, 3) + d(1, 3) * d(1, 3) + d(2, 3) * d(2, 3)) * 1000.0, 0, 'f', 3);
    }
    // 不确定度(M4): 留一交叉验证经验 1σ(95% 区间 = ±2.795σ),    // 比 J^T J 解析式诚实(后者在全连接对相关残差下低估数百倍)
    if (refinedHere) {
        double looT = -1, looR = -1;
        hc::looEstimateSigma(in, eyeInHand, m_proj.cfg.useAllPairs, looT, looR);
        if (looT > 0 && looR > 0)
            health += tr("\n不确定度(LOO, 95%%): 旋转 ±%1deg, 平移 ±%2mm")
                          .arg(2.795 * looR, 0, 'f', 4).arg(2.795 * looT, 0, 'f', 3);
    }
    // 逐站误差(与原标定软件"数据误差"同口径): 见 hc::stationErrors
    {
        const auto se = stationErrors(in, eyeInHand, Tfinal);
        if (se.ok)
            health += tr("\n逐站误差(可与其它标定软件直接比): 平移 均值 %1mm 最大 %2mm, 旋转 均值 %3deg 最大 %4deg")
                          .arg(se.meanTransMm, 0, 'f', 3).arg(se.maxTransMm, 0, 'f', 3)
                          .arg(se.meanRotDeg, 0, 'f', 4).arg(se.maxRotDeg, 0, 'f', 4);
    }
m_health->setText(health);

    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(T, 6)));

    m_resModel->setRowCount((int)pairRot.size());
    for (int i = 0; i < (int)pairRot.size(); ++i) {
        // 站位对用求解器给出的真实对(pairI/pairJ), 并经 srcIdx 还原成工程站位号
        const int ai = pairI[i], bi = pairJ[i];
        const int sa = (ai >= 0 && ai < (int)srcIdx.size()) ? srcIdx[ai] + 1 : ai + 1;
        const int sb = (bi >= 0 && bi < (int)srcIdx.size()) ? srcIdx[bi] + 1 : bi + 1;
        m_resModel->setItem(i, 0, new QStandardItem(QString("%1-%2").arg(sa).arg(sb)));
        m_resModel->setItem(i, 1, new QStandardItem(QString::number(pairRot[i], 'f', 4)));
        m_resModel->setItem(i, 2, new QStandardItem(QString::number(pairTr[i], 'f', 3)));
        const double ea = (sa - 1 >= 0 && sa - 1 < (int)st.size()) ? st[sa - 1].reprojErr : 0;
        const double eb = (sb - 1 >= 0 && sb - 1 < (int)st.size()) ? st[sb - 1].reprojErr : 0;
        m_resModel->setItem(i, 3, new QStandardItem(QString::number(std::max(ea, eb), 'f', 3)));
    }
}
