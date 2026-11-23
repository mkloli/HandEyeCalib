#define _USE_MATH_DEFINES
#include "RefinePage.h"
#include "ProjectData.h"
#include <hccore/HandEyeRefiner.h>
#include <hccore/JointBA.h>
#include <hccore/BoardDetector.h>
#include <hccore/PoseConvert.h>
#include <cmath>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMessageBox>
#include <QStringList>
#include <QApplication>
#include <vector>

static Eigen::Matrix4d toE(const cv::Matx44d& m)
{
    Eigen::Matrix4d e;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) e(r, c) = m(r, c);
    return e;
}
static cv::Matx44d toC(const Eigen::Matrix4d& e)
{
    cv::Matx44d m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) m(r, c) = e(r, c);
    return m;
}

RefinePage::RefinePage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QVBoxLayout(this);
    auto* top = new QHBoxLayout;
    m_refineBtn = new ElaPushButton(tr("平差与粗差剔除"));
    m_refineBtn->setObjectName("navNext");
    m_summary = new ElaText(tr("未平差"));
    m_summary->setTextStyle(ElaTextType::Body);
    top->addWidget(m_refineBtn);
    top->addWidget(m_summary, 1);
    root->addLayout(top);

    // 可选: 联合光束法平差(手眼+内参+各站板位姿联合优化)
    auto* baRow = new QHBoxLayout;
    m_baBtn = new ElaPushButton(tr("联合光束法平差(可选)"));
    m_baBtn->setToolTip(tr("手眼 + 内参 + 各站板位姿联合优化重投影误差\n适用于内参可能不准或追求极限精度的场景\n(2D 模式; 3D 模式无内参环节, 收益小)"));
    m_baIntrChk = new ElaCheckBox(tr("同时优化内参"));
    m_baIntrChk->setChecked(true);
    m_baIntrChk->setToolTip(tr("站位 ≥10 时建议勾选; 站位少时内参病态, 自动强制关闭"));
    m_baSummary = new ElaText;
    m_baSummary->setIsWrapAnywhere(true);
    m_baSummary->setTextStyle(ElaTextType::Caption);
    baRow->addWidget(m_baBtn);
    baRow->addWidget(m_baIntrChk);
    baRow->addWidget(m_baSummary, 1);
    root->addLayout(baRow);

    m_resModel = new QStandardItemModel(0, 5, this);
    m_resModel->setHorizontalHeaderLabels({ tr("增量对"), tr("旋转残差(deg)"), tr("平移残差(mm)"), tr("权重"), tr("状态") });
    m_resTable = new ElaTableView;
    m_resTable->setModel(m_resModel);
    m_resTable->horizontalHeader()->setStretchLastSection(true);
    m_resTable->verticalHeader()->setVisible(false);
    m_resTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_resTable->setSelectionBehavior(QAbstractItemView::SelectRows);

    m_matrix = new ElaPlainTextEdit;
    m_matrix->setReadOnly(true);
    m_matrix->setMaximumHeight(130);
    m_matrix->setPlaceholderText(tr("平差后手眼矩阵"));

    root->addWidget(m_resTable, 1);
    root->addWidget(m_matrix);
    connect(m_refineBtn, &ElaPushButton::clicked, this, &RefinePage::refine);
    connect(m_baBtn, &ElaPushButton::clicked, this, &RefinePage::jointRefine);
}

void RefinePage::refresh()
{
    m_summary->setText(tr("未平差"));
    m_baSummary->clear();
    m_resModel->setRowCount(0);
    m_matrix->clear();
}

void RefinePage::jointRefine()
{
    if (m_syncCfg) m_syncCfg();
    if (!m_proj.solved) {
        QMessageBox::warning(this, tr("提示"), tr("请先在第4步完成求解"));
        return;
    }
    if (m_proj.cfg.camType != CameraType::Cam2D) {
        QMessageBox::information(this, tr("提示"), tr("3D 结构光路径无内参环节, 联合 BA 收益小, 不建议使用"));
        return;
    }
    // 少轴机构: 不可观分量必须在 BA 里锁定, 否则会被噪声/正则驱动成任意值。
    // 锁定旋转 -> 手眼旋转保持工程里的安装旋转(RPY); 单轴 / 锁定旋转 -> 沿回转轴的平移取先验。
    hc::JointBaOptions baOpt;
    baOpt.optimizeIntr = m_baIntrChk->isChecked();
    baOpt.cauchyParam = 0.0;
    if (m_proj.cfg.lockRotation) baOpt.lockHandEyeRotation = true;
    if (m_proj.cfg.singleAxis || m_proj.cfg.lockRotation) {
        const Eigen::Vector3d ax(m_proj.cfg.axisDir[0], m_proj.cfg.axisDir[1], m_proj.cfg.axisDir[2]);
        if (ax.norm() > 1e-9) baOpt.lockedTransDirs = { ax.normalized() };
    }
    // 收集数据(跳过被剔除站位)
    std::vector<cv::Matx44d> g2b;
    std::vector<std::vector<cv::Point2f>> imgPts;
    for (const auto& s : m_proj.stations) {
        if (!s.detectOk || !s.hasPose || s.excluded) continue;
        g2b.push_back(toC(s.robotPose));
        imgPts.push_back(s.features);
    }
    if (g2b.size() < 5) {
        QMessageBox::warning(this, tr("站位不足"), tr("联合 BA 建议至少 5 个有效站位"));
        return;
    }
    const auto objPts = hc::boardObjectPoints(m_proj.cfg.board, 0.001);
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const auto ba = hc::jointBundleAdjust(m_proj.intr, toC(m_proj.handEye), g2b, imgPts, objPts,
                                          m_proj.cfg.mode == CalibMode::EyeInHand, baOpt);
    QApplication::restoreOverrideCursor();
    if (!ba.ok) {
        QMessageBox::warning(this, tr("联合 BA 失败"), QString::fromStdString(ba.error));
        return;
    }
    m_proj.handEye = toE(ba.handEye);
    m_proj.refined = true;
    if (m_baIntrChk->isChecked()) {
        // 内参被优化, 更新工程内参供后续使用
        m_proj.intr.K = ba.K.clone();
        m_proj.intr.dist = ba.dist.clone();
    }
    // rms 是普通最小二乘口径, 优化目标是 Cauchy cost(且板位姿是自由量), 直接算"降 X%"会出负数
    const double dRmsPct = ba.rmsBefore > 1e-9 ? (ba.rmsBefore - ba.rmsAfter) / ba.rmsBefore * 100.0 : 0.0;
    const QString rmsPct = (dRmsPct >= 0 ? QStringLiteral("+") : "") + QString::number(dRmsPct, 'f', 1) + "%";
    QString lockTxt;
    if (ba.handEyeRotLocked || ba.nLockedTransDirs > 0) {
        QStringList locks;
        if (ba.handEyeRotLocked) locks << tr("旋转锁定(取安装 RPY)");
        if (ba.nLockedTransDirs > 0) locks << tr("%1 个平移方向锁定(取先验)").arg(ba.nLockedTransDirs);
        lockTxt = tr(" | 手眼: ") + locks.join(tr(", "));
    }
    m_baSummary->setText(tr("联合 BA 完成: 重投影 rms %1 -> %2 px (%3%4), 迭代 %5 次%6\n机器人位姿修正: 平移 rms %7mm (最大 %8mm), 旋转最大 %9deg")
                              .arg(ba.rmsBefore, 0, 'f', 3).arg(ba.rmsAfter, 0, 'f', 3)
                              .arg(rmsPct)
                              .arg(dRmsPct < 0 ? QString() : tr(", rms 为最小二乘口径, 优化目标是 Cauchy cost"))
                              .arg(ba.nIter)
                              .arg(m_baIntrChk->isChecked() ? tr(", 内参已同步更新") : QString())
                              .arg(ba.dGrmsTransMm, 0, 'f', 3)
                              .arg(ba.dGmaxTransMm, 0, 'f', 3)
                              .arg(ba.dGmaxRotDeg, 0, 'f', 4)
                          + tr(" | 参数 %1 个").arg(ba.nParam)
                          + tr(", 耗时 %1 s").arg(ba.timeMs / 1000.0, 0, 'f', 2) + lockTxt);
    // 逐站误差(BA 后用新 X 与工程里的板位姿算, 与原标定软件"数据误差"同口径)
    {
        HandEyeInput seIn;
        for (const auto& s : m_proj.stations) {
            if (!s.detectOk || !s.hasPose || s.excluded) continue;
            seIn.gripper2base.push_back(toC(s.robotPose));
            seIn.target2cam.push_back(s.T_cb);
        }
        const auto se = stationErrors(seIn, m_proj.cfg.mode == CalibMode::EyeInHand, toC(m_proj.handEye));
        if (se.ok)
            m_baSummary->setText(m_baSummary->text() +
                tr("\n逐站误差(可与其它标定软件直接比): 平移 均值 %1mm 最大 %2mm, 旋转 均值 %3deg 最大 %4deg")
                    .arg(se.meanTransMm, 0, 'f', 3).arg(se.maxTransMm, 0, 'f', 3)
                    .arg(se.meanRotDeg, 0, 'f', 4).arg(se.maxRotDeg, 0, 'f', 4));
    }
// 刷新矩阵显示
    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(T, 6)));
}

void RefinePage::refine()
{
    if (m_syncCfg) m_syncCfg();
    if (!m_proj.solved) {
        QMessageBox::warning(this, tr("提示"), tr("请先在第4步完成求解"));
        return;
    }
    // 有效站位筛选 + 原始站位下标映射(剔除结果要还原到工程站位, 否则会删错站)
    std::vector<cv::Matx44d> g2b, t2c;
    std::vector<bool> valid;
    for (const auto& s : m_proj.stations) {
        g2b.push_back(toC(s.robotPose));
        t2c.push_back(s.T_cb);
        valid.push_back(s.detectOk && s.hasPose && !s.excluded);
    }
    std::vector<int> srcIdx;
    HandEyeInput in = pickStations(g2b, t2c, valid, srcIdx);
    if (in.gripper2base.size() < 3) {
        QMessageBox::warning(this, tr("站位不足"), tr("有效站位不足 3 个"));
        return;
    }
    const bool eyeInHand = (m_proj.cfg.mode == CalibMode::EyeInHand);

    // 锁定旋转模式(4轴 SCARA 等): 不能走全 6DOF 平差, 否则不可观分量被
    // 优化器拉成垃圾值并覆盖第4步的好结果 -- 只做平移残差的站位级粗差剔除
    hc::OutlierResult rej;
    if (m_proj.cfg.lockRotation) {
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
        rej = hc::rejectOutliersFixedRotation(in, eyeInHand, Rf, priorT, 0.0, m_proj.cfg.useAllPairs);
    } else {
        rej = hc::rejectOutliers(in, eyeInHand, toC(m_proj.handEye), 0.0, 0.0, m_proj.cfg.useAllPairs);
    }
    if (!rej.final.ok && !rej.outlierIdx.empty()) {
        QMessageBox::warning(this, tr("平差失败"), tr("剔除后站位不足, 结果不可信"));
        return;
    }
    const auto& rep = rej.final;
    m_proj.handEye = toE(rep.T);
    m_proj.refined = true;
    // M2 非破坏性剔除: 标记 excluded 而非删除, 原始数据保留在工程里, 可在数据页恢复
    // rej.outlierIdx 是"筛选后"列表的下标 → 必须经 srcIdx 还原成工程站位下标, 否则会标错站
    if (!rej.outlierIdx.empty()) {
        for (int v : rej.outlierIdx) {
            const int orig = (v >= 0 && v < (int)srcIdx.size()) ? srcIdx[v] : v;
            if (orig >= 0 && orig < (int)m_proj.stations.size())
                m_proj.stations[orig].excluded = true;
        }
    }

    m_summary->setText(tr("平差完成: 剔除 %1 个粗差站位, 残差 rms = 旋转 %2° / 平移 %3mm (迭代 %4 次)")
                           .arg((int)rej.outlierIdx.size())
                           .arg(rep.rmsRotDeg, 0, 'f', 4)
                           .arg(rep.rmsTransMm, 0, 'f', 3)
                           .arg(rep.nIter)
                           + (m_proj.cfg.lockRotation ? tr(" | 锁定旋转模式(平移残差)")
                              : m_proj.cfg.singleAxis ? tr(" | 单轴模式(旋转固定为第4步解, 平移残差)") : QString()));
    // 逐站误差: 与原标定软件"数据误差"同口径, 平差后即可读
    {
        const auto se = stationErrors(in, eyeInHand, toC(m_proj.handEye));
        if (se.ok)
            m_summary->setText(m_summary->text() +
                tr("\n逐站误差(可与其它标定软件直接比): 平移 均值 %1mm 最大 %2mm, 旋转 均值 %3deg 最大 %4deg")
                    .arg(se.meanTransMm, 0, 'f', 3).arg(se.maxTransMm, 0, 'f', 3)
                    .arg(se.meanRotDeg, 0, 'f', 4).arg(se.maxRotDeg, 0, 'f', 4));
    }
    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(T, 6)));

    m_resModel->setRowCount((int)rep.rotDeg.size());
    for (int i = 0; i < (int)rep.rotDeg.size(); ++i) {
        // 真实增量对: rep.pairI/pairJ 是 final 子集下标 → finalSrcIdx → 筛选后下标 → 工程站位号
        int sa = i + 1, sb = i + 2;
        if (i < (int)rep.pairI.size() && i < (int)rep.pairJ.size()) {
            const int ai = rep.pairI[i], bi = rep.pairJ[i];
            const int fa = (ai >= 0 && ai < (int)rej.finalSrcIdx.size()) ? rej.finalSrcIdx[ai] : ai;
            const int fb = (bi >= 0 && bi < (int)rej.finalSrcIdx.size()) ? rej.finalSrcIdx[bi] : bi;
            sa = (fa >= 0 && fa < (int)srcIdx.size()) ? srcIdx[fa] + 1 : fa + 1;
            sb = (fb >= 0 && fb < (int)srcIdx.size()) ? srcIdx[fb] + 1 : fb + 1;
        }
        m_resModel->setItem(i, 0, new QStandardItem(QString("%1-%2").arg(sa).arg(sb)));
        m_resModel->setItem(i, 1, new QStandardItem(QString::number(rep.rotDeg[i], 'f', 4)));
        m_resModel->setItem(i, 2, new QStandardItem(QString::number(rep.transMm[i], 'f', 3)));
        m_resModel->setItem(i, 3, new QStandardItem(QString::number(rep.weight[i], 'f', 3)));
        QStandardItem* it = new QStandardItem(rep.outlier[i] ? tr("粗差") : tr("正常"));
        it->setForeground(rep.outlier[i] ? QBrush(QColor(220, 60, 60)) : QBrush(QColor(60, 180, 60)));
        m_resModel->setItem(i, 4, it);
    }
}
