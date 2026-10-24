#include "RefinePage.h"
#include "ProjectData.h"
#include "core/HandEyeRefiner.h"
#include "core/PoseConvert.h"
#include <QPushButton>
#include <QLabel>
#include <QTableWidget>
#include <QPlainTextEdit>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMessageBox>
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
    m_refineBtn = new QPushButton(tr("平差与粗差剔除"));
    m_refineBtn->setObjectName("navNext");
    m_summary = new QLabel(tr("未平差"));
    top->addWidget(m_refineBtn);
    top->addWidget(m_summary, 1);
    root->addLayout(top);

    m_resTable = new QTableWidget(0, 5);
    m_resTable->setHorizontalHeaderLabels({ tr("增量对"), tr("旋转残差(deg)"), tr("平移残差(mm)"), tr("权重"), tr("状态") });
    m_resTable->horizontalHeader()->setStretchLastSection(true);

    m_matrix = new QPlainTextEdit;
    m_matrix->setReadOnly(true);
    m_matrix->setMaximumHeight(130);
    m_matrix->setPlaceholderText(tr("平差后手眼矩阵"));

    root->addWidget(m_resTable, 1);
    root->addWidget(m_matrix);
    connect(m_refineBtn, &QPushButton::clicked, this, &RefinePage::refine);
}

void RefinePage::refresh()
{
    m_summary->setText(tr("未平差"));
    m_resTable->setRowCount(0);
    m_matrix->clear();
}

void RefinePage::refine()
{
    if (!m_proj.solved) {
        QMessageBox::warning(this, tr("提示"), tr("请先在第4步完成求解"));
        return;
    }
    HandEyeInput in;
    for (const auto& s : m_proj.stations) {
        if (!s.detectOk || !s.hasPose) continue;
        in.gripper2base.push_back(toC(s.robotPose));
        in.target2cam.push_back(s.T_cb);
    }
    if (in.gripper2base.size() < 3) {
        QMessageBox::warning(this, tr("站位不足"), tr("有效站位不足 3 个"));
        return;
    }
    const bool eyeInHand = (m_proj.cfg.mode == CalibMode::EyeInHand);
    const auto rej = hc::rejectOutliers(in, eyeInHand, toC(m_proj.handEye), 0.0, 0.0);
    if (!rej.final.ok && !rej.outlierIdx.empty()) {
        QMessageBox::warning(this, tr("平差失败"), tr("剔除后站位不足, 结果不可信"));
        return;
    }
    const auto& rep = rej.final.ok ? rej.final : hc::RefineReport();
    m_proj.handEye = toE(rep.T);
    m_proj.refined = true;
    // 把被剔除的站位从工程数据中真正移除(下次平差/求解不再使用), 保留原始数据的做法是重开工程
    if (!rej.outlierIdx.empty()) {
        std::vector<bool> drop(m_proj.stations.size(), false);
        for (int v : rej.outlierIdx) drop[v] = true;
        std::vector<Station> kept;
        for (size_t i = 0; i < m_proj.stations.size(); ++i)
            if (!drop[i]) kept.push_back(m_proj.stations[i]);
        m_proj.stations = std::move(kept);
    }

    m_summary->setText(tr("平差完成: 剔除 %1 个粗差站位, 残差 rms = 旋转 %2° / 平移 %3mm (迭代 %4 次)")
                           .arg((int)rej.outlierIdx.size())
                           .arg(rep.rmsRotDeg, 0, 'f', 4)
                           .arg(rep.rmsTransMm, 0, 'f', 3)
                           .arg(rep.nIter));
    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(T, 6)));

    m_resTable->setRowCount((int)rep.rotDeg.size());
    for (int i = 0; i < (int)rep.rotDeg.size(); ++i) {
        m_resTable->setItem(i, 0, new QTableWidgetItem(QString("%1-%2").arg(i + 1).arg(i + 2)));
        m_resTable->setItem(i, 1, new QTableWidgetItem(QString::number(rep.rotDeg[i], 'f', 4)));
        m_resTable->setItem(i, 2, new QTableWidgetItem(QString::number(rep.transMm[i], 'f', 3)));
        m_resTable->setItem(i, 3, new QTableWidgetItem(QString::number(rep.weight[i], 'f', 3)));
        QTableWidgetItem* it = new QTableWidgetItem(rep.outlier[i] ? tr("粗差") : tr("正常"));
        it->setForeground(rep.outlier[i] ? QBrush(QColor(220, 60, 60)) : QBrush(QColor(60, 180, 60)));
        m_resTable->setItem(i, 4, it);
    }
}
