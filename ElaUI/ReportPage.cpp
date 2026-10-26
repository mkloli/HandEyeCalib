#define _USE_MATH_DEFINES
#include "ReportPage.h"
#include "ProjectData.h"
#include "ProjectIO.h"
#include <hccore/PoseConvert.h>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QFileDialog>
#include <QMessageBox>
#include <QApplication>
#include <QClipboard>
#include <QShowEvent>
#include <cmath>

ReportPage::ReportPage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QVBoxLayout(this);
    auto* btns = new QHBoxLayout;
    auto* bHtml = new ElaPushButton(tr("导出 HTML 报告"));
    auto* bCsv = new ElaPushButton(tr("导出 CSV"));
    auto* bCopy = new ElaPushButton(tr("复制矩阵"));
    btns->addWidget(bHtml);
    btns->addWidget(bCsv);
    btns->addWidget(bCopy);
    btns->addStretch();
    root->addLayout(btns);
    m_text = new ElaPlainTextEdit;
    m_text->setReadOnly(true);
    root->addWidget(m_text, 1);
    connect(bHtml, &ElaPushButton::clicked, this, &ReportPage::exportHtml);
    connect(bCsv, &ElaPushButton::clicked, this, &ReportPage::exportCsv);
    connect(bCopy, &ElaPushButton::clicked, this, &ReportPage::copyMatrix);
}

void ReportPage::showEvent(QShowEvent* e)
{
    QWidget::showEvent(e);
    refresh();
}

void ReportPage::refresh()
{
    if (!m_proj.solved) {
        m_text->setPlainText(tr("尚未求解手眼"));
        return;
    }
    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    const QString unit = m_proj.cfg.lengthUnitMm ? "mm" : "m";
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    const auto q = hc::matrixToQuat(m_proj.handEye);
    const auto rpy = hc::rotationToRpy(m_proj.handEye.block<3, 3>(0, 0), hc::EulerOrder::XYZ, hc::AxisFrame::Extrinsic);
    QString s;
    s += tr("手眼矩阵 (%1):\n").arg(unit);
    s += QString::fromStdString(hc::matrixToString(T, 6));
    s += tr("\nRPY XYZ (deg): %1, %2, %3\n")
             .arg(rpy[0] * 180 / M_PI, 0, 'f', 4).arg(rpy[1] * 180 / M_PI, 0, 'f', 4).arg(rpy[2] * 180 / M_PI, 0, 'f', 4);
    s += tr("四元数 (w,x,y,z): %1, %2, %3, %4\n")
             .arg(q.w(), 0, 'f', 6).arg(q.x(), 0, 'f', 6).arg(q.y(), 0, 'f', 6).arg(q.z(), 0, 'f', 6);
    m_text->setPlainText(s);
}

void ReportPage::exportHtml()
{
    if (m_syncCfg) m_syncCfg();
    if (!m_proj.solved) {
        QMessageBox::information(this, tr("提示"), tr("尚未求解, 无可导出内容"));
        return;
    }
    const QString f = QFileDialog::getSaveFileName(this, tr("保存 HTML 报告"), "report.html", tr("HTML (*.html)"));
    if (f.isEmpty()) return;
    if (hc::exportReport(m_proj, f))
        QMessageBox::information(this, tr("导出完成"), f);
    else
        QMessageBox::warning(this, tr("导出失败"), tr("无法写入文件"));
}

void ReportPage::exportCsv()
{
    if (m_syncCfg) m_syncCfg();
    if (!m_proj.solved) {
        QMessageBox::information(this, tr("提示"), tr("尚未求解, 无可导出内容"));
        return;
    }
    const QString f = QFileDialog::getSaveFileName(this, tr("保存 CSV"), "result.csv", tr("CSV (*.csv)"));
    if (f.isEmpty()) return;
    if (hc::exportCsv(m_proj, f))
        QMessageBox::information(this, tr("导出完成"), f);
    else
        QMessageBox::warning(this, tr("导出失败"), tr("无法写入文件"));
}

void ReportPage::copyMatrix()
{
    if (m_syncCfg) m_syncCfg();
    if (!m_proj.solved) return;
    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    QApplication::clipboard()->setText(QString::fromStdString(hc::matrixToString(T, 6)).trimmed());
}
