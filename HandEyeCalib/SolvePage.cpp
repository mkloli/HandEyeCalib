#define _USE_MATH_DEFINES
#include "SolvePage.h"
#include "ProjectData.h"
#include "core/HandEyeSolvers.h"
#include "core/IntrinsicsSolver.h"
#include "core/CloudSampler.h"
#include "core/PoseConvert.h"
#include <cmath>
#include <QLabel>
#include <QPushButton>
#include <QPlainTextEdit>
#include <QTableWidget>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMessageBox>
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

SolvePage::SolvePage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QVBoxLayout(this);
    auto* topRow = new QHBoxLayout;
    m_solveBtn = new QPushButton(tr("求解手眼"));
    m_solveBtn->setObjectName("navNext");
    m_health = new QLabel(tr("未求解"));
    m_obs = new QLabel;
    topRow->addWidget(m_solveBtn);
    topRow->addWidget(m_health, 1);
    root->addLayout(topRow);
    root->addWidget(m_obs);

    m_matrix = new QPlainTextEdit;
    m_matrix->setReadOnly(true);
    m_matrix->setMaximumHeight(140);
    m_matrix->setPlaceholderText(tr("手眼矩阵 (求解后显示)"));

    m_resTable = new QTableWidget(0, 4);
    m_resTable->setHorizontalHeaderLabels({ tr("站位对"), tr("旋转残差(deg)"), tr("平移残差(mm)"), tr("重投影(px)") });
    m_resTable->horizontalHeader()->setStretchLastSection(true);

    root->addWidget(new QLabel(tr("手眼矩阵:")));
    root->addWidget(m_matrix);
    root->addWidget(new QLabel(tr("逐对残差:")), 0);
    root->addWidget(m_resTable, 1);

    connect(m_solveBtn, &QPushButton::clicked, this, &SolvePage::solve);
}

void SolvePage::refresh()
{
    m_health->setText(tr("未求解"));
    m_obs->clear();
    m_matrix->clear();
    m_resTable->setRowCount(0);
}

void SolvePage::solve()
{
    const auto& st = m_proj.stations;
    // 1. 板位姿: 已有 T_cb 则用, 否则现算
    HandEyeInput in;
    hc::CloudSampler sampler;
    for (size_t i = 0; i < st.size(); ++i) {
        const auto& s = st[i];
        if (!s.detectOk || !s.hasPose) continue;
        cv::Matx44d T;
        if (m_proj.cfg.camType == CameraType::Cam2D) {
            if (!m_proj.intr.valid) {
                // 未标内参: 先用所有有效站位标一次
                std::vector<std::vector<cv::Point2f>> ips;
                std::vector<std::vector<cv::Point3f>> ops;
                for (const auto& q : m_proj.stations) {
                    if (!q.detectOk) continue;
                    ips.push_back(q.features);
                    ops.push_back(hc::boardObjectPoints(m_proj.cfg.board, 0.001));
                }
                cv::Mat img;
                for (const auto& q : m_proj.stations) {
                    if (q.imagePath.isEmpty()) continue;
                    img = cv::imread(q.imagePath.toStdString());
                    if (!img.empty()) break;
                }
                if (img.empty() || ips.size() < 5) {
                    QMessageBox::warning(this, tr("内参缺失"), tr("2D 模式需要先有内参(≥5 个有效站位自动标定)"));
                    return;
                }
                auto per = hc::calibrateIntrinsics(ips, ops, img.size(), m_proj.intr,
                                                   m_proj.cfg.board.type == hc::BoardType::Circles,
                                                   m_proj.cfg.board.circleDiameter * 0.001);
                double mean = 0; for (double e : per) mean += e;
                m_health->setText(tr("内参已自动标定, rms=%1px").arg(mean / per.size(), 0, 'f', 3));
            }
            const auto objPts = hc::boardObjectPoints(m_proj.cfg.board, 0.001);
            if (m_proj.cfg.board.type == hc::BoardType::Circles) {
                // 圆点板: 偏心透视校正迭代后取位姿
                std::vector<cv::Point2f> corrected;
                if (!hc::correctCircleEccentricity(s.features, objPts,
                                                   m_proj.cfg.board.circleDiameter * 0.001,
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
            if (!sampler.valid() && !sampler.load(s.cloudPath.toStdString(), 0, 0)) {
                QMessageBox::warning(this, tr("失败"), tr("站位 %1 点云加载失败").arg((int)i + 1));
                return;
            }
            std::vector<cv::Point3f> obs, model;
            auto boardPts = hc::boardObjectPoints(m_proj.cfg.board, 0.001);
            for (size_t k = 0; k < s.features.size(); ++k) {
                Eigen::Vector3d p;
                if (!sampler.sample(s.features[k].x, s.features[k].y, p)) continue;
                obs.push_back(cv::Point3f((float)p[0], (float)p[1], (float)p[2]));
                model.push_back(boardPts[k]);
            }
            if (obs.size() < 6) {
                QMessageBox::warning(this, tr("失败"), tr("站位 %1 有效3D特征不足").arg((int)i + 1));
                return;
            }
            T = hc::refineRigid(obs, model, hc::umeyama(model, obs)); // obs = T * model
            const_cast<Station&>(s).T_cb = T;
        }
        in.gripper2base.push_back(toCv(s.robotPose));
        in.target2cam.push_back(T);
    }
    if (in.gripper2base.size() < 3) {
        QMessageBox::warning(this, tr("站位不足"), tr("有效站位(检测OK+有位姿)不足 3 个"));
        return;
    }

    // 2. 可观测性
    const auto obs = checkObservability(in);
    QString obsText = tr("可观测性: 覆盖 %1°, 条件数 %2 — %3")
                          .arg(obs.rotCoverageDeg, 0, 'f', 1).arg(obs.cond, 0, 'f', 1)
                          .arg(QString::fromStdString(obs.advice));
    if (!obs.ok && !m_proj.cfg.lockRotation) {
        obsText += tr("\n⚠ 旋转轴退化: 该构型下手眼旋转不可观, 建议在第2步勾选「锁定相机安装旋转, 只解平移」(4 轴 SCARA 等)");
    }
    m_obs->setText(obsText);

    // 3. 求解
    const bool eyeInHand = (m_proj.cfg.mode == CalibMode::EyeInHand);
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
        m_resTable->setRowCount(0);
        return;
    }
    const auto rep = solveHandEye(in, eyeInHand, m_proj.cfg.useAllPairs);
    if (!rep.ok) {
        QMessageBox::warning(this, tr("求解失败"), QString::fromStdString(rep.error));
        return;
    }
    m_proj.handEye = toEig(rep.T);
    m_proj.solved = true;
    m_health->setText(tr("三解一致性: 旋转差 %1°, 平移差 %2mm | 残差 rms: 旋转 %3°, 平移 %4mm")
                          .arg(rep.spreadRotDeg, 0, 'f', 4).arg(rep.spreadTransMm, 0, 'f', 3)
                          .arg(rep.rmsRotDeg, 0, 'f', 4).arg(rep.rmsTransMm, 0, 'f', 3));

    const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
    Eigen::Matrix4d T = m_proj.handEye;
    for (int r = 0; r < 3; ++r) T(r, 3) *= k;
    m_matrix->setPlainText(QString::fromStdString(hc::matrixToString(T, 6)));

    m_resTable->setRowCount((int)rep.pairRotDeg.size());
    for (int i = 0; i < (int)rep.pairRotDeg.size(); ++i) {
        const int stIdx = i; // 与增量对应对齐
        m_resTable->setItem(i, 0, new QTableWidgetItem(QString("%1-%2").arg(stIdx + 1).arg(stIdx + 2)));
        m_resTable->setItem(i, 1, new QTableWidgetItem(QString::number(rep.pairRotDeg[i], 'f', 4)));
        m_resTable->setItem(i, 2, new QTableWidgetItem(QString::number(rep.pairTransMm[i], 'f', 3)));
        const double re = stIdx + 1 < (int)st.size() ? st[stIdx + 1].reprojErr : 0;
        m_resTable->setItem(i, 3, new QTableWidgetItem(QString::number(re, 'f', 3)));
    }
}
