#include "DataPage.h"
#include "ProjectData.h"
#include "core/BoardDetector.h"
#include "core/PoseLoader.h"
#include <QListWidget>
#include <QLabel>
#include <QPushButton>
#include <QTableWidget>
#include <QFileDialog>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QMessageBox>
#include <QHeaderView>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>

namespace fs = std::filesystem;

DataPage::DataPage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QHBoxLayout(this);

    // 左: 操作按钮 + 站位列表
    auto* left = new QWidget;
    auto* leftL = new QVBoxLayout(left);
    auto* btnRow = new QHBoxLayout;
    auto* btnImg = new QPushButton(tr("导入图片/点云"));
    auto* btnPose = new QPushButton(tr("导入位姿CSV"));
    m_detectBtn = new QPushButton(tr("全部检测"));
    btnRow->addWidget(btnImg);
    btnRow->addWidget(btnPose);
    btnRow->addWidget(m_detectBtn);
    m_list = new QListWidget;
    m_list->setSelectionMode(QAbstractItemView::SingleSelection);
    leftL->addLayout(btnRow);
    leftL->addWidget(m_list, 1);
    m_hint = new QLabel;
    m_hint->setWordWrap(true);
    leftL->addWidget(m_hint);
    left->setMinimumWidth(300);

    // 中: 预览(容器+边框, 防止 QLabel 空时不可见)
    auto* previewBox = new QWidget;
    previewBox->setObjectName("previewBox");
    auto* pvLay = new QVBoxLayout(previewBox);
    pvLay->setContentsMargins(1, 1, 1, 1);
    m_preview = new QLabel;
    m_preview->setMinimumSize(420, 320);
    m_preview->setAlignment(Qt::AlignCenter);
    m_preview->setObjectName("preview");
    m_preview->setMinimumSize(420, 320);
    m_preview->setText(tr("导入图片后此处显示检测预览"));
    pvLay->addWidget(m_preview);
    previewBox->setMinimumWidth(440);

    // 右: 位姿表(原值+换算双显示)
    m_poseTable = new QTableWidget(0, 8);
    const QStringList headers = { tr("站"), tr("x"), tr("y"), tr("z"), tr("qw"), tr("qx"), tr("qy"), tr("qz") };
    m_poseTable->setHorizontalHeaderLabels(headers);
    m_poseTable->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    m_poseTable->horizontalHeader()->setStretchLastSection(true);
    m_poseTable->setMinimumWidth(320);
    m_poseTable->verticalHeader()->setVisible(false);

    root->addWidget(left, 0);
    root->addWidget(previewBox, 1);
    root->addWidget(m_poseTable, 0);

    connect(btnImg, &QPushButton::clicked, this, &DataPage::importImages);
    connect(btnPose, &QPushButton::clicked, this, &DataPage::importPoses);
    connect(m_detectBtn, &QPushButton::clicked, this, &DataPage::detectAll);
    connect(m_list, &QListWidget::currentRowChanged, this, &DataPage::currentStationChanged);
}

void DataPage::reload()
{
    m_list->clear();
    m_poseTable->setRowCount(0);
    for (size_t i = 0; i < m_proj.stations.size(); ++i) {
        const auto& st = m_proj.stations[i];
        QString label = QString("%1  ").arg((int)i + 1);
        if (st.detectOk) label += tr("[检测OK] ");
        else if (st.hasImage) label += st.features.empty() ? tr("[未检测] ") : tr("[失败] ");
        if (st.hasImage) label += fs::path(st.imagePath.toStdWString()).filename().string().c_str();
        m_list->addItem(label);
        int r = m_poseTable->rowCount();
        m_poseTable->insertRow(r);
        const auto q = hc::matrixToQuat(st.robotPose);
        const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
        const auto vals = QList<double>{ st.robotPose(0,3)*k, st.robotPose(1,3)*k, st.robotPose(2,3)*k,
                                         q.w(), q.x(), q.y(), q.z() };
        m_poseTable->setItem(r, 0, new QTableWidgetItem(QString::number((int)i + 1)));
        for (int c = 0; c < 7; ++c)
            m_poseTable->setItem(r, c + 1, new QTableWidgetItem(QString::number(vals[c], 'f', 4)));
    }
    m_hint->setText(tr("建议 ≥10 站, 旋转覆盖 ≥30°; 当前 %1 站").arg((int)m_proj.stations.size()));
}

void DataPage::importImages()
{
    const QStringList files = QFileDialog::getOpenFileNames(this, tr("选择图片/点云文件"),
        QString(), tr("图像 (*.png *.bmp *.jpg *.jpeg *.tif);;点云 (*.ply *.pcd);;全部 (*.*)"));
    if (files.isEmpty()) return;
    int added = 0;
    for (const auto& f : files) {
        Station st;
        if (f.endsWith(".ply", Qt::CaseInsensitive) || f.endsWith(".pcd", Qt::CaseInsensitive)) {
            st.cloudPath = f;
            // 3D 模式: 同名图片为对齐RGB
            QString img = f; img.chop(4);
            for (const char* ext : { ".png", ".bmp", ".jpg" }) {
                if (fs::exists((img + ext).toStdWString())) { st.imagePath = img + ext; break; }
            }
        } else {
            st.imagePath = f;
        }
        st.hasImage = !st.imagePath.isEmpty() || !st.cloudPath.isEmpty();
        m_proj.stations.push_back(st);
        ++added;
    }
    reload();
    if (added) QMessageBox::information(this, tr("导入"), tr("已添加 %1 个站位").arg(added));
}

void DataPage::importPoses()
{
    const QString f = QFileDialog::getOpenFileName(this, tr("选择位姿文件"), QString(),
        tr("位姿 (*.csv *.txt);;全部 (*.*)"));
    if (f.isEmpty()) return;
    const double unitScale = m_proj.cfg.lengthUnitMm ? 0.001 : 1.0;
    auto res = hc::loadPoses(f.toStdString(), m_proj.cfg.poseFmt, unitScale);
    if (!res.ok) {
        QMessageBox::warning(this, tr("位姿导入失败"), QString::fromStdString(res.error));
        return;
    }
    if (res.poses.size() != m_proj.stations.size()) {
        const auto btn = QMessageBox::question(this, tr("数量不匹配"),
            tr("位姿 %1 条, 站位 %2 个, 按序配对到较少的一方?").arg((int)res.poses.size()).arg((int)m_proj.stations.size()),
            QMessageBox::Yes | QMessageBox::No);
        if (btn != QMessageBox::Yes) return;
    }
    const size_t n = std::min(res.poses.size(), m_proj.stations.size());
    for (size_t i = 0; i < n; ++i) {
        m_proj.stations[i].robotPose = res.poses[i];
        m_proj.stations[i].hasPose = true;
        m_proj.stations[i].poseRaw = QString::fromStdString(res.rawLines[i]);
    }
    reload();
}

void DataPage::detectAll()
{
    int ok = 0, fail = 0;
    for (auto& st : m_proj.stations) {
        st.features.clear();
        st.detectOk = false;
        if (st.imagePath.isEmpty()) { ++fail; continue; }
        cv::Mat img = cv::imread(st.imagePath.toStdString(), cv::IMREAD_GRAYSCALE);
        if (img.empty()) { ++fail; continue; }
        st.detectOk = hc::detectBoard(img, m_proj.cfg.board, st.features);
        st.detectOk ? ++ok : ++fail;
    }
    reload();
    QMessageBox::information(this, tr("检测完成"), tr("成功 %1, 失败 %2").arg(ok).arg(fail));
}

QImage DataPage::cvToQImage(const cv::Mat& mat) const
{
    if (mat.channels() == 3) {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        return QImage(rgb.data, rgb.cols, rgb.rows, (int)rgb.step, QImage::Format_RGB888).copy();
    }
    return QImage(mat.data, mat.cols, mat.rows, (int)mat.step, QImage::Format_Grayscale8).copy();
}

void DataPage::currentStationChanged(int row)
{
    if (row < 0 || row >= (int)m_proj.stations.size()) return;
    const auto& st = m_proj.stations[row];
    if (st.imagePath.isEmpty()) {
        m_preview->setText(st.cloudPath.isEmpty() ? tr("无图像") : tr("点云: ") + st.cloudPath);
        return;
    }
    cv::Mat img = cv::imread(st.imagePath.toStdString());
    if (img.empty()) { m_preview->setText(tr("无法读取图像")); return; }
    hc::drawBoard(img, st.features, st.detectOk);
    QImage q = cvToQImage(img);
    m_preview->setPixmap(QPixmap::fromImage(q).scaled(m_preview->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
}
