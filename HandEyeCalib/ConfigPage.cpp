#include "ConfigPage.h"
#include "ProjectData.h"
#include <QComboBox>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QCheckBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QLabel>

ConfigPage::ConfigPage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QVBoxLayout(this);

    // --- 标定模式 ---
    auto* gMode = new QGroupBox(tr("标定模式"));
    auto* fMode = new QFormLayout(gMode);
    m_mode = new QComboBox;
    m_mode->addItem(tr("眼在手上 (相机装法兰)"));
    m_mode->addItem(tr("眼在手外 (相机固定)"));
    m_camType = new QComboBox;
    m_camType->addItem(tr("2D 面阵相机"));
    m_camType->addItem(tr("3D 结构光相机(点云-像素对齐)"));
    fMode->addRow(tr("手眼模式:"), m_mode);
    fMode->addRow(tr("相机类型:"), m_camType);

    // --- 标定板 ---
    auto* gBoard = new QGroupBox(tr("标定板"));
    auto* fBoard = new QFormLayout(gBoard);
    m_boardType = new QComboBox;
    m_boardType->addItem(tr("棋盘格"));
    m_boardType->addItem(tr("对称圆点阵"));
    m_cols = new QSpinBox;  m_cols->setRange(2, 40); m_cols->setValue(9);
    m_rows = new QSpinBox;  m_rows->setRange(2, 40); m_rows->setValue(6);
    m_spacing = new QDoubleSpinBox; m_spacing->setRange(0.1, 500); m_spacing->setValue(20); m_spacing->setSuffix(" mm");
    m_circleDia = new QDoubleSpinBox; m_circleDia->setRange(0.1, 100); m_circleDia->setValue(5); m_circleDia->setSuffix(" mm");
    m_circleDia->setEnabled(false);
    fBoard->addRow(tr("板型:"), m_boardType);
    fBoard->addRow(tr("每行特征数:"), m_cols);
    fBoard->addRow(tr("行数:"), m_rows);
    fBoard->addRow(tr("格边长/圆心距:"), m_spacing);
    fBoard->addRow(tr("圆直径(圆点板):"), m_circleDia);
    connect(m_boardType, QOverload<int>::of(&QComboBox::currentIndexChanged), this, &ConfigPage::onBoardTypeChanged);

    // --- 机械臂 ---
    auto* gRobot = new QGroupBox(tr("机械臂 (3-6 轴, 勾选有效轴)"));
    auto* fRobot = new QFormLayout(gRobot);
    auto* axesW = new QWidget;
    auto* axesL = new QHBoxLayout(axesW);
    axesL->setContentsMargins(0, 0, 0, 0);
    const QStringList axisNames = { tr("X"), tr("Y"), tr("Z"), tr("Rx"), tr("Ry"), tr("Rz") };
    for (int i = 0; i < 6; ++i) {
        auto* cb = new QCheckBox(axisNames[i]);
        m_axes.push_back(cb);
        axesL->addWidget(cb);
    }
    fRobot->addRow(tr("有效轴:"), axesW);

    // --- 位姿格式 ---
    auto* gPose = new QGroupBox(tr("机器人位姿格式"));
    auto* fPose = new QFormLayout(gPose);
    m_poseType = new QComboBox;
    m_poseType->addItem(tr("欧拉角 RPY (deg)"));
    m_poseType->addItem(tr("欧拉角 RPY (rad)"));
    m_poseType->addItem(tr("四元数 x,y,z,qw,qx,qy,qz"));
    m_poseType->addItem(tr("四元数 x,y,z,qx,qy,qz,qw"));
    m_poseType->addItem(tr("4x4 矩阵 (12数)"));
    m_rpyOrder = new QComboBox;
    m_rpyOrder->addItem(tr("XYZ (Rx,Ry,Rz 静轴)"));
    m_rpyOrder->addItem(tr("ZYX"));
    m_rpyOrder->addItem(tr("ZXZ"));
    m_axisFrame = new QComboBox;
    m_axisFrame->addItem(tr("静轴 Extrinsic"));
    m_axisFrame->addItem(tr("动轴 Intrinsic"));
    m_unit = new QComboBox;
    m_unit->addItem(tr("mm"));
    m_unit->addItem(tr("m"));
    m_unit->setCurrentIndex(0);
    fPose->addRow(tr("格式:"), m_poseType);
    fPose->addRow(tr("RPY 旋转序:"), m_rpyOrder);
    fPose->addRow(tr("轴约定:"), m_axisFrame);
    fPose->addRow(tr("长度单位:"), m_unit);

    root->addWidget(gMode);
    root->addWidget(gBoard);
    root->addWidget(gRobot);
    root->addWidget(gPose);
    root->addStretch();
}

void ConfigPage::onBoardTypeChanged()
{
    m_circleDia->setEnabled(m_boardType->currentIndex() == 1);
}

void ConfigPage::saveToProject()
{
    auto& c = m_proj.cfg;
    c.mode = (CalibMode)m_mode->currentIndex();
    c.camType = (CameraType)m_camType->currentIndex();
    c.board.type = (hc::BoardType)m_boardType->currentIndex();
    c.board.cols = m_cols->value();
    c.board.rows = m_rows->value();
    c.board.spacing = m_spacing->value();
    c.board.circleDiameter = m_circleDia->value();
    for (int i = 0; i < 6; ++i) c.activeAxes[i] = m_axes[i]->isChecked();
    const int pt = m_poseType->currentIndex();
    if (pt <= 1) c.poseFmt.type = (hc::PoseFormat::Type)((int)hc::PoseFormat::Type::RpyDeg + pt);
    else if (pt <= 3) { c.poseFmt.type = hc::PoseFormat::Type::Quat; c.poseFmt.quatWFirst = (pt == 2); }
    else c.poseFmt.type = hc::PoseFormat::Type::Matrix;
    c.poseFmt.order = (hc::EulerOrder)m_rpyOrder->currentIndex();
    c.poseFmt.frame = (hc::AxisFrame)m_axisFrame->currentIndex();
    c.lengthUnitMm = (m_unit->currentIndex() == 0);
}
