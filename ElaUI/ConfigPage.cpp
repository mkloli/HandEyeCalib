#include "ConfigPage.h"
#include "ProjectData.h"
#include <ElaCheckBox.h>
#include <ElaComboBox.h>
#include <ElaDoubleSpinBox.h>
#include <ElaSpinBox.h>
#include <ElaScrollPageArea.h>
#include <ElaText.h>
#include <QFormLayout>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QLabel>

// Ela 卡片分组: 标题(ElaText) + 表单, 替代 QGroupBox
static QWidget* makeCard(const QString& title)
{
    auto* card = new ElaScrollPageArea;
    auto* lay = new QVBoxLayout(card);
    lay->setContentsMargins(12, 8, 12, 12);
    auto* t = new ElaText(title);
    t->setTextStyle(ElaTextType::Title);
    lay->addWidget(t);
    auto* body = new QVBoxLayout;
    lay->addLayout(body);
    card->setProperty("bodyLay", QVariant::fromValue(static_cast<void*>(body)));
    return card;
}
static QVBoxLayout* cardBody(QWidget* card)
{
    return static_cast<QVBoxLayout*>(card->property("bodyLay").value<void*>());
}

ConfigPage::ConfigPage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QVBoxLayout(this);

    // --- 标定模式 ---
    auto* gMode = makeCard(tr("标定模式"));
    auto* fMode = new QFormLayout;
    cardBody(gMode)->addLayout(fMode);
    m_mode = new ElaComboBox;
    m_mode->addItem(tr("眼在手上 (相机装法兰)"));
    m_mode->addItem(tr("眼在手外 (相机固定)"));
    m_camType = new ElaComboBox;
    m_camType->addItem(tr("2D 面阵相机"));
    m_camType->addItem(tr("3D 结构光相机(点云-像素对齐)"));
    fMode->addRow(tr("手眼模式:"), m_mode);
    fMode->addRow(tr("相机类型:"), m_camType);

    // --- 标定板 ---
    auto* gBoard = makeCard(tr("标定板"));
    auto* fBoard = new QFormLayout;
    cardBody(gBoard)->addLayout(fBoard);
    m_boardType = new ElaComboBox;
    m_boardType->addItem(tr("棋盘格"));
    m_boardType->addItem(tr("对称圆点阵"));
    m_cols = new ElaSpinBox;  m_cols->setRange(2, 40); m_cols->setValue(9);
    m_rows = new ElaSpinBox;  m_rows->setRange(2, 40); m_rows->setValue(6);
    m_spacing = new ElaDoubleSpinBox; m_spacing->setRange(0.1, 500); m_spacing->setValue(20); m_spacing->setSuffix(" mm");
    m_circleDia = new ElaDoubleSpinBox; m_circleDia->setRange(0.1, 100); m_circleDia->setValue(5); m_circleDia->setSuffix(" mm");
    m_circleDia->setEnabled(false);
    fBoard->addRow(tr("板型:"), m_boardType);
    fBoard->addRow(tr("每行特征数:"), m_cols);
    fBoard->addRow(tr("行数:"), m_rows);
    fBoard->addRow(tr("格边长/圆心距:"), m_spacing);
    fBoard->addRow(tr("圆直径(圆点板):"), m_circleDia);
    connect(m_boardType, QOverload<int>::of(&ElaComboBox::currentIndexChanged), this, &ConfigPage::onBoardTypeChanged);

    // --- 机械臂 ---
    auto* gRobot = makeCard(tr("机械臂 (3-6 轴, 勾选有效轴)"));
    auto* fRobot = new QFormLayout;
    cardBody(gRobot)->addLayout(fRobot);
    auto* axesW = new QWidget;
    auto* axesL = new QHBoxLayout(axesW);
    axesL->setContentsMargins(0, 0, 0, 0);
    const QStringList axisNames = { tr("X"), tr("Y"), tr("Z"), tr("Rx"), tr("Ry"), tr("Rz") };
    for (int i = 0; i < 6; ++i) {
        auto* cb = new ElaCheckBox(axisNames[i]);
        m_axes.push_back(cb);
        axesL->addWidget(cb);
    }
    fRobot->addRow(tr("有效轴:"), axesW);

    // --- 少轴/平面标定 ---
    auto* gPlanar = makeCard(tr("少轴 / 平面标定 (4 轴 SCARA 等)"));
    auto* fPlanar = new QFormLayout;
    cardBody(gPlanar)->addLayout(fPlanar);
    m_lockRotChk = new ElaCheckBox(tr("锁定相机安装旋转, 只解平移"));
    m_lockRotChk->setToolTip(tr("机械臂旋转轴单一(如 4 轴只有 Rz)时手眼旋转不可观，全 6 自由度求解会给出无意义结果。\n"
                                "勾选后按下面填写的安装旋转固定, 只解平移(沿旋转轴的分量仍不可观, 用先验值)。"));
    fPlanar->addRow(m_lockRotChk);
    auto* rpyW = new QWidget;
    auto* rpyL = new QHBoxLayout(rpyW);
    rpyL->setContentsMargins(0, 0, 0, 0);
    for (int i = 0; i < 3; ++i) {
        m_mountRpy[i] = new ElaDoubleSpinBox;
        m_mountRpy[i]->setRange(-180, 180);
        m_mountRpy[i]->setDecimals(3);
        m_mountRpy[i]->setSuffix("°");
        rpyL->addWidget(m_mountRpy[i]);
    }
    fPlanar->addRow(tr("安装旋转 RPY (deg):"), rpyW);
    auto* priorW = new QWidget;
    auto* priorL = new QHBoxLayout(priorW);
    priorL->setContentsMargins(0, 0, 0, 0);
    for (int i = 0; i < 3; ++i) {
        m_mountPrior[i] = new ElaDoubleSpinBox;
        m_mountPrior[i]->setRange(-5000, 5000);
        m_mountPrior[i]->setDecimals(3);
        m_mountPrior[i]->setSuffix(" mm");
        priorL->addWidget(m_mountPrior[i]);
    }
    fPlanar->addRow(tr("不可观平移先验:"), priorW);
    auto* planHint = new ElaText(tr("提示: 4 轴 SCARA 绕 Z 旋转时, 相机相对法兰的高度(Z)不可观, 需按机械设计填入先验; 平面内 XY 可解。"));
    planHint->setIsWrapAnywhere(true);
    planHint->setTextStyle(ElaTextType::Caption);
    fPlanar->addRow(planHint);
    connect(m_lockRotChk, &ElaCheckBox::toggled, this, [this](bool on) {
        for (int i = 0; i < 3; ++i) {
            m_mountRpy[i]->setEnabled(on);
            m_mountPrior[i]->setEnabled(on);
        }
    });
    for (int i = 0; i < 3; ++i) {
        m_mountRpy[i]->setEnabled(false);
        m_mountPrior[i]->setEnabled(false);
    }

    // --- 位姿格式 ---
    auto* gPose = makeCard(tr("机器人位姿格式"));
    auto* fPose = new QFormLayout;
    cardBody(gPose)->addLayout(fPose);
    m_poseType = new ElaComboBox;
    m_poseType->addItem(tr("欧拉角 RPY (deg)"));
    m_poseType->addItem(tr("欧拉角 RPY (rad)"));
    m_poseType->addItem(tr("四元数 x,y,z,qw,qx,qy,qz"));
    m_poseType->addItem(tr("四元数 x,y,z,qx,qy,qz,qw"));
    m_poseType->addItem(tr("4x4 矩阵 (12数)"));
    m_rpyOrder = new ElaComboBox;
    m_rpyOrder->addItem(tr("XYZ (Rx,Ry,Rz 静轴)"));
    m_rpyOrder->addItem(tr("ZYX"));
    m_rpyOrder->addItem(tr("ZXZ"));
    m_axisFrame = new ElaComboBox;
    m_axisFrame->addItem(tr("静轴 Extrinsic"));
    m_axisFrame->addItem(tr("动轴 Intrinsic"));
    m_unit = new ElaComboBox;
    m_unit->addItem(tr("mm"));
    m_unit->addItem(tr("m"));
    m_unit->setCurrentIndex(0);
    fPose->addRow(tr("格式:"), m_poseType);
    fPose->addRow(tr("RPY 旋转序:"), m_rpyOrder);
    fPose->addRow(tr("轴约定:"), m_axisFrame);
    fPose->addRow(tr("长度单位:"), m_unit);
    m_allPairsChk = new ElaCheckBox(tr("全连接增量对 (推荐, 精度更高)"));
    m_allPairsChk->setChecked(true);
    m_allPairsChk->setToolTip(tr("用全部站位组合 N(N-1)/2 对运动约束(默认), 相比仅用相邻对精度提升 15~20%%"));
    fPose->addRow(m_allPairsChk);

    root->addWidget(gMode);
    root->addWidget(gBoard);
    root->addWidget(gRobot);
    root->addWidget(gPlanar);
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
    c.lockRotation = m_lockRotChk->isChecked();
    for (int i = 0; i < 3; ++i) {
        c.mountRpyDeg[i] = m_mountRpy[i]->value();
        c.mountPriorTMm[i] = m_mountPrior[i]->value();
    }
    c.useAllPairs = m_allPairsChk ? m_allPairsChk->isChecked() : true;
}
