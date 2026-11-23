#include "ConfigPage.h"
#include "ProjectData.h"
#include <ElaCheckBox.h>
#include <ElaComboBox.h>
#include <ElaDoubleSpinBox.h>
#include <ElaSpinBox.h>
#include <ElaText.h>
#include <QFormLayout>
#include <QGridLayout>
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
    m_mode = new ElaComboBox;
    m_mode->addItem(tr("眼在手上 (相机装法兰)"));
    m_mode->addItem(tr("眼在手外 (相机固定)"));
    m_camType = new ElaComboBox;
    m_camType->addItem(tr("2D 面阵相机"));
    m_camType->addItem(tr("3D 结构光相机(点云-像素对齐)"));
    m_cloudUnit = new ElaComboBox;
    m_cloudUnit->addItem(tr("点云单位 mm"));
    m_cloudUnit->addItem(tr("点云单位 m"));
    m_cloudUnit->setToolTip(tr("3D 模式专用: 点云文件里 XYZ 的单位。\n"
                               "结构光相机普遍是 mm; 选错会让手眼平移整体差 1000 倍。"));
    fMode->addRow(tr("手眼模式:"), m_mode);
    fMode->addRow(tr("相机类型:"), m_camType);
    fMode->addRow(tr("点云单位:"), m_cloudUnit);

    // --- 标定板 ---
    auto* gBoard = new QGroupBox(tr("标定板"));
    auto* fBoard = new QFormLayout(gBoard);
    m_boardType = new ElaComboBox;
    m_boardType->addItem(tr("棋盘格"));
    m_boardType->addItem(tr("对称圆点阵"));
    m_boardType->addItem(tr("交错圆点阵 (非对称)"));
    m_cols = new ElaSpinBox;  m_cols->setRange(2, 40); m_cols->setValue(9);
    m_rows = new ElaSpinBox;  m_rows->setRange(2, 40); m_rows->setValue(6);
    m_spacing = new ElaDoubleSpinBox; m_spacing->setRange(0.1, 500); m_spacing->setValue(20); m_spacing->setSuffix(" mm");
    m_circleDia = new ElaDoubleSpinBox; m_circleDia->setRange(0.1, 100); m_circleDia->setValue(5); m_circleDia->setSuffix(" mm");
    m_circleDia->setEnabled(false);
    m_rowRatio = new ElaDoubleSpinBox; m_rowRatio->setRange(0.05, 4.0); m_rowRatio->setDecimals(3);
    m_rowRatio->setSingleStep(0.05); m_rowRatio->setValue(0.5);
    m_rowRatio->setToolTip(tr("交错圆点板专用: 行距 / 行内间距 (「格边长/圆心距」= 同一行相邻圆心距)。\n"
                              "OpenCV 标准交错板 (acircles_pattern) 为 0.5: 行内相邻圆距 2s, 相邻两行竖直距 s。\n"
                              "填错会让板 Y 向尺度错, 内参各向异性、手眼平移系统偏差; 求解时会自动比对 0.5 / 1.0 并提示。"));
    m_rowRatio->setEnabled(false);
    fBoard->addRow(tr("板型:"), m_boardType);
    fBoard->addRow(tr("每行特征数:"), m_cols);
    fBoard->addRow(tr("行数:"), m_rows);
    fBoard->addRow(tr("格边长/圆心距:"), m_spacing);
    fBoard->addRow(tr("圆直径(圆点板):"), m_circleDia);
    fBoard->addRow(tr("交错行距比:"), m_rowRatio);
    connect(m_boardType, QOverload<int>::of(&ElaComboBox::currentIndexChanged), this, &ConfigPage::onBoardTypeChanged);

    // --- 机械臂 ---
    auto* gRobot = new QGroupBox(tr("机械臂 (3-6 轴, 勾选有效轴)"));
    auto* fRobot = new QFormLayout(gRobot);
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
    auto* gPlanar = new QGroupBox(tr("少轴 / 平面标定 (4 轴 SCARA 等)"));
    auto* fPlanar = new QFormLayout(gPlanar);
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
    auto* planHint = new ElaText(tr("提示: 4 轴 SCARA 绕 Z 旋转时, 相机安装高度的 Z 分量不可观(眼在手上时手眼矩阵就是 cam->末端), 需按机械设计填入先验; 平面内 XY 可解。"));
    planHint->setIsWrapAnywhere(true);
    planHint->setTextStyle(ElaTextType::Caption);
    fPlanar->addRow(planHint);
    // 单轴标定: 桁架/4 轴这类只有一个回转自由度的机构(轴方向可配), 只解「绕轴角 + 3 平移」4 参数。
    m_singleAxisChk = new ElaCheckBox(tr("单轴标定 (只解绕轴角 + 平移, 轴方向可配)"));
    m_singleAxisChk->setToolTip(tr("机构只有一个回转自由度(桁架、4 轴 SCARA)时用这个, 而不是全 6 自由度。\n"
                                   "安装旋转由纯平移站位的平移向量对应解出(需 >=3 站同角度的纯平移);\n"
                                   "其余站位只精解 4 个参数: 绕轴角 + 3 个平移。\n"
                                   "纯平移站不足 2 对时会直接报错, 不会给病态解。"));
    fPlanar->addRow(m_singleAxisChk);
    auto* axisW = new QWidget;
    auto* axisL = new QHBoxLayout(axisW);
    axisL->setContentsMargins(0, 0, 0, 0);
    const QStringList axisLbl = { tr("X"), tr("Y"), tr("Z") };
    for (int i = 0; i < 3; ++i) {
        m_axisDir[i] = new ElaDoubleSpinBox;
        m_axisDir[i]->setRange(-1.0, 1.0);
        m_axisDir[i]->setDecimals(3);
        m_axisDir[i]->setSingleStep(0.1);
        m_axisDir[i]->setValue(i == 2 ? 1.0 : 0.0);
        axisL->addWidget(new QLabel(axisLbl[i]));
        axisL->addWidget(m_axisDir[i]);
    }
    fPlanar->addRow(tr("回转轴方向 (法兰系):"), axisW);
    connect(m_singleAxisChk, &ElaCheckBox::toggled, this, [this](bool on) {
        for (int i = 0; i < 3; ++i) m_axisDir[i]->setEnabled(on);
    });
    for (int i = 0; i < 3; ++i) m_axisDir[i]->setEnabled(false);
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
    auto* gPose = new QGroupBox(tr("机器人位姿格式"));
    auto* fPose = new QFormLayout(gPose);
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
    m_autoRefineChk = new ElaCheckBox(tr("求解后自动鲁棒平差 (Cauchy 核)"));
    m_autoRefineChk->setChecked(true);
    m_autoRefineChk->setToolTip(tr("勾选: 第4步直接给平差后的解(残差表与第5步同口径)。\n"
                                   "不勾: 第4步给纯闭式解, 可对比两者差异, 再在第5步平差。\n"
                                   "平差只优化 AX=XB 自洽度, 通常会让手眼平移移动 0.5~5mm。"));
    fPose->addRow(m_autoRefineChk);

    // --- 相机内参 (2D) ---
    auto* gIntr = new QGroupBox(tr("相机内参 (2D, 可选手填)"));
    auto* fIntr = new QFormLayout(gIntr);
    m_useIntr = new ElaCheckBox(tr("使用给定内参 (不自动标定)"));
    m_useIntr->setToolTip(tr("工业相机一般有 SDK 给的 fx/fy/cx/cy。\n"
                             "只在小范围移动的 20 张图自标定会给出假各向异性(fy/fx 差几倍), 手眼会被带偏。\n"
                             "畸变 4 项全填 0 时会用多视角自动估 k1/k2/p1/p2。"));
    fIntr->addRow(m_useIntr);
    auto* intrW = new QWidget;
    auto* intrL = new QGridLayout(intrW);
    intrL->setContentsMargins(0, 0, 0, 0);
    const char* names[4] = { "fx", "fy", "cx", "cy" };
    for (int i = 0; i < 4; ++i) {
        m_intr[i] = new ElaDoubleSpinBox;
        m_intr[i]->setRange(0, 200000);
        m_intr[i]->setDecimals(4);
        intrL->addWidget(new QLabel(names[i]), 0, i * 2);
        intrL->addWidget(m_intr[i], 0, i * 2 + 1);
    }
    fIntr->addRow(tr("内参:"), intrW);
    auto* distW = new QWidget;
    auto* distL = new QGridLayout(distW);
    distL->setContentsMargins(0, 0, 0, 0);
    const char* dnames[4] = { "k1", "k2", "p1", "p2" };
    for (int i = 0; i < 4; ++i) {
        m_dist[i] = new ElaDoubleSpinBox;
        m_dist[i]->setRange(-10, 10);
        m_dist[i]->setDecimals(6);
        distL->addWidget(new QLabel(dnames[i]), 0, i * 2);
        distL->addWidget(m_dist[i], 0, i * 2 + 1);
    }
    fIntr->addRow(tr("畸变:"), distW);
    // k3: 手动内参时可填已知值; "估计 k3" 控制自动标定/自动估畸变时是否放开 k3
    m_k3 = new ElaDoubleSpinBox;
    m_k3->setRange(-100.0, 100.0);
    m_k3->setDecimals(6);
    m_k3->setSingleStep(0.001);
    m_k3->setValue(0.0);
    m_k3->setToolTip(tr("径向畸变 k3 (OpenCV 5 参数模型第 5 项)。相机 SDK 给出 5 参数畸变时填入"));
    fIntr->addRow(tr("k3:"), m_k3);
    m_estK3Chk = new ElaCheckBox(tr("估计 k3 (广角 / 大畸变镜头)"));
    m_estK3Chk->setToolTip(tr("默认不勾选: 固定 k3, 只估 k1/k2/p1/p2。\n"
                              "普通工业镜头(视场 < 约 60°)在视角不多时 k3 会与 k1/k2 互相抵消, 边缘误差反而放大。\n"
                              "广角或畸变明显(边缘直线明显弯曲)的镜头再勾选, 且建议 ≥15 个覆盖到图像边角的视角。"));
    fIntr->addRow(m_estK3Chk);
    for (int i = 0; i < 4; ++i) { m_intr[i]->setEnabled(false); m_dist[i]->setEnabled(false); }
    m_k3->setEnabled(false);
    connect(m_useIntr, &ElaCheckBox::toggled, this, [this](bool on) {
        for (int i = 0; i < 4; ++i) { m_intr[i]->setEnabled(on); m_dist[i]->setEnabled(on); }
        m_k3->setEnabled(on);
    });

    root->addWidget(gMode);
    root->addWidget(gBoard);
    root->addWidget(gIntr);
    root->addWidget(gRobot);
    root->addWidget(gPlanar);
    root->addWidget(gPose);
    root->addStretch();
}

void ConfigPage::onBoardTypeChanged()
{
    const int idx = m_boardType->currentIndex();
    m_circleDia->setEnabled(idx != 0);
    if (m_rowRatio) m_rowRatio->setEnabled(idx == 2);
}

void ConfigPage::saveToProject()
{
    auto& c = m_proj.cfg;
    c.mode = (CalibMode)m_mode->currentIndex();
    c.camType = (CameraType)m_camType->currentIndex();
    c.cloudUnitMm = m_cloudUnit ? m_cloudUnit->currentIndex() == 0 : true;
    const int boardIdx = m_boardType->currentIndex();
    c.board.type = boardIdx == 0 ? hc::BoardType::Chessboard : hc::BoardType::Circles;
    c.board.asymmetric = (boardIdx == 2);
    c.board.cols = m_cols->value();
    c.board.rows = m_rows->value();
    c.board.spacing = m_spacing->value();
    c.board.circleDiameter = m_circleDia->value();
    if (m_rowRatio) c.board.rowSpacingRatio = m_rowRatio->value();
    for (int i = 0; i < 6; ++i) c.activeAxes[i] = m_axes[i]->isChecked();
    const int pt = m_poseType->currentIndex();
    if (pt <= 1) c.poseFmt.type = (hc::PoseFormat::Type)((int)hc::PoseFormat::Type::RpyDeg + pt);
    else if (pt <= 3) { c.poseFmt.type = hc::PoseFormat::Type::Quat; c.poseFmt.quatWFirst = (pt == 2); }
    else c.poseFmt.type = hc::PoseFormat::Type::Matrix;
    c.poseFmt.order = (hc::EulerOrder)m_rpyOrder->currentIndex();
    c.poseFmt.frame = (hc::AxisFrame)m_axisFrame->currentIndex();
    c.lengthUnitMm = (m_unit->currentIndex() == 0);
    c.lockRotation = m_lockRotChk->isChecked();
    c.singleAxis = m_singleAxisChk && m_singleAxisChk->isChecked();
    for (int i = 0; i < 3; ++i) {
        c.mountRpyDeg[i] = m_mountRpy[i]->value();
        c.mountPriorTMm[i] = m_mountPrior[i]->value();
        if (m_axisDir[i]) c.axisDir[i] = m_axisDir[i]->value();
    }
    c.useAllPairs = m_allPairsChk ? m_allPairsChk->isChecked() : true;
    c.autoRefine = m_autoRefineChk ? m_autoRefineChk->isChecked() : true;
    c.useManualIntr = m_useIntr && m_useIntr->isChecked();
    c.estimateK3 = m_estK3Chk && m_estK3Chk->isChecked();
    if (m_k3) c.k3 = m_k3->value();
    if (m_useIntr) {
        c.fx = m_intr[0]->value(); c.fy = m_intr[1]->value();
        c.cx = m_intr[2]->value(); c.cy = m_intr[3]->value();
        c.k1 = m_dist[0]->value(); c.k2 = m_dist[1]->value();
        c.p1 = m_dist[2]->value(); c.p2 = m_dist[3]->value();
    }
}

void ConfigPage::loadFromProject()
{
    const auto& c = m_proj.cfg;
    m_mode->setCurrentIndex((int)c.mode);
    m_camType->setCurrentIndex((int)c.camType);
    if (m_cloudUnit) m_cloudUnit->setCurrentIndex(c.cloudUnitMm ? 0 : 1);
    m_boardType->setCurrentIndex(c.board.type == hc::BoardType::Chessboard ? 0 : (c.board.asymmetric ? 2 : 1));
    m_cols->setValue(c.board.cols);
    m_rows->setValue(c.board.rows);
    m_spacing->setValue(c.board.spacing);
    m_circleDia->setValue(c.board.circleDiameter);
    if (m_rowRatio) m_rowRatio->setValue(c.board.rowSpacingRatio > 0 ? c.board.rowSpacingRatio : 0.5);
    for (int i = 0; i < 6 && i < (int)m_axes.size(); ++i)
        m_axes[i]->setChecked(i < 6 ? c.activeAxes[i] : true);
    int pt;
    switch (c.poseFmt.type) {
    case hc::PoseFormat::Type::RpyDeg: pt = 0; break;
    case hc::PoseFormat::Type::RpyRad: pt = 1; break;
    case hc::PoseFormat::Type::Quat:   pt = c.poseFmt.quatWFirst ? 2 : 3; break;
    default:                           pt = 4; break;
    }
    m_poseType->setCurrentIndex(pt);
    m_rpyOrder->setCurrentIndex((int)c.poseFmt.order);
    m_axisFrame->setCurrentIndex((int)c.poseFmt.frame);
    m_unit->setCurrentIndex(c.lengthUnitMm ? 0 : 1);
    m_lockRotChk->setChecked(c.lockRotation);
    if (m_autoRefineChk) m_autoRefineChk->setChecked(c.autoRefine);
    if (m_estK3Chk) m_estK3Chk->setChecked(c.estimateK3);
    if (m_k3) { m_k3->setValue(c.k3); m_k3->setEnabled(c.useManualIntr); }
    if (m_useIntr) {
        m_useIntr->setChecked(c.useManualIntr);
        m_intr[0]->setValue(c.fx); m_intr[1]->setValue(c.fy);
        m_intr[2]->setValue(c.cx); m_intr[3]->setValue(c.cy);
        m_dist[0]->setValue(c.k1); m_dist[1]->setValue(c.k2);
        m_dist[2]->setValue(c.p1); m_dist[3]->setValue(c.p2);
    }
    for (int i = 0; i < 3; ++i) {
        m_mountRpy[i]->setValue(c.mountRpyDeg[i]);
        m_mountPrior[i]->setValue(c.mountPriorTMm[i]);
        if (m_axisDir[i]) m_axisDir[i]->setValue(c.axisDir[i]);
    }
    if (m_singleAxisChk) m_singleAxisChk->setChecked(c.singleAxis);
    if (m_allPairsChk) m_allPairsChk->setChecked(c.useAllPairs);
    onBoardTypeChanged();
}
