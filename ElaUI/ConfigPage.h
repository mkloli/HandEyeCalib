#pragma once
#include <ElaCheckBox.h>
#include <ElaComboBox.h>
#include <ElaDoubleSpinBox.h>
#include <ElaSpinBox.h>
#include <QWidget>

class ElaComboBox;
class ElaSpinBox;
class ElaDoubleSpinBox;
class ElaCheckBox;
class QLabel;
struct CalibProject;

// 第2步: 相机与标定板配置
class ConfigPage : public QWidget
{
    Q_OBJECT
public:
    explicit ConfigPage(CalibProject& proj, QWidget* parent = nullptr);
    void saveToProject();   // 离开页面/求解前调用
    void loadFromProject(); // 工程加载/新建后回填 UI(否则界面旧值会反向覆盖工程)

private:
    void onBoardTypeChanged();

    CalibProject& m_proj;
    ElaComboBox* m_mode = nullptr;
    ElaComboBox* m_camType = nullptr;
    ElaComboBox* m_cloudUnit = nullptr;
    ElaComboBox* m_boardType = nullptr;
    ElaSpinBox* m_cols = nullptr;
    ElaSpinBox* m_rows = nullptr;
    ElaDoubleSpinBox* m_spacing = nullptr;
    ElaDoubleSpinBox* m_circleDia = nullptr;
    ElaDoubleSpinBox* m_rowRatio = nullptr;   // 交错板行距比
    ElaCheckBox* m_useIntr = nullptr;
    ElaCheckBox* m_estK3Chk = nullptr;        // 估计 k3 (广角镜头)
    ElaDoubleSpinBox* m_k3 = nullptr;          // 手动内参 k3
    ElaDoubleSpinBox* m_intr[4] = { nullptr, nullptr, nullptr, nullptr };   // fx fy cx cy
    ElaDoubleSpinBox* m_dist[4] = { nullptr, nullptr, nullptr, nullptr };   // k1 k2 p1 p2
    ElaComboBox* m_poseType = nullptr;
    ElaComboBox* m_rpyOrder = nullptr;
    ElaComboBox* m_axisFrame = nullptr;
    ElaComboBox* m_unit = nullptr;
    ElaCheckBox* m_allPairsChk = nullptr;
    ElaCheckBox* m_autoRefineChk = nullptr;
    ElaCheckBox* m_lockRotChk = nullptr;
    ElaCheckBox* m_singleAxisChk = nullptr;                          // 单轴标定(轴可配)
    ElaDoubleSpinBox* m_axisDir[3] = { nullptr, nullptr, nullptr };  // 回转轴方向
    ElaDoubleSpinBox* m_mountRpy[3] = { nullptr, nullptr, nullptr };
    ElaDoubleSpinBox* m_mountPrior[3] = { nullptr, nullptr, nullptr };
    std::vector<ElaCheckBox*> m_axes;
};
