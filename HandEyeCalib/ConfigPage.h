#pragma once
#include <QWidget>

class QComboBox;
class QSpinBox;
class QDoubleSpinBox;
class QCheckBox;
class QLabel;
struct CalibProject;

// 第2步: 相机与标定板配置
class ConfigPage : public QWidget
{
    Q_OBJECT
public:
    explicit ConfigPage(CalibProject& proj, QWidget* parent = nullptr);
    void saveToProject();   // 离开页面/求解前调用

private:
    void onBoardTypeChanged();

    CalibProject& m_proj;
    QComboBox* m_mode = nullptr;
    QComboBox* m_camType = nullptr;
    QComboBox* m_boardType = nullptr;
    QSpinBox* m_cols = nullptr;
    QSpinBox* m_rows = nullptr;
    QDoubleSpinBox* m_spacing = nullptr;
    QDoubleSpinBox* m_circleDia = nullptr;
    QComboBox* m_poseType = nullptr;
    QComboBox* m_rpyOrder = nullptr;
    QComboBox* m_axisFrame = nullptr;
    QComboBox* m_unit = nullptr;
    QCheckBox* m_allPairsChk = nullptr;
    QCheckBox* m_lockRotChk = nullptr;
    QDoubleSpinBox* m_mountRpy[3] = { nullptr, nullptr, nullptr };
    QDoubleSpinBox* m_mountPrior[3] = { nullptr, nullptr, nullptr };
    std::vector<QCheckBox*> m_axes;
};
