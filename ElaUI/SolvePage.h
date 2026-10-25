#pragma once
#include <ElaPushButton.h>
#include <ElaPlainTextEdit.h>
#include <QWidget>

class QLabel;
class ElaPushButton;
class ElaPlainTextEdit;
class QTableWidget;
struct CalibProject;

// 第4步: 手眼求解 —— 三解一致性 + 可观测性 + 残差表
class SolvePage : public QWidget
{
    Q_OBJECT
public:
    explicit SolvePage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();

private slots:
    void solve();

private:
    CalibProject& m_proj;
    ElaPushButton* m_solveBtn = nullptr;
    QLabel* m_health = nullptr;
    QLabel* m_obs = nullptr;
    ElaPlainTextEdit* m_matrix = nullptr;
    QTableWidget* m_resTable = nullptr;
};
