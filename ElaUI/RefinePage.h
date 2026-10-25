#pragma once
#include <ElaPushButton.h>
#include <ElaCheckBox.h>
#include <ElaPlainTextEdit.h>
#include <QWidget>

class ElaPushButton;
class QLabel;
class QTableWidget;
class ElaPlainTextEdit;
class ElaCheckBox;
struct CalibProject;

// 第5步: 平差与粗差剔除 (+ 可选联合光束法平差)
class RefinePage : public QWidget
{
    Q_OBJECT
public:
    explicit RefinePage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();

private slots:
    void refine();
    void jointRefine();

private:
    CalibProject& m_proj;
    ElaPushButton* m_refineBtn = nullptr;
    ElaPushButton* m_baBtn = nullptr;
    ElaCheckBox* m_baIntrChk = nullptr;
    QLabel* m_summary = nullptr;
    QLabel* m_baSummary = nullptr;
    QTableWidget* m_resTable = nullptr;
    ElaPlainTextEdit* m_matrix = nullptr;
};
