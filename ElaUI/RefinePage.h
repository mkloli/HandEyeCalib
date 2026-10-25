#pragma once
#include <QWidget>

class QPushButton;
class QLabel;
class QTableWidget;
class QPlainTextEdit;
class QCheckBox;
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
    QPushButton* m_refineBtn = nullptr;
    QPushButton* m_baBtn = nullptr;
    QCheckBox* m_baIntrChk = nullptr;
    QLabel* m_summary = nullptr;
    QLabel* m_baSummary = nullptr;
    QTableWidget* m_resTable = nullptr;
    QPlainTextEdit* m_matrix = nullptr;
};
