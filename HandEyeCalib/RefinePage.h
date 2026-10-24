#pragma once
#include <QWidget>

class QPushButton;
class QLabel;
class QTableWidget;
class QPlainTextEdit;
struct CalibProject;

// 第5步: 平差与粗差剔除
class RefinePage : public QWidget
{
    Q_OBJECT
public:
    explicit RefinePage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();

private slots:
    void refine();

private:
    CalibProject& m_proj;
    QPushButton* m_refineBtn = nullptr;
    QLabel* m_summary = nullptr;
    QTableWidget* m_resTable = nullptr;
    QPlainTextEdit* m_matrix = nullptr;
};
