#pragma once
#include <QWidget>

class QPlainTextEdit;
class QPushButton;
struct CalibProject;

// 第6步: 结果报告
class ReportPage : public QWidget
{
    Q_OBJECT
public:
    explicit ReportPage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();

private slots:
    void exportHtml();
    void exportCsv();
    void copyMatrix();

private:
    CalibProject& m_proj;
    QPlainTextEdit* m_text = nullptr;
};
