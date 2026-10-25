#pragma once
#include <ElaPushButton.h>
#include <ElaPlainTextEdit.h>
#include <QWidget>

class ElaPlainTextEdit;
class ElaPushButton;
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
    ElaPlainTextEdit* m_text = nullptr;
};
