#pragma once
#include <QWidget>
#include <ElaPushButton.h>
#include <ElaPlainTextEdit.h>
#include <ElaText.h>

struct CalibProject;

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
