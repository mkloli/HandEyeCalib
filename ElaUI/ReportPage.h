#pragma once
#include <QWidget>
#include <ElaPushButton.h>
#include <ElaPlainTextEdit.h>
#include <ElaText.h>
#include <functional>

struct CalibProject;

class ReportPage : public QWidget
{
    Q_OBJECT
public:
    explicit ReportPage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();
    void setSyncHook(std::function<void()> fn) { m_syncCfg = std::move(fn); }

private slots:
    void exportHtml();
    void exportCsv();
    void copyMatrix();

private:
    CalibProject& m_proj;
    ElaPlainTextEdit* m_text = nullptr;
    std::function<void()> m_syncCfg;
};
