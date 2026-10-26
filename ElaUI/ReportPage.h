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

protected:
    // 页面显示时自动刷新: 不依赖导航 nodeKey 匹配, 求解完点进来就能看到结果
    void showEvent(QShowEvent* e) override;

private slots:
    void exportHtml();
    void exportCsv();
    void copyMatrix();

private:
    CalibProject& m_proj;
    ElaPlainTextEdit* m_text = nullptr;
    std::function<void()> m_syncCfg;
};
