#pragma once
#include <QWidget>
#include <ElaTableView.h>
#include <ElaPushButton.h>
#include <ElaPlainTextEdit.h>
#include <ElaText.h>
#include <QStandardItemModel.h>
#include <functional>

struct CalibProject;

class SolvePage : public QWidget
{
    Q_OBJECT
public:
    explicit SolvePage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();
    void setSyncHook(std::function<void()> fn) { m_syncCfg = std::move(fn); }

private slots:
    void solve();

private:
    CalibProject& m_proj;
    ElaPushButton* m_solveBtn = nullptr;
    ElaText* m_health = nullptr;
    ElaText* m_obs = nullptr;
    ElaPlainTextEdit* m_matrix = nullptr;
    ElaTableView* m_resTable = nullptr;
    QStandardItemModel* m_resModel = nullptr;
    std::function<void()> m_syncCfg;
};
