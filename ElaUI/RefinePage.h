#pragma once
#include <QWidget>
#include <ElaTableView.h>
#include <ElaPushButton.h>
#include <ElaPlainTextEdit.h>
#include <ElaCheckBox.h>
#include <ElaText.h>
#include <QStandardItemModel.h>
#include <functional>

struct CalibProject;

class RefinePage : public QWidget
{
    Q_OBJECT
public:
    explicit RefinePage(CalibProject& proj, QWidget* parent = nullptr);
    void refresh();
    void setSyncHook(std::function<void()> fn) { m_syncCfg = std::move(fn); }

private slots:
    void refine();
    void jointRefine();

private:
    CalibProject& m_proj;
    ElaPushButton* m_refineBtn = nullptr;
    ElaPushButton* m_baBtn = nullptr;
    ElaCheckBox* m_baIntrChk = nullptr;
    ElaText* m_summary = nullptr;
    ElaText* m_baSummary = nullptr;
    ElaTableView* m_resTable = nullptr;
    QStandardItemModel* m_resModel = nullptr;
    ElaPlainTextEdit* m_matrix = nullptr;
    std::function<void()> m_syncCfg;
};
