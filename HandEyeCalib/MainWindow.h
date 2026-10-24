#pragma once
#include <QMainWindow>

class QListWidget;
class QStackedWidget;
class QLabel;
class QToolButton;
class ConfigPage;
class DataPage;
class SolvePage;
class RefinePage;
class ReportPage;
struct CalibProject;

// 向导式主窗口: 左侧步骤条 + 右侧工作区, 六步流程
class MainWindow : public QMainWindow
{
    Q_OBJECT
public:
    MainWindow(QWidget* parent = nullptr);

private slots:
    void gotoStep(int idx);
    void nextStep();
    void prevStep();
    void toggleTheme(bool dark);
    void showAbout();
    void newProject();
    void openProject();
    void saveProject();

private:
    void buildUi();

    QListWidget*   m_steps = nullptr;
    QStackedWidget* m_pages = nullptr;
    QLabel*        m_statusInfo = nullptr;
    QToolButton*   m_themeBtn = nullptr;
    ConfigPage*    m_configPage = nullptr;
    DataPage*      m_dataPage = nullptr;
    SolvePage*     m_solvePage = nullptr;
    RefinePage*    m_refinePage = nullptr;
    ReportPage*    m_reportPage = nullptr;
    CalibProject*  m_proj = nullptr;
    QString        m_projectPath;
};
