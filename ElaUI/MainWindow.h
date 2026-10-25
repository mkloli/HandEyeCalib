#pragma once
#include "ElaWindow.h"

class ConfigPage;
class DataPage;
class SolvePage;
class RefinePage;
class ReportPage;
struct CalibProject;

// Ela 风格主窗口: 左侧 ElaNavigationBar 六步流程 + 页面内容
class MainWindow : public ElaWindow
{
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);

private slots:
    void toggleTheme();
    void showAbout();
    void newProject();
    void openProject();
    void saveProject();
    void onNavChanged(const QString& nodeKey);

private:
    QWidget* makeHomePage();

    CalibProject* m_proj = nullptr;
    QWidget* m_homePage = nullptr;
    ConfigPage* m_configPage = nullptr;
    DataPage* m_dataPage = nullptr;
    SolvePage* m_solvePage = nullptr;
    RefinePage* m_refinePage = nullptr;
    ReportPage* m_reportPage = nullptr;
    QString m_projectPath;
    QString m_curNode;
};
