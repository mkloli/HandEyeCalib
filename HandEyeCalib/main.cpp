#include "MainWindow.h"
#include "ThemeManager.h"
#include <QApplication>
#include <QSettings>

int main(int argc, char* argv[])
{
    QApplication a(argc, argv);
    a.setOrganizationName("HandEyeCalib");
    a.setApplicationName("HandEyeCalib");
    QApplication::setStyle("Fusion"); // 保证两套qss在平台控件上表现一致

    QSettings s;
    const QString t = s.value("theme", "light").toString();
    if (t == "dark")
        ThemeManager::instance().setTheme(ThemeManager::Dark);

    MainWindow w;
    w.show();
    return a.exec();
}
