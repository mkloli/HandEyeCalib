#include "ThemeManager.h"
#include <QApplication>
#include <QFile>
#include <QSettings>
#include <QStringList>

ThemeManager& ThemeManager::instance()
{
    static ThemeManager inst;
    return inst;
}

void ThemeManager::setTheme(Theme t)
{
    if (t == m_theme) {
        // 主题未变也发一次通知, 保证按钮状态与主题不同步时可被外部纠正
        emit themeChanged(t);
        return;
    }
    m_theme = t;
    const QString qss = (t == Dark) ? ":/themes/dark.qss" : ":/themes/light.qss";
    QFile f(qss);
    if (f.open(QIODevice::ReadOnly | QIODevice::Text))
        qApp->setStyleSheet(QString::fromUtf8(f.readAll()));
    QSettings s;
    s.setValue("theme", t == Dark ? "dark" : "light");
    emit themeChanged(t);
}

QString ThemeManager::canvasColor() const
{
    return m_theme == Dark ? "#252526" : "#FFFFFF";
}

QString ThemeManager::axisColor() const
{
    return m_theme == Dark ? "#E0E0E0" : "#1A1A1A";
}

QString ThemeManager::seriesColor(int i) const
{
    static const char* dark[6]  = { "#4FC3F7", "#FFB74D", "#81C784", "#E57373", "#BA68C8", "#4DB6AC" };
    static const char* light[6] = { "#1976D2", "#F57C00", "#388E3C", "#D32F2F", "#7B1FA2", "#00796B" };
    const int n = 6;
    return m_theme == Dark ? QString(dark[i % n]) : QString(light[i % n]);
}
