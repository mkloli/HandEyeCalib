#pragma once
#include <QString>
#include <QObject>

// 黑白双主题管理：qss 全局生效 + 画布色值推送给自绘控件
class ThemeManager : public QObject
{
    Q_OBJECT
public:
    enum Theme { Light, Dark };
    static ThemeManager& instance();

    void setTheme(Theme t);
    Theme current() const { return m_theme; }

    // 自绘控件(QCustomPlot类图表)用色, 随主题刷新
    QString canvasColor() const;      // 图表底色
    QString axisColor() const;        // 坐标轴/文字
    QString seriesColor(int i) const; // 曲线系列色

signals:
    void themeChanged(Theme t);

private:
    ThemeManager() = default;
    Theme m_theme = Light;
};
