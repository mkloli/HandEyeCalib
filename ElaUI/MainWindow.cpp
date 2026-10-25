#include "MainWindow.h"
#include "ConfigPage.h"
#include "DataPage.h"
#include "SolvePage.h"
#include "RefinePage.h"
#include "ReportPage.h"
#include "ProjectData.h"
#include "ProjectIO.h"
#include "ElaTheme.h"
#include <ElaIconButton.h>
#include <ElaMessageBar.h>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>
#include <QFileDialog>
#include <QMessageBox>
#include <QSettings>

static QWidget* makePlaceholder(const QString& title, const QString& desc)
{
    auto* w = new QWidget;
    auto* lay = new QVBoxLayout(w);
    auto* t = new QLabel(title);
    QFont f = t->font(); f.setPointSize(14); f.setBold(true); t->setFont(f);
    auto* d = new QLabel(desc); d->setWordWrap(true);
    lay->addStretch();
    lay->addWidget(t, 0, Qt::AlignCenter);
    lay->addWidget(d, 0, Qt::AlignCenter);
    lay->addStretch();
    return w;
}

MainWindow::MainWindow(QWidget* parent)
    : ElaWindow(parent)
{
    setWindowTitle(tr("手眼标定 HandEyeCalib"));
    resize(1180, 760);

    m_proj = new CalibProject;
    m_homePage = makeHomePage();
    m_configPage = new ConfigPage(*m_proj);
    m_dataPage = new DataPage(*m_proj);
    m_solvePage = new SolvePage(*m_proj);
    m_refinePage = new RefinePage(*m_proj);
    m_reportPage = new ReportPage(*m_proj);

    addPageNode(tr("首页"), m_homePage, ElaIconType::None);
    addPageNode(tr("相机与标定板配置"), m_configPage, ElaIconType::Camera);
    addPageNode(tr("数据采集 / 导入"), m_dataPage, ElaIconType::FolderOpen);
    addPageNode(tr("手眼求解"), m_solvePage, ElaIconType::Gears);
    addPageNode(tr("平差与粗差剔除"), m_refinePage, ElaIconType::Sliders);
    addPageNode(tr("结果报告"), m_reportPage, ElaIconType::FileLines);

    // footer: 工程 + 关于
    QString keyNew, keyOpen, keySave, keyAbout;
    addFooterNode(tr("新建工程"), keyNew);
    addFooterNode(tr("打开工程"), keyOpen);
    addFooterNode(tr("保存工程"), keySave);
    addFooterNode(tr("关于"), keyAbout);
    connect(this, &ElaWindow::navigationNodeClicked, this,
            [this, keyNew, keyOpen, keySave, keyAbout](ElaNavigationType::NavigationNodeType, const QString& key) {
        if (key == keyNew) newProject();
        else if (key == keyOpen) openProject();
        else if (key == keySave) saveProject();
        else if (key == keyAbout) showAbout();
        else onNavChanged(key);
    });

    // 主题切换按钮放 AppBar 自定义区
    auto* themeBtn = new ElaIconButton(ElaIconType::MoonStars, 22);
    themeBtn->setToolTip(tr("黑白双主题即时切换"));
    QSettings s;
    themeBtn->setIsSelected(s.value("theme", "light").toString() == "dark");
    if (themeBtn->getIsSelected())
        eTheme->setThemeMode(ElaThemeType::Dark);
    connect(themeBtn, &ElaIconButton::clicked, this, &MainWindow::toggleTheme);
    setCustomWidget(ElaAppBarType::CustomArea::RightArea, themeBtn);

    m_curNode = tr("首页");
}

QWidget* MainWindow::makeHomePage()
{
    return makePlaceholder(tr("手眼标定"),
        tr("左下角: 新建/打开/保存工程; 左侧导航依次进入配置 → 采集 → 求解 → 平差 → 报告"));
}

void MainWindow::onNavChanged(const QString& nodeKey)
{
    // 离开配置页时保存配置(顺序敏感: 配置页离开时写回工程)
    if (m_curNode == tr("相机与标定板配置") && nodeKey != m_curNode)
        m_configPage->saveToProject();
    m_curNode = nodeKey;
    if (nodeKey == tr("数据采集 / 导入")) m_dataPage->reload();
    if (nodeKey == tr("手眼求解")) m_solvePage->refresh();
    if (nodeKey == tr("平差与粗差剔除")) m_refinePage->refresh();
    if (nodeKey == tr("结果报告")) m_reportPage->refresh();
}

void MainWindow::newProject()
{
    m_configPage->saveToProject();
    *m_proj = CalibProject{};
    m_projectPath.clear();
    m_dataPage->reload();
    m_solvePage->refresh();
    m_refinePage->refresh();
    m_reportPage->refresh();
    navigation(tr("相机与标定板配置"));
    ElaMessageBar::success(ElaMessageBarType::TopRight, tr("工程"), tr("已新建工程"), 3000, this);
}

void MainWindow::openProject()
{
    const QString f = QFileDialog::getOpenFileName(this, tr("打开工程"), QString(),
        tr("手眼工程 (*.hec *.json);;全部 (*.*)"));
    if (f.isEmpty()) return;
    QString err;
    if (!hc::loadProject(*m_proj, f, &err)) {
        ElaMessageBar::warning(ElaMessageBarType::TopRight, tr("打开失败"),
                               err.isEmpty() ? tr("工程文件无效") : err, 3000, this);
        return;
    }
    m_projectPath = f;
    m_dataPage->reload();
    m_solvePage->refresh();
    m_refinePage->refresh();
    m_reportPage->refresh();
    navigation(tr("相机与标定板配置"));
    ElaMessageBar::success(ElaMessageBarType::TopRight, tr("工程"), tr("已打开 %1").arg(f), 3000, this);
}

void MainWindow::saveProject()
{
    m_configPage->saveToProject();
    QString f = m_projectPath;
    if (f.isEmpty()) {
        f = QFileDialog::getSaveFileName(this, tr("保存工程"), "project.hec",
            tr("手眼工程 (*.hec);;JSON (*.json)"));
        if (f.isEmpty()) return;
    }
    if (!hc::saveProject(*m_proj, f)) {
        ElaMessageBar::warning(ElaMessageBarType::TopRight, tr("保存失败"), tr("无法写入文件"), 3000, this);
        return;
    }
    m_projectPath = f;
    ElaMessageBar::success(ElaMessageBarType::TopRight, tr("工程"), tr("已保存 %1").arg(f), 3000, this);
}

void MainWindow::toggleTheme()
{
    const bool dark = eTheme->getThemeMode() == ElaThemeType::Light;
    eTheme->setThemeMode(dark ? ElaThemeType::Dark : ElaThemeType::Light);
    QSettings s;
    s.setValue("theme", dark ? "dark" : "light");
}

void MainWindow::showAbout()
{
    QMessageBox about(this);
    about.setWindowTitle(tr("关于 HandEyeCalib"));
    about.setIcon(QMessageBox::Information);
    about.setTextFormat(Qt::RichText);
    about.setText(
        "<h3 style='margin:2px 0 6px 0;'>HandEyeCalib 高精度机器人手眼标定软件</h3>"
        "<p style='color:#666;margin:2px 0;'>版本 2.0 (Ela)</p>"
        "<hr>"
        "<p><b>开发人：李明凯</b></p>"
        "<p>本软件及其全部源代码、算法实现与文档的知识产权归开发人李明凯所有。</p>"
        "<p style='color:#666;'>未经开发人书面许可，任何单位或个人不得对本软件进行复制、传播、"
        "反向工程、反编译或用于商业用途。</p>"
        "<hr>"
        "<p style='color:#666;font-size:small;'>算法库 hccore.dll · Ela 界面 · 功能：眼在手上/手外标定 · "
        "棋盘格/圆点板 · 2D/3D 双路径 · Tsai/Park/Horaud 三解 · LM 平差与粗差剔除</p>");
    about.setStandardButtons(QMessageBox::Ok);
    about.exec();
}
