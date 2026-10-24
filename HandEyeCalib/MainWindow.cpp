#include "MainWindow.h"
#include "ThemeManager.h"
#include "ConfigPage.h"
#include "DataPage.h"
#include "SolvePage.h"
#include "RefinePage.h"
#include "ReportPage.h"
#include "ProjectData.h"
#include "io/ProjectIO.h"
#include <QListWidget>
#include <QStackedWidget>
#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QWidget>
#include <QLabel>
#include <QToolButton>
#include <QStatusBar>
#include <QToolBar>
#include <QPushButton>
#include <QFileDialog>
#include <QMessageBox>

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

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent)
{
    buildUi();
    gotoStep(0);
    setStatusBar(new QStatusBar);
    statusBar()->addPermanentWidget(m_statusInfo);
}

void MainWindow::buildUi()
{
    setWindowTitle(tr("手眼标定 HandEyeCalib"));
    resize(1180, 760);

    auto* central = new QWidget;
    auto* root = new QHBoxLayout(central);

    // 左侧步骤条
    m_steps = new QListWidget;
    m_steps->setObjectName("stepList");
    m_steps->setFixedWidth(190);
    m_steps->setWordWrap(true);
    const QStringList stepNames = {
        tr("1. 新建工程"),
        tr("2. 相机与标定板配置"),
        tr("3. 数据采集 / 导入"),
        tr("4. 手眼求解"),
        tr("5. 平差与粗差剔除"),
        tr("6. 结果报告")
    };
    for (const auto& n : stepNames)
        m_steps->addItem(n);
    connect(m_steps, &QListWidget::currentRowChanged, this, &MainWindow::gotoStep);

    // 底部导航按钮
    auto* nav = new QWidget;
    auto* navLay = new QVBoxLayout(nav);
    navLay->setContentsMargins(0, 0, 0, 0);
    auto* prevBtn = new QPushButton(tr("上一步"));
    auto* nextBtn = new QPushButton(tr("下一步"));
    prevBtn->setObjectName("navPrev");
    nextBtn->setObjectName("navNext");
    navLay->addWidget(prevBtn);
    navLay->addWidget(nextBtn);
    connect(nextBtn, &QPushButton::clicked, this, &MainWindow::nextStep);
    connect(prevBtn, &QPushButton::clicked, this, &MainWindow::prevStep);

    auto* leftLay = new QVBoxLayout;
    leftLay->addWidget(m_steps, 1);
    leftLay->addWidget(nav);
    auto* leftPanel = new QWidget;
    leftPanel->setObjectName("leftPanel");
    leftPanel->setLayout(leftLay);
    leftPanel->setFixedWidth(210);

    // 右侧页面栈: 全部真实页面
    m_proj = new CalibProject;
    m_configPage = new ConfigPage(*m_proj);
    m_dataPage = new DataPage(*m_proj);
    m_solvePage = new SolvePage(*m_proj);
    m_refinePage = new RefinePage(*m_proj);
    m_reportPage = new ReportPage(*m_proj);
    m_pages = new QStackedWidget;
    m_pages->addWidget(makePlaceholder(tr("新建工程"), tr("工具栏: 新建工程 / 打开工程 / 保存工程")));
    m_pages->addWidget(m_configPage);
    m_pages->addWidget(m_dataPage);
    m_pages->addWidget(m_solvePage);
    m_pages->addWidget(m_refinePage);
    m_pages->addWidget(m_reportPage);

    root->addWidget(leftPanel);
    root->addWidget(m_pages, 1);
    setCentralWidget(central);

    // 工具栏: 主题切换 + 工程操作
    m_themeBtn = new QToolButton;
    m_themeBtn->setText(tr("切换主题"));
    m_themeBtn->setCheckable(true);
    m_themeBtn->setToolTip(tr("黑白双主题即时切换"));
    // 启动已恢复的主题同步到按钮勾选态, 否则首次点击会因"主题未变"而无效果
    m_themeBtn->setChecked(ThemeManager::instance().current() == ThemeManager::Dark);
    connect(m_themeBtn, &QToolButton::toggled, this, &MainWindow::toggleTheme);
    auto* tb = addToolBar(tr("主工具栏"));
    tb->setMovable(false);
    tb->addWidget(m_themeBtn);
    tb->addSeparator();
    tb->addAction(tr("新建工程"), this, &MainWindow::newProject);
    tb->addAction(tr("打开工程"), this, &MainWindow::openProject);
    tb->addAction(tr("保存工程"), this, &MainWindow::saveProject);
    tb->addSeparator();
    tb->addAction(tr("关于"), this, &MainWindow::showAbout);

    // 状态栏常显: 标定模式 + 单位, 防混淆
    m_statusInfo = new QLabel(tr("模式: 未设置   单位: mm / deg"));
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
    gotoStep(1);
    statusBar()->showMessage(tr("已新建工程"), 3000);
}

void MainWindow::openProject()
{
    const QString f = QFileDialog::getOpenFileName(this, tr("打开工程"), QString(),
        tr("手眼工程 (*.hec *.json);;全部 (*.*)"));
    if (f.isEmpty()) return;
    QString err;
    if (!hc::loadProject(*m_proj, f, &err)) {
        QMessageBox::warning(this, tr("打开失败"), err.isEmpty() ? tr("工程文件无效") : err);
        return;
    }
    m_projectPath = f;
    m_dataPage->reload();
    m_solvePage->refresh();
    m_refinePage->refresh();
    m_reportPage->refresh();
    gotoStep(1);
    const bool mm = m_proj->cfg.lengthUnitMm;
    const QString mode = (m_proj->cfg.mode == CalibMode::EyeInHand) ? tr("眼在手上") : tr("眼在手外");
    m_statusInfo->setText(tr("模式: %1   单位: %2 / deg").arg(mode, mm ? "mm" : "m"));
    statusBar()->showMessage(tr("已打开 %1").arg(f), 3000);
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
        QMessageBox::warning(this, tr("保存失败"), tr("无法写入文件"));
        return;
    }
    m_projectPath = f;
    statusBar()->showMessage(tr("已保存 %1").arg(f), 3000);
}

void MainWindow::gotoStep(int idx)
{
    if (idx < 0 || idx >= m_pages->count())
        return;
    // 离开配置页时保存配置; 进入数据页时刷新
    if (m_pages->currentIndex() == 1 && idx != 1) {
        m_configPage->saveToProject();
        const bool mm = m_proj->cfg.lengthUnitMm;
        const QString mode = (m_proj->cfg.mode == CalibMode::EyeInHand) ? tr("眼在手上") : tr("眼在手外");
        m_statusInfo->setText(tr("模式: %1   单位: %2 / deg").arg(mode, mm ? "mm" : "m"));
    }
    if (idx == 2) m_dataPage->reload();
    if (idx == 3) m_solvePage->refresh();
    if (idx == 4) m_refinePage->refresh();
    if (idx == 5) m_reportPage->refresh();
    m_pages->setCurrentIndex(idx);
    m_steps->blockSignals(true);
    m_steps->setCurrentRow(idx);
    m_steps->blockSignals(false);
}

void MainWindow::nextStep() { gotoStep(m_pages->currentIndex() + 1); }
void MainWindow::prevStep() { gotoStep(m_pages->currentIndex() - 1); }

void MainWindow::toggleTheme(bool dark)
{
    ThemeManager::instance().setTheme(dark ? ThemeManager::Dark : ThemeManager::Light);
}

void MainWindow::showAbout()
{
    QMessageBox about(this);
    about.setWindowTitle(tr("关于 HandEyeCalib"));
    about.setIcon(QMessageBox::Information);
    about.setTextFormat(Qt::RichText);
    about.setText(
        "<h3 style='margin:2px 0 6px 0;'>HandEyeCalib 高精度机器人手眼标定软件</h3>"
        "<p style='color:#666;margin:2px 0;'>版本 1.0</p>"
        "<hr>"
        "<p><b>开发人：李明凯</b></p>"
        "<p>本软件及其全部源代码、算法实现与文档的知识产权归开发人李明凯所有。</p>"
        "<p style='color:#666;'>未经开发人书面许可，任何单位或个人不得对本软件进行复制、传播、"
        "反向工程、反编译或用于商业用途。</p>"
        "<hr>"
        "<p style='color:#666;font-size:small;'>功能：眼在手上/手外标定 · 棋盘格/圆点板 · 2D/3D 双路径 · "
        "Tsai/Park/Horaud 三解 · LM 平差与粗差剔除</p>");
    about.setStandardButtons(QMessageBox::Ok);
    about.exec();
}
