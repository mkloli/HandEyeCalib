#include "DataPage.h"
#include "ProjectData.h"
#include <hccore/BoardDetector.h>
#include <hccore/PoseLoader.h>
#include <QFileDialog>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QMessageBox>
#include <QHeaderView>
#include <QFileInfo>
#include <QFile>
#include <QMenu>
#include <QItemSelectionModel>
#include <QRegularExpression>
#include <QMap>
#include <QPainter>
#include <QWheelEvent>
#include <QMouseEvent>
#include <QStyleOption>
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>

namespace fs = std::filesystem;

// 中文路径安全读图: OpenCV imread 的路径走 ANSI 代码页, 中文路径(QString UTF-8)会乱码
// -> 读原始字节 + imdecode, 绕过路径编码问题
static cv::Mat imreadW(const QString& path, int flags = cv::IMREAD_COLOR)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    const QByteArray bytes = f.readAll();
    return cv::imdecode(cv::Mat(1, bytes.size(), CV_8UC1, (void*)bytes.constData()), flags);
}

// 图像预览控件: 滚轮以光标为锚点缩放 / 左键拖拽平移 / 双击复位自适应
// (放在本文件内, 避免为一个控件改 vcxproj; 无 Q_OBJECT, 不需要 moc)
class ImageView : public QWidget
{
public:
    explicit ImageView(QWidget* parent = nullptr) : QWidget(parent)
    {
        setObjectName("preview");
        setMinimumSize(420, 320);
        setCursor(Qt::OpenHandCursor);
        setToolTip(tr("滚轮缩放 / 左键拖拽平移 / 双击复位"));
    }

    void setImage(const QImage& img)
    {
        m_img = img;
        fitToWindow();
    }

    void setPlaceholder(const QString& text)
    {
        m_img = QImage();
        m_text = text;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter p(this);
        QStyleOption opt;
        opt.initFrom(this);
        style()->drawPrimitive(QStyle::PE_Widget, &opt, &p, this); // 跟随主题背景
        if (m_img.isNull()) {
            p.setPen(QColor(0x88, 0x88, 0x88));
            p.drawText(rect(), Qt::AlignCenter, m_text);
            return;
        }
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.translate(m_off);
        p.scale(m_scale, m_scale);
        p.drawImage(QPointF(0, 0), m_img);
        // 右上角缩放倍率
        p.setPen(QColor(0x88, 0x88, 0x88));
        p.drawText(rect().adjusted(4, 2, -6, -4), Qt::AlignRight | Qt::AlignTop,
                   QString("x%1").arg(m_scale, 0, 'f', 2));
    }

    void resizeEvent(QResizeEvent* e) override
    {
        QWidget::resizeEvent(e);
        if (m_fitMode) fitToWindow();
    }

    void wheelEvent(QWheelEvent* e) override
    {
        if (m_img.isNull()) return;
        const double old = m_scale;
        double ns = old * (e->angleDelta().y() > 0 ? 1.15 : 1.0 / 1.15);
        ns = qBound(m_minScale, ns, 60.0);
        if (qFuzzyCompare(ns, old)) { e->accept(); return; }
        const QPointF anchor = e->position();
        const QPointF imgPt = (anchor - m_off) / old; // 光标下的图像点
        m_off = anchor - imgPt * ns;                  // 缩放后该点仍在光标下
        m_scale = ns;
        m_fitMode = false;
        update();
        e->accept();
    }

    void mousePressEvent(QMouseEvent* e) override
    {
        if (m_img.isNull()) return;
        m_dragging = true;
        m_lastPos = e->pos();
        setCursor(Qt::ClosedHandCursor);
        e->accept();
    }

    void mouseMoveEvent(QMouseEvent* e) override
    {
        if (!m_dragging) return;
        m_off += e->pos() - m_lastPos;
        m_lastPos = e->pos();
        m_fitMode = false;
        update();
        e->accept();
    }

    void mouseReleaseEvent(QMouseEvent* e) override
    {
        m_dragging = false;
        setCursor(Qt::OpenHandCursor);
        e->accept();
    }

    void mouseDoubleClickEvent(QMouseEvent* e) override
    {
        fitToWindow();
        e->accept();
    }

private:
    void fitToWindow()
    {
        if (m_img.isNull()) { update(); return; }
        const double sw = width() / (double)m_img.width();
        const double sh = height() / (double)m_img.height();
        m_scale = qMin(sw, sh) * 0.98;
        m_minScale = m_scale;
        m_off = QPointF((width() - m_img.width() * m_scale) * 0.5,
                        (height() - m_img.height() * m_scale) * 0.5);
        m_fitMode = true;
        update();
    }

    QImage m_img;
    QString m_text;
    double m_scale = 1.0;
    double m_minScale = 0.05;
    QPointF m_off;
    bool m_fitMode = true;
    bool m_dragging = false;
    QPoint m_lastPos;
};

DataPage::DataPage(CalibProject& proj, QWidget* parent)
    : QWidget(parent), m_proj(proj)
{
    auto* root = new QHBoxLayout(this);

    // 左: 操作按钮 + 站位列表
    auto* left = new QWidget;
    auto* leftL = new QVBoxLayout(left);
    auto* btnRow = new QHBoxLayout;
    auto* btnImg = new ElaPushButton(tr("导入图片/点云"));
    auto* btnPose = new ElaPushButton(tr("导入位姿CSV"));
    m_detectBtn = new ElaPushButton(tr("全部检测"));
    m_multiFrameChk = new ElaCheckBox(tr("同站多帧"));
    m_multiFrameChk->setToolTip(tr("按文件名分组: S01_f1.png / S01_f2.png 视为同一站位, 检测后逐特征取均值\n"
                                   "支持后缀 _f1 / _frame1 (大小写不限); 特征噪声按 1/√N 降低"));
    btnRow->addWidget(btnImg);
    btnRow->addWidget(btnPose);
    btnRow->addWidget(m_detectBtn);
    btnRow->addWidget(m_multiFrameChk);
    m_listModel = new QStringListModel(this);
    m_list = new ElaListView;
    m_list->setModel(m_listModel);
    m_list->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_list->setSelectionMode(QAbstractItemView::SingleSelection);
    leftL->addLayout(btnRow);
    leftL->addWidget(m_list, 1);
    m_hint = new ElaText;
    m_hint->setIsWrapAnywhere(true);
    m_hint->setTextStyle(ElaTextType::Caption);
    leftL->addWidget(m_hint);
    left->setMinimumWidth(300);

    // 中: 预览(可缩放平移)
    auto* previewBox = new QWidget;
    previewBox->setObjectName("previewBox");
    auto* pvLay = new QVBoxLayout(previewBox);
    pvLay->setContentsMargins(1, 1, 1, 1);
    m_preview = new ImageView;
    m_preview->setPlaceholder(tr("导入图片后此处显示检测预览"));
    pvLay->addWidget(m_preview);
    previewBox->setMinimumWidth(440);

    // 右: 位姿表(原值+换算双显示)
    m_poseModel = new QStandardItemModel(0, 8, this);
    const QStringList headers = { tr("站"), tr("x"), tr("y"), tr("z"), tr("qw"), tr("qx"), tr("qy"), tr("qz") };
    m_poseModel->setHorizontalHeaderLabels(headers);
    m_poseTable = new ElaTableView;
    m_poseTable->setModel(m_poseModel);
    m_poseTable->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    m_poseTable->horizontalHeader()->setStretchLastSection(true);
    m_poseTable->setMinimumWidth(320);
    m_poseTable->verticalHeader()->setVisible(false);
    m_poseTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_poseTable->setSelectionBehavior(QAbstractItemView::SelectRows);

    root->addWidget(left, 0);
    root->addWidget(previewBox, 1);
    root->addWidget(m_poseTable, 0);

    connect(btnImg, &ElaPushButton::clicked, this, &DataPage::importImages);
    connect(btnPose, &ElaPushButton::clicked, this, &DataPage::importPoses);
    connect(m_detectBtn, &ElaPushButton::clicked, this, &DataPage::detectAll);
    connect(m_list->selectionModel(), &QItemSelectionModel::currentChanged,
            this, [this](const QModelIndex& cur, const QModelIndex&) { currentStationChanged(cur); });
    // 右键菜单: 手动剔除/恢复(非破坏, excluded 只影响求解/平差) + 移除(彻底删除站位)
    m_list->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_list, &ElaListView::customContextMenuRequested, this, [this](const QPoint& pos) {
        const int row = m_list->currentIndex().row();
        if (row < 0 || row >= (int)m_proj.stations.size()) return;
        QMenu menu(this);
        const bool ex = m_proj.stations[row].excluded;
        QAction* actEx = menu.addAction(ex ? tr("恢复该站位(参与求解)")
                                           : tr("剔除该站位(不参与求解, 数据保留)"));
        menu.addSeparator();
        QAction* actDel = menu.addAction(tr("移除该站位(彻底删除, 误加的图用这个)"));
        connect(actEx, &QAction::triggered, this, [this, row, ex]() {
            m_proj.stations[row].excluded = !ex;
            reload();
        });
        connect(actDel, &QAction::triggered, this, [this, row]() {
            const auto r = QMessageBox::question(this, tr("移除站位"),
                tr("确定移除站位 %1?\n其图片/点云引用与已检测特征将一并删除(文件本身不受影响)。")
                    .arg(row + 1));
            if (r != QMessageBox::Yes) return;
            m_proj.stations.erase(m_proj.stations.begin() + row);
            reload();
        });
        menu.exec(m_list->viewport()->mapToGlobal(pos));
    });
}

void DataPage::reload()
{
    QStringList rows;
    m_poseModel->setRowCount(0);
    for (size_t i = 0; i < m_proj.stations.size(); ++i) {
        const auto& st = m_proj.stations[i];
        QString label = QString("%1  ").arg((int)i + 1);
        if (st.excluded) label += tr("[已剔除] ");
        else if (st.detectOk) label += tr("[检测OK] ");
        else if (st.hasImage) label += st.features.empty() ? tr("[未检测] ") : tr("[失败] ");
        if (st.framesUsed > 1)
            label += tr("[%1帧 ±%2px] ").arg(st.framesUsed).arg(st.frameDevPx, 0, 'f', 2);
        if (st.hasImage) label += fs::path(st.imagePath.toStdWString()).filename().string().c_str();
        rows << label;
        int r = m_poseModel->rowCount();
        m_poseModel->insertRow(r);
        const auto q = hc::matrixToQuat(st.robotPose);
        const double k = m_proj.cfg.lengthUnitMm ? 1000.0 : 1.0;
        const auto vals = QList<double>{ st.robotPose(0,3)*k, st.robotPose(1,3)*k, st.robotPose(2,3)*k,
                                         q.w(), q.x(), q.y(), q.z() };
        m_poseModel->setItem(r, 0, new QStandardItem(QString::number((int)i + 1)));
        for (int c = 0; c < 7; ++c)
            m_poseModel->setItem(r, c + 1, new QStandardItem(QString::number(vals[c], 'f', 4)));
    }
    m_listModel->setStringList(rows);
    m_hint->setText(tr("建议 ≥10 站, 旋转覆盖 ≥30°; 当前 %1 站\n预览: 滚轮缩放 / 左键拖拽平移 / 双击复位")
                      .arg((int)m_proj.stations.size()));
}

// 多帧分组键: 去掉扩展名与 _f<N>/_frame<N> 后缀 (大小写不限)
static QString frameGroupKey(const QString& path)
{
    QString base = QFileInfo(path).completeBaseName();
    static const QRegularExpression re("(.*?)[-_]f(?:rame)?\\d+$",
                                       QRegularExpression::CaseInsensitiveOption);
    const auto m = re.match(base);
    if (m.hasMatch() && !m.captured(1).isEmpty())
        base = m.captured(1);
    return QFileInfo(path).absolutePath() + "/" + base;
}

void DataPage::importImages()
{
    if (m_syncCfg) m_syncCfg();
    const QStringList files = QFileDialog::getOpenFileNames(this, tr("选择图片/点云文件"),
        QString(), tr("图像 (*.png *.bmp *.jpg *.jpeg *.tif);;点云 (*.ply *.pcd);;全部 (*.*)"));
    if (files.isEmpty()) return;
    const bool multiFrame = m_multiFrameChk && m_multiFrameChk->isChecked();
    int added = 0;
    // 多帧模式: 按分组键归并到同一 Station
    QMap<QString, int> groupIndex;
    for (const auto& f : files) {
        const bool isCloud = f.endsWith(".ply", Qt::CaseInsensitive) || f.endsWith(".pcd", Qt::CaseInsensitive);
        const QString key = multiFrame ? frameGroupKey(f) : f;
        if (multiFrame && groupIndex.contains(key)) {
            Station& st = m_proj.stations[groupIndex[key]];
            if (isCloud) st.cloudPath = f;
            else st.frames.push_back(f);
            st.hasImage = true;
            continue;
        }
        Station st;
        if (isCloud) {
            st.cloudPath = f;
            // 3D 模式: 同名图片为对齐RGB
            QString img = f; img.chop(4);
            for (const char* ext : { ".png", ".bmp", ".jpg" }) {
                if (fs::exists((img + ext).toStdWString())) { st.imagePath = img + ext; break; }
            }
        } else {
            st.imagePath = f;
        }
        st.hasImage = !st.imagePath.isEmpty() || !st.cloudPath.isEmpty();
        m_proj.stations.push_back(st);
        if (multiFrame) groupIndex[key] = (int)m_proj.stations.size() - 1;
        ++added;
    }
    reload();
    if (added) {
        int multi = 0, maxFrames = 0;
        for (const auto& s : m_proj.stations) {
            const int n = 1 + (int)s.frames.size();
            if (n > 1) ++multi;
            maxFrames = std::max(maxFrames, n);
        }
        QString msg = tr("已添加 %1 个站位").arg(added);
        if (multiFrame && multi)
            msg += tr("（其中 %1 个站位含多帧，最多 %2 帧/站）").arg(multi).arg(maxFrames);
        QMessageBox::information(this, tr("导入"), msg);
    }
}

void DataPage::importPoses()
{
    if (m_syncCfg) m_syncCfg();
    const QString f = QFileDialog::getOpenFileName(this, tr("选择位姿文件"), QString(),
        tr("位姿 (*.csv *.txt);;全部 (*.*)"));
    if (f.isEmpty()) return;
    const double unitScale = m_proj.cfg.lengthUnitMm ? 0.001 : 1.0;
    auto res = hc::loadPoses(f.toStdWString(), m_proj.cfg.poseFmt, unitScale);
    if (!res.ok) {
        QMessageBox::warning(this, tr("位姿导入失败"), QString::fromStdString(res.error));
        return;
    }
    if (res.poses.size() != m_proj.stations.size()) {
        const auto btn = QMessageBox::question(this, tr("数量不匹配"),
            tr("位姿 %1 条, 站位 %2 个, 按序配对到较少的一方?").arg((int)res.poses.size()).arg((int)m_proj.stations.size()),
            QMessageBox::Yes | QMessageBox::No);
        if (btn != QMessageBox::Yes) return;
    }
    const size_t n = std::min(res.poses.size(), m_proj.stations.size());
    for (size_t i = 0; i < n; ++i) {
        m_proj.stations[i].robotPose = res.poses[i];
        m_proj.stations[i].hasPose = true;
        m_proj.stations[i].poseRaw = QString::fromStdString(res.rawLines[i]);
    }
    reload();
}

void DataPage::detectAll()
{
    // 兜底同步: 不依赖导航信号, 检测前把配置页当前 UI 写回工程
    if (m_syncCfg) m_syncCfg();
    int ok = 0, fail = 0, nMulti = 0;
    double sumDev = 0;
    // 诊断: 实际使用的检测参数(核对 UI 配置是否同步到工程)
    const auto& b = m_proj.cfg.board;
    QString diag = tr("[参数] 板型: %1, %2x%3, 边长/圆心距 %4mm\n")
                       .arg(b.type == hc::BoardType::Chessboard ? tr("棋盘格") : tr("圆点阵"))
                       .arg(b.cols).arg(b.rows).arg(b.spacing, 0, 'f', 2);
    for (auto& st : m_proj.stations) {
        st.features.clear();
        st.detectOk = false;
        st.framesUsed = 0;
        st.frameDevPx = 0.0;
        // 收集本站所有帧(首帧 + 附加帧)
        std::vector<QString> allFrames;
        if (!st.imagePath.isEmpty()) allFrames.push_back(st.imagePath);
        for (const auto& f : st.frames) allFrames.push_back(f);
        if (allFrames.empty()) { ++fail; continue; }
        // 逐帧检测
        std::vector<std::vector<cv::Point2f>> perFrame;
        for (const auto& f : allFrames) {
            cv::Mat img = imreadW(f, cv::IMREAD_GRAYSCALE);
            if (img.empty()) continue;
            std::vector<cv::Point2f> pts;
            if (hc::detectBoard(img, m_proj.cfg.board, pts) && !pts.empty())
                perFrame.push_back(std::move(pts));
        }
        if (perFrame.empty()) { ++fail; continue; }
        // 一致性校验: 帧间特征数必须一致(否则不参与平均)
        const size_t np = perFrame[0].size();
        std::vector<std::vector<cv::Point2f>> used;
        for (auto& p : perFrame)
            if (p.size() == np) used.push_back(p);
        if (used.empty()) { ++fail; continue; }
        // 逐特征平均 + 偏差统计
        st.features.assign(np, cv::Point2f(0.f, 0.f));
        for (const auto& p : used)
            for (size_t k = 0; k < np; ++k)
                st.features[k] += p[k];
        for (auto& q : st.features) q *= 1.0f / (float)used.size();
        double maxDev = 0;
        for (const auto& p : used)
            for (size_t k = 0; k < np; ++k)
                maxDev = std::max(maxDev, (double)cv::norm(p[k] - st.features[k]));
        st.framesUsed = (int)used.size();
        st.frameDevPx = maxDev;
        st.detectOk = true;
        ++ok;
        if (used.size() > 1) { ++nMulti; sumDev += maxDev; }
    }
    reload();
    QString msg = diag + tr("成功 %1, 失败 %2").arg(ok).arg(fail);
    if (nMulti > 0)
        msg += tr("\n多帧平均: %1 个站位, 平均帧间最大偏差 %2 px（噪声约降为 1/√N）")
                   .arg(nMulti).arg(sumDev / nMulti, 0, 'f', 3);
    QMessageBox::information(this, tr("检测完成"), msg);
}

QImage DataPage::cvToQImage(const cv::Mat& mat) const
{
    if (mat.channels() == 3) {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        return QImage(rgb.data, rgb.cols, rgb.rows, (int)rgb.step, QImage::Format_RGB888).copy();
    }
    return QImage(mat.data, mat.cols, mat.rows, (int)mat.step, QImage::Format_Grayscale8).copy();
}

void DataPage::currentStationChanged(const QModelIndex& cur)
{
    const int row = cur.isValid() ? cur.row() : -1;
    if (row < 0 || row >= (int)m_proj.stations.size()) return;
    const auto& st = m_proj.stations[row];
    if (st.imagePath.isEmpty()) {
        m_preview->setPlaceholder(st.cloudPath.isEmpty() ? tr("无图像")
                                                         : tr("点云: ") + st.cloudPath);
        return;
    }
    cv::Mat img = imreadW(st.imagePath);
    if (img.empty()) { m_preview->setPlaceholder(tr("无法读取图像")); return; }
    hc::drawBoard(img, st.features, st.detectOk);
    m_preview->setImage(cvToQImage(img));
}
