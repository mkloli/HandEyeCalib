#pragma once
#include <QWidget>
#include <QImage>
#include <opencv2/core.hpp>
#include <ElaListView.h>
#include <ElaTableView.h>
#include <ElaPushButton.h>
#include <ElaCheckBox.h>
#include <ElaText.h>
#include <QStringListModel>
#include <QStandardItemModel.h>
#include <functional>

class ImageView;
struct CalibProject;
struct CalibProject;

// 第3步: 数据采集/导入 —— 左站位列表 + 右检测预览 + 位姿表
class DataPage : public QWidget
{
    Q_OBJECT
public:
    explicit DataPage(CalibProject& proj, QWidget* parent = nullptr);
    void reload();       // 配置变化后重建
    void setSyncHook(std::function<void()> fn) { m_syncCfg = std::move(fn); } // 检测前兜底同步配置

private slots:
    void importImages();
    void importPoses();
    void detectAll();
    void currentStationChanged(const QModelIndex& cur);

private:
    void showPreview(int row);
    QImage cvToQImage(const cv::Mat& mat) const;

    CalibProject& m_proj;
    ElaListView* m_list = nullptr;
    QStringListModel* m_listModel = nullptr;
    ImageView* m_preview = nullptr;   // 可缩放平移的图像预览
    ElaPushButton* m_detectBtn = nullptr;
    ElaCheckBox* m_multiFrameChk = nullptr;
    ElaTableView* m_poseTable = nullptr;
    QStandardItemModel* m_poseModel = nullptr;
    ElaText* m_hint = nullptr;
    std::function<void()> m_syncCfg;
};
