#pragma once
#include <ElaPushButton.h>
#include <ElaCheckBox.h>
#include <QWidget>
#include <QImage>
#include <opencv2/core.hpp>

class QListWidget;
class QLabel;
class ElaPushButton;
class QTableWidget;
class ElaCheckBox;
class ImageView;
struct CalibProject;

// 第3步: 数据采集/导入 —— 左站位列表 + 右检测预览 + 位姿表
class DataPage : public QWidget
{
    Q_OBJECT
public:
    explicit DataPage(CalibProject& proj, QWidget* parent = nullptr);
    void reload();       // 配置变化后重建

private slots:
    void importImages();
    void importPoses();
    void detectAll();
    void currentStationChanged(int row);

private:
    void showPreview(int row);
    QImage cvToQImage(const cv::Mat& mat) const;

    CalibProject& m_proj;
    QListWidget* m_list = nullptr;
    ImageView* m_preview = nullptr;   // 可缩放平移的图像预览
    ElaPushButton* m_detectBtn = nullptr;
    ElaCheckBox* m_multiFrameChk = nullptr;
    QTableWidget* m_poseTable = nullptr;
    QLabel* m_hint = nullptr;
};
