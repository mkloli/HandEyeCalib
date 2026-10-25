#include "MainWindow.h"
#include <ElaApplication.h>
#include <QApplication>

int main(int argc, char* argv[])
{
    QApplication a(argc, argv);
    a.setOrganizationName("HandEyeCalib");
    a.setApplicationName("HandEyeCalibEla");

    eApp->init(); // 加载 ElaAwesome 图标字体等全局资源(必须在创建窗口前调用)

    MainWindow w;
    w.show();
    return a.exec();
}
