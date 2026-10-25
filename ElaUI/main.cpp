#include "MainWindow.h"
#include <QApplication>

int main(int argc, char* argv[])
{
    QApplication a(argc, argv);
    a.setOrganizationName("HandEyeCalib");
    a.setApplicationName("HandEyeCalibEla");

    MainWindow w;
    w.show();
    return a.exec();
}
