#pragma once
// 工程文件(JSON)保存/加载 + HTML/CSV 报告导出
#include "ProjectData.h"
#include <QString>

namespace hc {

bool saveProject(const CalibProject& proj, const QString& path);
bool loadProject(CalibProject& proj, const QString& path, QString* err = nullptr);

bool exportReport(const CalibProject& proj, const QString& htmlPath);
bool exportCsv(const CalibProject& proj, const QString& csvPath);

} // namespace hc
