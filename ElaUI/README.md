# HandEyeCalib v2.0 (Ela)

高精度机器人手眼标定软件 · 全新架构版本：算法库 (hccore.dll) + Ela 风格界面 (ElaUI)。

开发人：李明凯

## 架构

- **hccore/** — 算法动态库 (独立工程, 无 Qt 依赖, OpenCV3.4 + Eigen3)
  - `include/hccore/` 公共头文件, 消费者通过 头文件 + hccore.lib + hccore.dll 调用
  - Tsai/Park/Horaud 三解、全连接增量对、LM 鲁棒平差 (Cauchy 核)、站位级粗差剔除、
    LOO 不确定度、联合光束法平差 (JointBA)、4 轴 SCARA 锁定旋转平面标定、
    棋盘格/圆点板检测 (含偏心透视校正)、2D/3D 双路径、多种位姿格式
- **ElaUI/** — ElaWidgetTools 界面工程
  - ElaWindow + NavigationBar 六步导航 (首页/配置/采集/求解/平差/报告)
  - 页面控件 Ela 化: PushButton/CheckBox/ComboBox/SpinBox/TableView/ListView/PlainTextEdit
  - `ela_include/` 为 Ela 头文件本地副本 (stdafx.h 增加 ELA_IMPORT 分支)

## 发布版

`ElaUI/release/` 目录为完整发布包 (Release|x64 产物 + 全部运行库), 拷整个目录到目标机
双击 ElaUI.exe 即可运行, 无需安装 Qt/OpenCV/VS。重新编译后需把 `ElaUI/x64/Release/ElaUI.exe`、
`hccore/x64/Release/hccore.dll` 覆盖过去 (pdb 不发布)。

发布包关键依赖: hccore.dll (算法) / elawidgettools.dll (界面库) / Qt5×3 / opencv_world344 /
platforms\qwindows.dll / avatar.png (名片头像, 随 exe 同目录) / MSVC 运行库×3。

## 编译

VS2022 + Qt 5.14.2 (msvc2017_64) + OpenCV 3.4.4 + Eigen3 + ElaWidgetTools 预编译库,
路径在各 vcxproj 的 UserMacros 里, 按机器调整后:

```
msbuild ElaUI\ElaUI.vcxproj /p:Configuration=Release /p:Platform=x64
```

(ElaUI 工程引用 hccore 的 include/lib, hccore 可单独先编)

## 使用

六步流程: 首页 → 相机与标定板配置 → 数据采集/导入 → 手眼求解 → 平差与粗差剔除 → 结果报告。
工程文件 (.hec/.json) 兼容 v1.x。详细算法说明见各头文件注释。

## 与 v1.x 的区别

- 算法与界面彻底分离, 算法可作为独立 SDK 嵌入其他系统
- 界面全面重写为 Ela (Fluent) 风格
- 算法包含 v1.x 全部修复 (含 2026-10-25 LM 更新步 head/tail 互换修复)
