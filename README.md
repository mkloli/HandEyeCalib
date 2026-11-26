# HandEyeCalib

高精度机器人手眼标定软件（Windows / VS2022）：Tsai·Park·Horaud 三解 + 鲁棒平差 + 联合光束法平差，算法库与界面分离。

## 功能特性

- **三种闭式解**：Tsai、Park、Horaud 并行求解，便于交叉验证
- **鲁棒全局平差**：全连接增量对 + LM 优化（Cauchy 核），逐图/逐站剔粗差
- **不确定性评估**：留一法（LOO）给出各向不确定度，站位级粗差剔除
- **联合光束法平差（JointBA）**：稀疏雅可比，同时优化手眼矩阵与标定板位姿
- **多构型支持**：眼在手上（eye-in-hand）/ 眼在手外（eye-to-hand）、4 轴 SCARA 锁定旋转平面标定
- **标定板**：棋盘格与圆点板（含偏心透视校正）、2D/3D 双路径（3D 需深度或点云）
- **点序自检**：90°/180°/镜像自动校验，避免错序导致的伪高精度
- **工程文件**：`.hec` / `.json`，兼容 v1.x；报告导出 HTML / CSV
- **算法 SDK 化**：`hccore.dll` 无 Qt 依赖，可嵌入其他系统

## 架构

```
HandEyeCalib/
├─ hccore/                    算法动态库（C++17，OpenCV + Eigen，无 Qt 依赖）
│  ├─ include/hccore/         公共头文件
│  ├─ src/                    实现
│  └─ tests/hccore_tests.cpp  单测（手写 cl 编译，返回值为失败数）
├─ ElaUI/                     界面程序（Qt 5.14 + ElaWidgetTools）
│  ├─ ela_include/            ElaWidgetTools 头文件与图片/字体资源本地副本（有修改，见第三方声明）
│  ├─ *.cpp / *.h             主窗口与六步页面
│  ├─ ElaUI.sln               VS 解决方案
│  └─ ElaUI.vcxproj
├─ LICENSE                    Apache License 2.0
├─ THIRD-PARTY-NOTICES.md     第三方组件许可
└─ README.md
```

- **hccore**：纯算法库，输出 `hccore.dll` + `hccore.lib`，消费者只需头文件与库即可调用。
- **ElaUI**：ElaWindow + 导航栏六步界面，链接 `hccore.lib` 与 `elawidgettools.dll`，控件全部 Ela 化。

## 构建

### 依赖

| 依赖 | 版本 | 说明 |
| --- | --- | --- |
| Visual Studio | 2022（v143，x64） | 两个工程均为 VS2022 工程 |
| Qt | 5.14.2 msvc2017_64 | 仅 ElaUI 需要 |
| OpenCV | 3.4.4（`opencv_world344`） | hccore 与 ElaUI 均需要 |
| Eigen | 3 | 头文件库 |
| ElaWidgetTools | 上游预编译库 | 需自行编译或获取 `elawidgettools.lib/.dll` |

### 配置第三方路径

两个 `.vcxproj` 的 `UserMacros` 里定义了 `QTDIR`、`OPENCV_DIR`、`EIGEN_DIR`、`ELA_DIR`，
写法为**环境变量优先、缺省回落到作者本机路径**：

```xml
<!-- 环境变量未设置时才使用默认值 -->
<QTDIR Condition="'$(QTDIR)'==''">Qt msvc2017_64 安装目录（仓库中为作者本机路径）</QTDIR>
```

两种改法任选其一：

1. 直接改 `UserMacros` 里的默认值为本机路径；
2. 保留工程文件不动，设置同名环境变量（`QTDIR`、`OPENCV_DIR`、`EIGEN_DIR`、`ELA_DIR`），
   环境变量会覆盖默认值——适合多机共享同一份工程。

### 编译（VS2022 x64 Release）

先编 hccore，再编 ElaUI（ElaUI 链接 `hccore/x64/Release/hccore.lib`）：

```bat
msbuild hccore\hccore.vcxproj /p:Configuration=Release /p:Platform=x64
msbuild ElaUI\ElaUI.vcxproj  /p:Configuration=Release /p:Platform=x64
```

产物：`hccore\x64\Release\hccore.dll`、`ElaUI\x64\Release\ElaUI.exe`。
运行 ElaUI 需要同目录（或 PATH）内有 `opencv_world344.dll`、`elawidgettools.dll` 与 Qt 运行库。

ElaUI 编译后会自动把 `ElaUI.exe` 与 `hccore.dll` 复制到 `ElaUI\release\`（该目录不入库）。

## 使用流程

界面按六步导航，从左到右依次完成：

1. **首页** — 新建 / 打开 / 保存工程（`.hec`）。
2. **相机与标定板配置** — 相机内参（或从文件导入）、标定板类型与参数、手眼构型。
3. **数据采集 / 导入** — 采集或批量导入标定图像与对应机器人位姿，支持 2D/3D 路径。
4. **手眼求解** — 选择闭式解（Tsai / Park / Horaud）与求解参数，得到初值。
5. **平差与粗差剔除** — LM 鲁棒平差、站位级粗差剔除、LOO 不确定度、JointBA。
6. **结果报告** — 查看残差与精度指标，导出 HTML 报告 / CSV。

## 发布版下载

预编译的 Windows x64 发布包（Qt/OpenCV 运行库齐全，解压即可运行）请从
[GitHub Releases](https://github.com/mkloli/HandEyeCalib/releases) 页面下载。

二进制不再纳入版本库，源码仓库只保留源代码与构建文件。

## 许可证

本项目以 [Apache License 2.0](LICENSE) 发布。
使用的第三方组件（ElaWidgetTools、Qt、OpenCV、Eigen、MSVC 运行库）许可见
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

## 致谢

- [ElaWidgetTools](https://github.com/Liniyous/ElaWidgetTools) — Fluent 风格 Qt 控件库，本项目界面基础
- [Qt](https://www.qt.io/) — 应用框架
- [OpenCV](https://opencv.org/) — 图像处理与标定
- [Eigen](https://eigen.tuxfamily.org/) — 线性代数
