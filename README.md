# HandEyeCalib 高精度机器人手眼标定软件

## 概述

支持 3-6 轴机械臂（可自选有效轴）的手眼标定，包含眼在手上（Eye-in-Hand）与眼在手外（Eye-to-Hand）两种模式，支持棋盘格与对称圆点阵两种标定板，2D 面阵相机与 3D 结构光相机（点云-像素对齐）双路径，Tsai/Park/Horaud 三闭式解交叉验证 + LM 联合平差 + 自动粗差剔除。

## 环境

- Windows x64，VS2022（v143 工具集，C++17）
- Qt 5.14.2 msvc2017_64（`D:\lmk\software\Qt\5.14.2`）
- OpenCV 3.4.4（`D:\lmk\software\opencv344\opencv\build`）
- Eigen3（`D:\lmk\software\eigen3`）

## 构建

1. 双击打开 `HandEyeCalib.sln`
2. 选 Release | x64，生成
3. 运行时依赖已部署在 `x64\Release`（Qt5Core/Qt5Gui/Qt5Widgets.dll、platforms\qwindows.dll、styles\qwindowsvistastyle.dll、opencv_world344.dll）；若换了机器重新部署，从 Qt bin 目录拷 DLL 即可

moc/rcc 由 vcxproj 内自定义构建步骤驱动（Qt bin 路径写在工程的 UserMacros），无需 Qt VS Tools。

## 使用流程（六步向导）

1. **新建工程**：工具栏「新建工程」→「保存工程」指定 `.hec` 文件位置（工程随时可保存/重开，数据全保留）
2. **相机与标定板配置**：
   - 标定模式：眼在手上（相机装法兰）/ 眼在手外（相机固定）
   - 相机类型：2D 面阵（需内参，可自动标定）/ 3D 结构光（点云与像素一一对应）
   - 板型：棋盘格（内角点数 NxM、格边长）/ 对称圆点阵（NxM、圆心距、圆直径、Blob 参数）
   - 有效轴：3-6 轴按需勾选
   - 位姿格式：RPY(deg/rad，旋转序 XYZ/ZYX/ZXZ、静轴/动轴)、四元数(x,y,z,qw,qx,qy,qz 或 x,y,z,qx,qy,qz,qw)、4×4 矩阵
   - 长度单位：mm（默认）/ m
3. **数据采集/导入**：
   - 「导入图片/点云」：2D 选图片（≥10 张不同姿态，旋转覆盖 ≥30°）；3D 选点云（PLY/PCD，自动配同名图片）
   - 「导入位姿CSV」：每行一个位姿，数值用空格/逗号分隔，`#` 为注释；与站位按顺序配对
   - 「全部检测」：逐张检测标定板特征，列表显示 OK/失败，点站位看叠加预览
4. **手眼求解**：「求解手眼」一键完成（2D 模式站位 ≥5 时自动先标内参）→ 查看三解一致性、可观测性评估、逐对残差
5. **平差与粗差剔除**：「平差与粗差剔除」→ 自动迭代剔除粗差站位并重解，残差表中标红；结果矩阵即时刷新
6. **结果报告**：查看/复制手眼矩阵（随全局单位 mm/m）、RPY、四元数；导出 HTML 报告（含内参、矩阵、姿态、站位明细）与 CSV

## 位姿 CSV 格式示例

RPY(deg, XYZ 静轴, mm):
```
# x y z rx ry rz
420.5 -30.2 610.0 178.2 0.1 -45.0
...
```

四元数(w-first, m):
```
0.512 0.331 -0.102 0.789 0.512 0.331 -0.102
...
```

## 核心算法

- **AX=XB 增量构造**：Aᵢ = Gᵢ₋₁⁻¹·Gᵢ，Bᵢ = Cᵢ₋₁·Cᵢ⁻¹（G=机器人位姿，C=相机看板的位姿）；眼在手外对机器人位姿取逆后走同一接口
- **Tsai-Lenz**：旋转轴最小二乘 + Rodrigues 重建 + 平移线性 LSQ
- **Park**：旋转轴外积矩阵 SVD（Rx = U·Vᵀ）
- **Horaud（非线性精化）**：Log(RbᵀRᵀRaR) 旋转对数残差 + 平移残差（deg/mm 统一量纲），高斯牛顿 + 步长减半线搜索 + 仅接受代价下降
- **平差（Refiner）**：全体增量对联合 LM，Cauchy 鲁棒核（自动核尺度=初值残差中位数×2），粗差阈值=中位数×4，迭代剔除至无新粗差，干净子集闭式解重跑防初值污染
- **3D 路径**：organized 点云按亚像素特征坐标采样（5×5 窗口反距离加权 + 局部平面投影压深度量化噪声）→ Umeyama + GN 精化得板位姿
- **可观测性**：相邻位姿旋转轴 SVD 条件数 + 旋转覆盖角，退化时提示缺旋转方向

## 已验证精度（仿真）

- 无噪声：三解 0.0000°/0.0000mm 精确重建
- σ=0.1mm/0.03° 位姿噪声、15 站位：旋转误差 <0.001°，平移 0.1~0.4mm
- 2-3 个粗差站（10mm/5°）：自动剔除后恢复 0.01~0.06°/0.15~0.3mm

## 目录结构

```
HandEyeCalib/
├─ core/            算法层(无Qt): PoseConvert/BoardDetector/IntrinsicsSolver/
│                   HandEyeSolvers/HandEyeRefiner/CloudSampler/PoseLoader
├─ io/              ProjectIO(工程JSON/HTML/CSV)
├─ ui               MainWindow/ConfigPage/DataPage/SolvePage/RefinePage/ReportPage/ThemeManager
├─ themes/          light.qss / dark.qss
└─ resources.qrc
sim/                算法仿真验证程序(独立编译, 不入库)
```

## 已知限制

- 圆点板 2D 路径的偏心误差未做透视校正（3D 路径无此问题）
- 相机实时采集未接（ICamera 接口预留），当前全离线导入
- 拒绝阈值自动模式对密集相邻粗差（≥3 连续坏站）可能漏检

## Git ˵��
- Զ��: github.com/mkloli/HandEyeCalib (private)
- ���������� github.com ���ߴ��� http://127.0.0.1:8888 (api.github.com ��ֱ��); git push �� CONNECT aborted, �� API ͨ���ϴ�

