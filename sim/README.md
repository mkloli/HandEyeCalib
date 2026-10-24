# sim —— 算法验证用例

本目录只保留**可重复运行的回归用例**，每个用例一个独立 `main`，由 `run_regression.ps1`
统一编译运行。历史上的探索性一次性脚本（GN/Jacobian 调试、符号推导、各类中间试验）
已删除，结论已固化进算法实现与 README，脚本仍可在 git 历史里找回。

## 目录

```
sim/
├─ regression/          回归用例源码(每个一个 main)
├─ build/               编译产物(exe/obj/静态库), 不入库
└─ run_regression.ps1   编译 + 运行 + 汇总(任一失败返回非 0)
```

## 用法

```powershell
# 全量(核心库只编一次, 之后每个用例只需链接, 全量约 2 分钟)
powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1

# 只跑指定用例
powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1 -Only sim_idxmap,sim_ecc_gui
```

脚本用 VS2022 的 `cl` 现场编译：算法层源码(`HandEyeCalib/core`)先编成静态库
`sim\build\hccore.lib`，各用例再链接它；运行时从 OpenCV 安装目录找
`opencv_world344.dll`。

> `run_regression.ps1` 请保持**纯 ASCII**：Windows PowerShell 5.1 按 ANSI 读取 .ps1，
> 文件里出现 UTF-8 中文会导致解析错误。

## 用例一览

| 用例 | 验证内容 |
|---|---|
| `sim_h1h2` | 锁定旋转模式的粗差剔除（`rejectOutliersFixedRotation`：精确命中坏站、final 旋转不偏离 Rfixed）+ 位姿-图像错位自检（`checkPoseAlignment`：正确配对不误报、错位 +1 站检出且方向正确） |
| `sim_m1m4` | 第4步鲁棒链路（闭式→平差→站位级剔除，坏站 2.46→0.10mm）+ LOO 不确定度（95% 区间覆盖真值误差、站多 σ 小、<6 站不估计） |
| `sim_m2m3` | 非破坏性剔除语义（excluded 跳过求解、剔除坏站 3.07→0.11mm）+ BA 机器人位姿修正（0.594→0.113mm，修正量与注入噪声吻合、dG 统计合理） |
| `sim_ecc_gui` | 圆点板偏心校正走 `circleRadiusMeters()` 统一入口；断言正确半径优于不校正、且优于"直径当半径"旧错法 |
| `sim_idxmap` | 站位索引映射：一站检测失败 + 一站粗差，断言剔除结果还原到正确原始站位、残差表增量对映射正确 |
| `sim_3dpath` | 3D 路径：刚体精化从扰动初值收敛、`umeyama` 初值方向、每站独立点云加载 |
| `sim_ecc` | 圆点板偏心校正（合成透视观测，校正前后位姿误差对比） |
| `sim_allpairs` | 全连接增量对 vs 链式增量对精度（含 4 轴 SCARA 退化构型、少站位场景） |
| `sim_reject` | 粗差站位识别与剔除后重解（命中情况 + 精度恢复） |
| `sim_multiframe` | 同站多帧平均的端到端收益（不同机器人位姿噪声下） |
| `sim_noise` | 噪声下的求解精度 + 眼在手外对偶路径 |
| `sim_lockrot` | 4 轴 SCARA 锁定相机旋转、只解平移（可观测子空间精度 vs 全 6DOF 垃圾值） |
| `sim_roundtrip` | 位姿格式往返一致性（RPY/四元数/4×4 矩阵，以"矩阵等价"为判据） |
| `sim_ident` | AX=XB 恒等式自检：由真值构造 G/C，手工算 A/B 验证 A·X == X·B |
| `sim_handeye` | 端到端手眼求解精度（无噪声时应精确重建） |
| `sim_ba` | 联合光束法平差 vs 分段法对比 |
| `sim_ba2` | 内参初值带误差时，联合 BA 的收益场景 |

新增用例时请遵循：`main` 返回 0 表示通过、非 0 表示失败（脚本据此汇总），
并在上面这张表里补一行。

## 已知设计取舍

- **错位自检的判定门槛**：`suspicious() = bestDelta≠0 且 baseRms > 2×bestRms`。
  错位数据下所有偏移的残差都可能很大（如错位 +1 时 best 仍可能上百 mm），自检只负责
  指出"相对更优的偏移方向"，弹窗里同时展示全部 5 个偏移的 rms 供人工判断。
- **锁定旋转模式的粗差剔除**只看平移残差（旋转残差恒为 0，无判别力）；
  `final` 报告不做全 6DOF 精化。
