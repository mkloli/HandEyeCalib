# 第三方组件声明

本项目（HandEyeCalib）以 **Apache License 2.0** 发布，见仓库根目录 `LICENSE`。
本项目使用了以下第三方组件，其许可条款一并列出。各组件版权归其各自作者所有，
本项目对它们的使用不改变其原有许可。

| 组件 | 版本 | 许可 | 使用方式 |
| --- | --- | --- | --- |
| ElaWidgetTools | 上游主干 | MIT | 界面框架，源码本地副本 + 预编译库 |
| Qt | 5.14.2 | LGPL-3.0 | 动态链接（Qt5Core/Qt5Gui/Qt5Widgets） |
| OpenCV | 3.4.4 | BSD-3-Clause（3-clause BSD） | 动态链接（opencv_world344.dll） |
| Eigen | 3 | MPL-2.0 | 头文件（仅编译期） |
| MSVC 运行库 | VS2022 (v143) | Microsoft 可再分发条款 | 随二进制分发 |

---

## 1. ElaWidgetTools — MIT

- 上游项目：<https://github.com/Liniyous/ElaWidgetTools>
- 许可：MIT License
- 本项目使用方式：
  - `ElaUI/ela_include/` 是 ElaWidgetTools 头文件与图片、字体资源的**本地副本，并经过修改**。
    具体修改：`stdafx.h` 增加了 `ELA_IMPORT` 分支，使消费者侧以 `dllimport` 方式链接
    `elawidgettools.dll`（否则 `staticMetaObject` 等数据符号会链接失败）。
  - 随发布包一同分发的 `elawidgettools.dll`，以及 `ElaUI/ela_include/Image/`、
    `ElaUI/ela_include/Font/` 中的图片与字体资源，均来自该项目。
  - 上述副本与修改按 MIT 条款保留原始版权声明，并在此声明已被修改。

### MIT License（全文）

```text
MIT License

Copyright (c) 2024 Liniyous

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Qt 5.14.2 — LGPL-3.0

- 上游项目：<https://www.qt.io/>
- 许可：GNU Lesser General Public License v3.0（LGPL-3.0）
- 许可全文：<https://www.gnu.org/licenses/lgpl-3.0.txt>
- 源码获取：<https://download.qt.io/archive/qt/5.14/5.14.2/submodules/>
  （本项目使用官方开源版 Qt 5.14.2，msvc2017_64 构建）

本项目以**动态链接**方式使用 Qt（`Qt5Core.dll`、`Qt5Gui.dll`、`Qt5Widgets.dll`、
`platforms/qwindows.dll` 等），未对 Qt 库本身做任何修改。分发二进制时：

- Qt 库以独立 DLL 文件随程序分发，不静态链接、不合并进可执行文件；
- 用户可自行用兼容的 Qt 5.14.2 库文件替换发布包中的 Qt DLL；
  也可按上述源码入口重新编译 Qt 后替换，程序无需重新编译即可运行；
- 上述替换权利是 LGPL-3.0 第 4 条（Combined Works）要求的必要条件，本项目不会对此加以限制。

Qt 是 The Qt Company 的商标。

---

## 3. OpenCV 3.4.4 — BSD-3-Clause

- 上游项目：<https://opencv.org/>
- 许可：3-clause BSD License（SPDX: `BSD-3-Clause`）
- 许可全文：<https://github.com/opencv/opencv/blob/3.4.4/LICENSE>
- 版权：Copyright (C) 2000-2019, Intel Corporation, all rights reserved;
  Copyright (C) 2009-2011, Willow Garage Inc.; 及其他贡献者。

本项目动态链接使用 `opencv_world344.dll`，未修改 OpenCV 源码。

---

## 4. Eigen 3 — MPL-2.0

- 上游项目：<https://eigen.tuxfamily.org/>
- 许可：Mozilla Public License 2.0（SPDX: `MPL-2.0`），另有部分文件为 BSD 许可
- 许可全文：<https://www.mozilla.org/en-US/MPL/2.0/>
- 版权：Copyright (C) 2008-2019, Eigen 项目作者。

Eigen 为纯头文件库，仅参与编译，不产生需要随二进制分发的独立组件；
其代码以模板形式内联进本项目产物，MPL-2.0 对文件级修改的源码公开义务在此情形下不触发，
本项目亦未修改 Eigen 源码。

---

## 5. MSVC 运行库 — Microsoft 可再分发条款

发布包中包含 `msvcp140.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`，
为 Microsoft Visual C++ 2022 运行库文件，按 Microsoft Visual Studio 许可协议中的
“可分发代码”（Distributable Code）条款随本程序二进制一同分发：

- 许可与条款：<https://visualstudio.microsoft.com/license-terms/>
- 运行库下载：<https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist>

---

## 6. 本项目自身

除上述第三方组件外的全部源代码（`hccore/`、`ElaUI/` 中非 `ela_include/` 部分）
版权归本项目作者所有，以 Apache License 2.0 授权：

```text
Copyright 2026 Li Mingkai (李明凯)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
```
