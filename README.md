<p align="center">
  <img src="./docs/icon.svg" width="168" alt="ShadowVox">
</p>

<h1 align="center">ShadowVox</h1>

<p align="center">跟着原唱修音，把自己的演唱混进伴奏。</p>

<p align="center">
  <a href="https://github.com/AngleNaris/ShadowVox/releases/latest"><img alt="最新 Release" src="https://img.shields.io/github/v/release/AngleNaris/ShadowVox?style=for-the-badge&amp;color=ad2b63&amp;labelColor=211823"></a>
  <img alt="Windows 10 和 11，x64" src="https://img.shields.io/badge/Windows-10%20%7C%2011-e59ab7?style=for-the-badge&amp;labelColor=211823">
  <img alt="音频处理在本机运行" src="https://img.shields.io/badge/Audio-Local-e59ab7?style=for-the-badge&amp;labelColor=211823">
  <a href="./LICENSE"><img alt="许可证：AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-ad2b63?style=for-the-badge&amp;labelColor=211823"></a>
</p>

<p align="center">
  <a href="https://github.com/AngleNaris/ShadowVox/releases/latest"><strong>下载 Windows 版</strong></a>
  &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a>
  &nbsp;·&nbsp;
  <a href="#从源码运行">从源码运行</a>
  &nbsp;·&nbsp;
  <a href="#文档导航">开发文档</a>
</p>

<p align="center">
  <img src="./docs/workbench.png" width="820" alt="ShadowVox 工作台，显示成品波形、两块参数面板和混音推子">
</p>

---

## 这是什么

ShadowVox 是一个本地运行的歌声修音工作台（当前源码版本 `9.7.1`）。把演唱干声和带原唱的原曲导入同一个窗口，软件会从原曲分离伴奏，以原唱为参考校正节奏和音高，再将你的演唱混进伴奏。处理在本机完成，录音无需上传。

<table>
  <tr>
    <td width="33%" valign="top"><b>干声清理与 VST3</b><br>分离录音中混入的伴奏，修复明显削波并减轻底噪；支持挂载第三方 VST3 插件替换削波、压缩或去齿。</td>
    <td width="33%" valign="top"><b>多语种修音与对齐</b><br>默认自动识别语种：中文自动切换 HubertFA 音素平滑对齐，英/日/韩及混唱走 Whisper 词句与声学匹配，支持 `.lrc` 与跨八度跟唱。</td>
    <td width="33%" valign="top"><b>人声 EQ 与母带</b><br>内置 8 套曲风预设、独立五段人声 EQ（含低频质感保护与实时频响曲线），伴奏 M/S 避让，成品统一校准响度与真峰值。</td>
  </tr>
  <tr>
    <td valign="top"><b>同位置实时预览</b><br>在修音前、局部草稿和成品之间无缝切换，调整人声 EQ 或参数实时试听；支持等响与差值监听。</td>
    <td valign="top"><b>批量与分轨</b><br>通过 CLI 批量处理多条干音，支持导入和导出独立分轨。每次导出保存独立版本。</td>
    <td valign="top"><b>实时监视与战报导出</b><br>分析页随播放 60fps 实时追踪音准拉回、入点偏差与前后 24 频段频谱；支持参数详情弹窗、离线 HTML 与 1080×1440 PNG 分享图。</td>
  </tr>
</table>

## 快速开始

Windows 10／11 x64 用户可从 [GitHub Release](https://github.com/AngleNaris/ShadowVox/releases/latest) 下载单文件便携版（如提供分卷 `.7z.001`…，放到同一目录后用 7-Zip 打开 `.001` 解压运行）。同页的 `.sha256` 文件可用于校验解压后的 EXE。

1. 选择带原唱的原曲和自己的演唱干声。干声混入伴奏时，打开「含伴奏」。
2. 选好输出目录，按需调整修正、美化、融合、人声比例、母带密度与「人声 EQ」，或直接套用曲风预设。点击 **VOX!**。
3. 在播放器对比修音前、实时草稿和成品，切到分析页随播放实时查看音准修正与频谱变化；需要保存静态战报时点击「导出分享图」。输出目录会自动保存 WAV 和离线报告。

在「设置 → 歌声语种」选择演唱语言，默认「自动识别」，也可手动指定普通话、英语、日语或韩语。自动识别会先快速探测有声段落语种：中文歌曲自动使用 HubertFA 音素对齐（自动跳过长前奏/间奏静音、剔除孤立坏锚点、平滑句内变时速率并保留高置信度重复副歌），外语及混唱使用离线 Whisper 词句与声学匹配。

可在「原曲」旁选择或拖入同一版本的 `.lrc`。逐行歌词帮助限定原唱的搜索范围，时间仍取自音频。更换原曲会清除已选歌词。歌词无法读取或匹配证据不足时自动回退，报告会显示实际使用情况。

「设置 → 保存选项」可额外保存原唱人声、原曲伴奏，以及保留人声效果的处理后独立轨。额外音轨与成品使用同一版本号。处理后人声与成品对齐，包含混响和延时。全曲母带作用于成品。

声音处理区可在「简洁」与「精细」之间切换。精细视图将两个大方框各自原位四分，显示 16 条独立调节轴。精调后切回简洁，联动轴显示最接近的力度并保留精调值；主动调整一条联动轴才会重新计算该组参数。

点击「声音处理」标题栏的 **「人声 EQ」** 可打开独立五段人声均衡器（`低频 160 Hz` / `质感 350 Hz` / `中频 1.2 kHz` / `清晰 3.2 kHz` / `空气 8.5 kHz`，范围 `-6 ~ +6 dB`），支持直接拖拽实时 biquad 频响曲线节点与一键切换 5 套常用人声预设（含「厚实质感」「温暖男声」「清亮通透」「贴耳人声」）。提升低频时会自动放宽内置低切保护并抑制过度削低，调整结果支持实时草稿试听、预设槽保存及报告参数记录。

「曲风」菜单提供八套独立配方，并显示各自的听感摘要。选择「切回手动调节」可继续使用之前的手动参数。九个编号槽可保存手动方案、精调值与人声 EQ。

分析页采用一屏零滚动实时监视布局：上方随播放实时滚动显示原唱、修音前与修正后音高曲线及入点标记（支持点击/拖拽定位与 6s / 12s / 24s 跨度切换）；下方左侧显示瞬时音名、前后音分偏差、拉回量与全曲中位汇总，右侧实时绘制 24 频段处理前后频谱对比。点击「参数详情」可弹窗查看完整处理记录与参数，点击「导出分享图」生成 1080×1440 声音改造战报 PNG。

在「设置 → VST3 插件」添加效果插件后，可以为削波修复、人声压缩或去齿选好插件，再用各环节的「内置 / 插件」开关切换。切回内置会保留已选插件和参数。点击列表里的打开按钮进入原生界面，关闭时保存参数。实时草稿与正式导出都会使用当前配置，成品报告会列出实际调用的插件。

## 从源码运行

### 前置系统工具

- **Windows 10 / 11 x64**
- **Python 3.13**（主程序运行与打包环境）
- **FFmpeg**（推荐 `winget install Gyan.FFmpeg`，打包时需要随附 `LICENSE`）
- **Visual Studio Build Tools**（勾选「使用 C++ 的桌面开发」，用于编译 Signalsmith 渲染助手）
- **Python 3.12**（用于构建独立的 DeepFilterNet3 AI 降噪子程序；若直接拷贝离线依赖包则无需安装）

### 安装依赖与一键补齐

除上述系统工具外，离线 AI 模型、ZL VST3 插件、Signalsmith 渲染助手和 DeepFilterNet3 降噪助手均可通过仓库脚本自动补齐：

```powershell
# 1. 创建 Python 3.13 虚拟环境并安装依赖（推荐先装 CPU 版 PyTorch 控制体积）
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-desktop.txt

# 2. 自动补齐离线模型、ZL VST3 插件、Signalsmith 助手与降噪助手
.venv\Scripts\python.exe tools\setup_env.py --install

# 3. 核对全部运行与打包依赖状态
.venv\Scripts\python.exe tools\setup_env.py --check

# 4. 启动桌面工作台
.venv\Scripts\python.exe desktop.py
```

详细依赖矩阵、SHA-256 校验值及内网离线交接打包方式见[依赖清单与自动补齐说明](./docs/DEPENDENCIES.md)。

### 命令行用法

```powershell
# 单曲（与桌面工作台相同参数映射与版本化输出）
python run.py desktop 干音.wav 原曲.wav --lyrics 原曲.lrc -o out
python run.py desktop dry.wav original.wav --alignment-language ja --lyrics original.lrc -o out

# 导入已有分轨（跳过原曲分离，原唱和伴奏须同一起点）
python run.py desktop 干音.wav --reference-vocal 原唱人声.wav --instrumental 伴奏.wav -o out
python run.py batch 干音1.wav 干音2.wav --reference-vocal 原唱人声.wav --instrumental 伴奏.wav -o out

# 查看全部参数
python run.py desktop --help
python run.py batch --help
```

CLI 的 `--alignment-language` 接受 `zh`、`en`、`ja`、`ko` 和 `auto`。`batch --manifest` 每条记录可用 `alignment_language` 覆盖批次默认语种，用 `lyrics_path` 指定相对于清单的 LRC。参考音频可用 `song` 指定原曲，也可用 `reference_vocal` 和 `instrumental` 指定分轨。更多用法见[桌面与 CLI 文档](./docs/desktop-v1.md#gui-与-cli-覆盖核对)。

## 文档导航

- **[开发者交接与维护指南](./docs/DEVELOPER.md)**：系统架构、模块地图、测试体系、单文件打包与发布验收流程、交接待决事项。
- **[依赖清单与自动补齐说明](./docs/DEPENDENCIES.md)**：Git 内置 / 脚本自动补齐 / 系统安装依赖全景表与离线交接方案。
- **[音频处理流程图解](./docs/algorithm.html)**：本地浏览器可打开的可视化处理链路说明。
- **[版本实施与验收记录](./docs/desktop-v1.md)**：历史版本迭代、算法边界与验收数据记录。
- **[第三方组件与许可说明](./THIRD_PARTY.txt)**：模型权重、运行时和音频插件的来源与许可约束。

## 许可与第三方组件

ShadowVox 本项目源代码采用 **[GNU Affero General Public License v3.0 (AGPL-3.0)](./LICENSE)** 开源许可。

> **重要说明（代码许可与第三方模型权重分离）**：
> - `LICENSE`（AGPL-3.0）仅适用于 ShadowVox 本项目的原创源代码，符合项目进程内集成的强传染性开源组件（`ZL Compressor / ZL Limiter` 的 AGPL-3.0、`Pedalboard / Parselmouth` 的 GPL-3.0，经双方第 13 条兼容组合）以及 `PySide6`（LGPL-3.0）、`HubertFA`（Apache-2.0）等开源协议要求。
> - 本项目所依赖的**第三方组件与预训练模型权重各自独立适用其原始许可**，不受本项目 AGPL-3.0 覆盖；其中包含带非商业限制的 `PC-NSF-HiFiGAN` 权重（CC BY-NC-SA 4.0）以及再分发授权待上游确认的 `DeepFilterNet3` 权重。如需公开发布整合包或商用，请务必先行核对[第三方组件说明](./THIRD_PARTY.txt)。

版权所有 © 2026 **繁星之子卡萨蒂亚**。

运行 `shadowvox audition BEFORE.wav AFTER.wav NEW.wav --track delta --equal-loudness` 导出与工作台相同的等响差值信号；track 也可选 before 或 after。desktop 与 batch 命令支持可重复的 `--fine KEY=VALUE`、`--eq BAND=DB`、原始分轨及处理后干音导出。用 `--use-vst-profile` 读取桌面已有的启用分配，用 `--vst compression=PATH.vst3` 为本次处理指定插件。`vst list` 显示现有分配，`vst editor PATH` 打开已登记的原生编辑器。

用 `shadowvox preset --help` 查看与桌面共享的九个预设槽。处理时用 `desktop --preset-slot N` 或 `batch --preset-slot N` 选槽，可显式覆盖参数。运行 `shadowvox workbench --help` 查看逐行 JSON 协议、状态与播放控制。
