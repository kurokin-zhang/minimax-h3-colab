# MiniMax H3：Colab 无声视频工作台与 Drive 持久化

[![Open In Colab - 中文可视化工作台](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_studio.ipynb) **推荐入口：一键打开中文可视化工作台（`h3_studio.ipynb`）**

仅部署 **MiniMax-H3 FL2VA 视频生成**（支持无声文生视频 T2VA 与 `-i` 首帧图生视频 I2VA），不是 H3-Image、M3 或训练。GitHub 保存工作台代码、Notebook、标准化作业生成器、固定依赖与测试参考图；个人 Google Drive（`MyDrive/minimax-h3-colab/`）持久化保存 32.45 GiB 权重缓存、编译产物、输出视频与日志，跨会话无缝复用。只使用现有计算单元，不购买、充值或升级。

## 快速入口

- **本机桌面可视化工作台（日常最省事）**：双击桌面快捷方式 **「MiniMax H3 工作台」** 或仓库根目录 [`启动H3工作台.bat`](启动H3工作台.bat)，即可在浏览器打开 `http://127.0.0.1:8765`（拖图预览 640×384、选模板、一键调起 Gemini 自动驱动 Colab 出片、内置回看成片，零第三方依赖）。
- **Colab 中文可视化工作台（云端 Gradio 交互出片）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_studio.ipynb) [`h3_studio.ipynb`](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_studio.ipynb)
- **极简分阶段复用版（首次 CPU 缓存 / 脚本直跑 GPU）**：[在 Colab 打开 h3_resume.ipynb](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_resume.ipynb)
- **完整单本自包含版（保留外部直达链接兼容）**：[在 Colab 打开 minimax_h3_colab.ipynb](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/minimax_h3_colab.ipynb)

**已验证状态：**
- 云端实机（2026-12-31）：已在 Google Colab **L4** 完成 39 帧（1.63 秒）无声文生视频、在 **A100** 完成 124 帧（5.17 秒）`-i` 无声图生视频真实端到端生成与 `ffprobe` 核验。
- 本机自动化与视觉核验（2027-01-02）：`local_workbench.py` + `workbench_ui/`、`h3_utils.py`、`h3_studio.py`、`h3_studio.ipynb`、`h3_job.py` 与 `h3_runtime.py` 已通过 Python 3.13 / 3.12 本地 **20/20** 自动化校验，并完成本机真实启动与浏览器渲染检查；Colab 实机 Gradio 启动与真实一键调起 Gemini 出片待下次生片时顺带端到端验证。T4（16 GiB VRAM）尚未在云端实测。详见 [VALIDATION.md](VALIDATION.md)。

## 三种日常出片方式

### 方式一：本机桌面可视化工作台（推荐日常使用）

纯 Python 标准库实现（零 `pip install` 依赖），在 Windows 上双击即可秒开独立中文网页工作台：

1. 双击桌面快捷方式 **「MiniMax H3 工作台」**（或双击仓库根目录的 `启动H3工作台.bat`）；若服务已在 `127.0.0.1:8765` 运行，再次双击会直接打开网页而不会报端口占用。如需重新生成桌面快捷方式，可运行：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\create_desktop_shortcut.ps1
   ```
2. 在左侧 **「新建生成任务」**：
   - 切换 **图生视频（I2V）** 或 **文生视频（T2V）**；
   - I2V 模式下拖拽/选图（或点击「使用内置示例图」），即时预览严格 `640×384` 白底/黑底居中适配效果；
   - 点选 8 组中文镜头与动作模板芯片并自由微调，选择合法 `17k+5` 时长档位（`39 / 56 / 73 / 90 / 107 / 124` 帧）、Colab 显卡偏好（`A100 优先` / `L4 优先`）以及执行模型（严格仅提供 `antigravity` 下的 Gemini 预设：`Gemini Neon (High)` 默认、`Gemini Hydrogen (High)`、`Gemini Neon (Medium)`）；
   - 点击 **「一键启动生成（Gemini 自动执行）」**，后端会在 `local_runs/<时间戳>-<模式>/`（已加入 `.gitignore`）生成预处理首帧图 `init_640x384.png`、自包含脚本 `colab_job.py` 与元数据 `job.json`，并通过 `orca agent launch` 自动调起 Gemini 执行会话（驱动 Colab 出片、回收成片到 `output.mp4` 并按防扣费规范删除运行时）；若 Orca 未运行，也提供 **「只生成 Colab 脚本（手动粘贴用）」** 一键复制兜底。
3. 在右侧 **「本地成片视频库 & 最近调动任务」**：
   - 自动扫描 `local_runs/` 与桌面上的 `H3-*.mp4` / `h3-silent.mp4`，支持 HTTP `Range` 字节流拖动回看、下载及一键定位文件；
   - 查看历史调动状态、复制脚本或打开任务文件夹。

### 方式二：Colab 网页工作台用法（云端 Gradio 工作台）

适合在浏览器里上传任意图片、微调提示词、实时看进度并预览下载：

1. 点击顶部 **Open in Colab** 打开 `h3_studio.ipynb`；若个人 Drive 已有 32.45 GiB 缓存，在「代码执行程序 → 更改运行时类型」选择 **L4**（推荐 39–73 帧）或 **A100**（支持 124 帧 / 5.17 秒）并开启 **高 RAM**。
2. 运行第 1 个代码单元（1 步完成挂载 Drive、拉取最新 `main`、核验 32.45 GiB 权重、优先复用历史架构匹配的 `sd-cli` 或按需编译、安装 `gradio` 并启动工作台）。
3. 在工作台中：
   - 切换 **`i2v`（图生视频）** 或 **`t2v`（文生视频）**；
   - 上传任意比例或透明底 PNG 参考图，实时预览 **严格 `640×384` 白底/黑底居中** 效果（不拉扁变形）；
   - 选择内置 8 组镜头/动作预设模板一键填入英文提示词（自动保留无声约束），并选择合法 `17k+5` 帧数档位（`39 / 56 / 73 / 90 / 107 / 124` 帧）；
   - 右侧实时查看权重加载（如 `272/438`）、文本/视觉编码、采样步数（`x/20 · s/it · ETA`）与 VAE 解码日志，完成后在线播放并一键下载无声 MP4。
4. **用完防扣费必做**：先点击右侧 **「同步并卸载网盘（准备释放 GPU）」**，再点击 Colab 右上角连接状态下拉箭头 → **「断开连接并删除运行时」** → 确认「是」，在右侧资源面板核实 **「您有 0 个有效会话」**（切勿仅通过“管理会话”弹窗终止）。

### 方式三：`h3_job.py` 标准化调度用法（适合 CLI 一键生成脚本）

适合在本地聊天中直接给出图片或一句话需求，由 Bot 或命令行零差错生成自包含 Colab 单单元执行脚本：

```powershell
# 查看全部内置镜头与动作模板
py h3_job.py --list-presets

# 图生视频（i2v）：自动把任意图片等比居中填充为 640×384 白底 RGB PNG 并内嵌脚本
py h3_job.py --mode i2v --image assets/ref_640x384.png --preset 角色弹跳互动 --prompt "Cute round ink mascot waving gently" --frames 124 --out-script job_i2v.py

# 文生视频（t2v）：39 帧（约 1.63s，适合 L4/A100 快速出片）
py h3_job.py --mode t2v --preset 日出湖面涟漪 --frames 39 --out-script job_t2v.py
```

生成的脚本已内置：挂载 Drive → 同步 `main` → 核验 32.45 GiB 缓存（含 `cache_subdir: "leejet"`）→ 复用/按需编译匹配架构的 `sd-cli` → base64 还原并校验 640×384 首帧图 → 调用 `h3_runtime.generate_silent` 流式打印进度 → 写出 `SUCCESS.json` → 同步卸载网盘并触发 `files.download()` 下载成片。

## 仓库与网盘目录约定

### GitHub 仓库结构

| 路径 | 职责 |
| --- | --- |
| `local_workbench.py` | 本机中文可视化调动工作台服务端（纯 Python 标准库，监听 `127.0.0.1:8765`，支持预览、Range 视频流、Gemini 调度与脚本兜底） |
| `workbench_ui/` | 本机工作台现代中文前端界面（`index.html`、`styles.css`、`app.js`） |
| `启动H3工作台.bat` / `create_desktop_shortcut.ps1` | Windows 一键启动脚本（自动复用已运行实例，避免端口冲突）与桌面快捷方式创建脚本 |
| `h3_studio.ipynb` | 1 步启动的 Colab 中文可视化工作台 Notebook |
| `h3_studio.py` | Gradio 4/5 兼容中文可视化界面（状态与防扣费栏、即时 640×384 预览、流式进度、MP4 播放与下载、卸载 Drive） |
| `h3_utils.py` | 通用辅助模块：`prepare_init_image`（Pillow 主后端 + `ffmpeg` 回退）、8 组 `PROMPT_PRESETS`、17k+5 帧网格校验 |
| `h3_job.py` | 本机 CLI 标准化作业生成器（本地预处理参考图并输出自包含 Colab 执行脚本） |
| `h3_resume.ipynb` | 分阶段复用笔记本（`1. CPU 缓存`、`2. 同步`、`3. GPU 推理`，首次补全 32.45 GiB 权重入口） |
| `minimax_h3_colab.ipynb` | 完整自包含笔记本（由 `build_notebook.py` 生成，保留外部直达链接兼容） |
| `h3_runtime.py` | 固定 commit 源码拉取、`sd-cli` 编译与架构复用、HF 元数据校验、断点缓存、流式进度解析与 T2V/I2V 推理封装 |
| `resource_utils.py` | GPU / RAM / 磁盘检测与早停门槛 |
| `model_manifest.json` | 当前有效 3 组件精确字节数、revision、SHA256 与 `cache_subdir` |
| `assets/ref_640x384.png` | 5 秒图生视频验证使用的默认 640×384 首帧参考图（19,695 bytes） |
| `requirements.txt` / `requirements.lock` | Colab 临时 Python 工具依赖锁定清单 |
| `validate.py` / `build_notebook.py` | 本地自动化校验与笔记本生成脚本 |
| `VALIDATION.md` | 云端实测证据、本地自动化验证记录与硬件边界说明 |

### Google Drive 目录结构（`MyDrive/minimax-h3-colab/`）

- `model-cache/`：固定三组件持久化缓存（合计 **32.45 GiB**）：
  - `unsloth--MiniMax-H3-GGUF/babc040eff0084465460ead58fdb8ec44296f8dd/minimax_h3_fl2va_pruned-Q4_K.gguf`
  - `leejet/leejet--MiniMax-H3-GGUF/eee1dd2f05b755b28bd1b785925cbfeebfcba9d9/qwen3vl_32b_minimax_h3-Q4_K_M.gguf`
  - `Comfy-Org--MiniMax-H3/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_video_vae_fp16.safetensors`
  - `complete-manifest.json` / `compatible-candidate.json`
- `outputs/`：每次推理的成片与元信息（`h3-silent.avi`、`h3-silent.mp4`、`request.json`、`ffprobe.json`、`inference.log`、`SUCCESS.json`）。
- `logs/`：每次运行的 `hardware.json`、`configure.log`、`build.log`、`build-info.json` 与编译产物 `sd-cli`（同架构跨会话可自动复用）。
- `code/<sha>/`：对应 GitHub commit 的代码快照备份。

## 首次使用缓存顺序（全新账号或缓存缺失时）

1. 打开 [`h3_resume.ipynb`](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_resume.ipynb)，保持 **CPU（关闭高 RAM，0 计算单元）**。
2. 确认 Drive 至少有 40 GiB 可用空间，依次运行 **1. CPU 缓存** 与 **2. 同步后切换运行时**，见 `H3_DRIVE_SYNCED` 后再切 L4 / A100（开启高 RAM）。
3. 之后即可长期直接打开 `h3_studio.ipynb` 或使用 `h3_job.py` 复用缓存出片，无需再跑 CPU 缓存。

## 组件清单与技术边界

| 组件 | 固定来源 | 精确大小 | Drive 相对路径 |
| --- | --- | ---: | --- |
| H3 FL2VA pruned Q4_K DiT | [Unsloth社区GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) | 11,420,663,904 bytes (10.64 GiB) | `model-cache/unsloth--MiniMax-H3-GGUF/...` |
| H3专用32B Q4_K_M 文本编码器 | [leejet社区GGUF](https://huggingface.co/leejet/MiniMax-H3-GGUF) | 18,218,065,024 bytes (16.97 GiB) | `model-cache/leejet/leejet--MiniMax-H3-GGUF/...` |
| 视频VAE FP16 | [Comfy-Org重打包](https://huggingface.co/Comfy-Org/MiniMax-H3) | 5,207,808,496 bytes (4.85 GiB) | `model-cache/Comfy-Org--MiniMax-H3/...` |
| 合计 | revision 及 SHA256 见 `model_manifest.json` | 34,846,537,424 bytes (32.45 GiB) | — |

- 固定运行时：`leejet/stable-diffusion.cpp` commit `400a53052b71177602590abfb33f8a39829d7d0a`，编译时关闭 CUTLASS 与 FlashAttention（`-DGGML_CUDA_FA=OFF`），推理启用 `--backend te=cpu --attn-type off --model-args minimax_h3_attn_chunk_budget=0.25 --vae-tiling --offload-to-cpu`。
- 早期使用的 `realrebelai` `Q2_K`（7.91 GiB）在 L4 上存在视觉层张量形状不匹配错误（`residency.cpp:940`），已从清单与默认流程中移除。
- 省略 `--audio-vae` 仍执行联合扩散但不解码音轨；导出 MP4 使用 `-an` 并经 `ffprobe` 校验无音频流。
- `research/` 与 `.tools/` 仅留本地，不提交至 GitHub。
