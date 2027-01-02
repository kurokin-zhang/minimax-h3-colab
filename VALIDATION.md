# 验证记录

最后核查日期：2027-01-02（Asia/Shanghai）。

## 已完成云端端到端实测（2026-12-31）

### 1. Colab L4（sm89）无声文生视频（T2VA，1.63 秒）

- **时间与输出目录**：`MyDrive/minimax-h3-colab/outputs/20261231-133704/`
- **环境**：NVIDIA L4（22.49 GiB VRAM，CUDA 13.0，Driver 580.82.07）、12 vCPU、53 GiB RAM
- **组件组合**：`minimax_h3_fl2va_pruned-Q4_K.gguf` + `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`（`leejet`）+ `minimax_h3_video_vae_fp16.safetensors`
- **推理参数**：640×384，39 帧，24 fps，20 步，seed 42，无 `--audio-vae`
- **耗时与结果**：DGL 采样 `431.04 s`（8/8 步速约 `1.39 it/s`），VAE 解码 `12.28 s`；生成 `h3-silent.avi`（1,624,028 bytes）与无音轨 `h3-silent.mp4`（`160,429` bytes，SHA256 `A2B361589D4863BAB209E6450D894DF9C45C92C619AFD3A779DF4690A8D46130`）；`ffprobe` 与本地 `ffmpeg -v error -f null -` 零错误通过，关键帧目视确认自然无花屏。

### 2. Colab A100（sm80）无声首帧图生视频（I2VA `-i`，5.17 秒）

- **时间与输出目录**：`MyDrive/minimax-h3-colab/outputs/20261231-151756-i2v-5s/`
- **环境**：NVIDIA A100-SXM4-40GB（40.0 GiB VRAM，Driver 580.82.07）、12 vCPU、83.5 GiB RAM
- **组件组合**：同上三组件
- **推理参数**：`sd-cli -M vid_gen ... -i /content/ref_640x384.png`（参考图现归档于 `assets/ref_640x384.png`，19,695 bytes），640×384，124 帧，24 fps，20 步，seed 42，无 `--audio-vae`
- **耗时与结果**：`encode_prompt` `223.57 s`，DGL 执行 `514.58 s`（8/8 步速约 `5.15 it/s`），VAE 解码 `11.74 s`；生成 `h3-silent.avi`（2,468,810 bytes）与无音轨 `h3-silent.mp4`（`206,397` bytes，`duration=5.166667`，`nb_frames=124`），写入 `ffprobe.json` 与 `SUCCESS.json`。

### 3. 失败排查记录（已解决）

- 早期 `realrebelai/MiniMax-H3_GGUFs` `qwen3vl-32B-MiniMax-H3-Q2_K.gguf` 在 L4 上加载失败（`outputs/20261231-132933/`），报 `Conditioner model tensor 'text_encoders.llm.visual...' has wrong shape in model metadata`，已替换为 `leejet` 的 `Q4_K_M` 并从活跃清单中移除 `Q2_K`。

## 本地自动化验证（2027-01-02，未消耗 Colab 计算单元）

本次新增本机桌面可视化调动工作台（`local_workbench.py`、`workbench_ui/index.html`、`workbench_ui/styles.css`、`workbench_ui/app.js`、`启动H3工作台.bat`、`create_desktop_shortcut.ps1`），并保留既有的 `h3_utils.py`、`h3_studio.py`、`h3_studio.ipynb`、`h3_job.py` 与 `h3_runtime.py` 能力。全部在本地 Windows 环境完成离线自动化测试与界面渲染检查，未连接 Colab GPU，也未在测试中真实触发 `orca agent launch` 会话：

- **语法与 Notebook 完整性**：全部 `*.py` 文件及 `minimax_h3_colab.ipynb`、`h3_resume.ipynb`、`h3_studio.ipynb` 共 3 本 Notebook（13 个代码单元）通过 `ast.parse` 语法检查、空输出（`outputs == []`, `execution_count is None`）校验及旧 `Q2_K`/旧 revision 拦截检查；`model_manifest.json` 精确合计 `34,846,537,424` bytes（32.45 GiB）与 `cache_subdir: "leejet"` 路径映射保持不变。
- **双环境全量单测（Python 3.13 + Python 3.12）**：
  - Python 3.13（本地无 Pillow，自动回退 `ffmpeg` 后端）：`py -3 validate.py` **20/20 通过**；
  - Python 3.12（本地有 Pillow，走主后端）：`py -3.12 validate.py` **20/20 通过**；
  - 覆盖仓库 `assets/ref_640x384.png`、动态生成的竖图透明底 RGBA PNG（`160×320`，分别测白底与黑底填充）与超宽非 5:3 PNG（`480×120`），核实输出均为严格 `640×384` RGB PNG（`color_type=2`）。
- **本机可视化工作台 HTTP 接口与安全守卫校验（`LocalWorkbenchTests`，临时随机端口实测）**：
  - `GET /`、`/static/styles.css`、`/static/app.js` 返回 HTTP 200 与完整中文界面；
  - `GET /api/meta` 返回全部 8 组 `PROMPT_PRESETS`、6 档 `FRAME_CHOICES`、2 档显卡偏好与 3 组严格限定在 `antigravity` 下的 Gemini 模型（`gemini-4-neon:high`、`gemini-4-hydrogen:high`、`gemini-4-neon:medium`），拒绝任何非 Gemini 模型请求（返回 HTTP 400）；
  - `POST /api/preview-image` 对动态竖图（白底/黑底）与内置示例图均返回严格 `640×384` RGB PNG；
  - `GET /api/videos` 与 `GET /api/video-file` 准确发现 `local_runs/` 与桌面 `H3-*.mp4` / `h3-silent.mp4`（排除无关 MP4 与路径穿越），验证全量 200 响应、`Range: bytes=100-199` 返回 HTTP `206 Partial Content` + 精确 `Content-Range` 与越界 `416`；
  - `POST /api/launch` 在 `script_only`、`dry_run=True` 与 Mock `orca` 模式下生成可通过 `ast.parse` 的 `colab_job.py` 与 `job.json`，核实构造的 `orca agent launch` 参数严格使用 `--environment local --agent antigravity --model gemini-* --effort <level> --worktree ... --json`，指令包含 `output.mp4` 回收、`job.json` 更新及防扣费「断开连接并删除运行时 / 0 个有效会话」要求。
- **本机实机启动、重复启动保护与浏览器视觉 QA**：
  - 执行 `local_workbench.py --launcher --no-browser` 两次均退出码 `0`（首次拉起并监听 `http://127.0.0.1:8765`，第二次检测 `/api/health` 后直接复用无端口冲突）；
  - 已在桌面生成快捷方式 `C:\Users\Kurokin\Desktop\MiniMax H3 工作台.lnk`（指向 `启动H3工作台.bat`，工作目录设为仓库根目录）；
  - 使用 Orca 内置浏览器打开 `http://127.0.0.1:8765` 实测渲染：Orca 状态绿灯在线、点击「使用内置示例图」即时返回严格 `640×384` 居中白底预览、右侧播放器成功加载并展示桌面已有 `h3-silent.mp4` 与 `H3-L4-20261231-133704.mp4`、控制台 0 报错、横向无溢出。
- 原有 8 项安全守卫单测与 8 项 Colab Studio / `h3_job.py` 单测全部继续通过。

## 尚未验证范围

- **一键调起 Gemini 实机全链路出片**：本次严禁连接 Colab GPU 与在测试中触发真实 `orca agent launch`，因此点击「一键启动生成（Gemini 自动执行）」后由 Gemini 端到端操作 Chrome Colab 完成生片、回收 `output.mp4` 与更新 `job.json` 的真实跑通待下次实际出片时验证。
- **Colab 实机 Gradio 工作台启动（`h3_studio.ipynb`）**：本次严禁连接 Colab GPU，因此 `h3_studio.ipynb` 在 Colab 真实 GPU 会话中安装/启动 Gradio 内嵌与 `share=True` 界面的端到端实机表现尚未实测，**待下次实际生片时顺带完成云端实机验证**。
- **Colab T4（16 GiB VRAM，sm75）**：尚未运行端到端真实生成（当前推荐在 Colab 中选择 L4 或 A100 + 高 RAM）。
- **音频生成（`--audio-vae`）**：不在当前无声路径验证范围内。
