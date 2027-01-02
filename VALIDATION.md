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

本次新增 `h3_utils.py`、`h3_studio.py`、`h3_studio.ipynb`、`h3_job.py`，并向后兼容地扩展了 `h3_runtime.py`（流式进度解析 `parse_progress_line`、`stream_command`、`generate_silent_stream`、`generate_silent(..., progress_callback=...)` 及 `sd-cli` 历史架构复用 `find_cached_cli` / `find_or_build_h3`）与 `validate.py`。全部在本地 Windows 环境完成离线自动化测试，未连接 Colab GPU 或操作浏览器：

- **语法与 Notebook 完整性**：全部 `*.py` 文件及 `minimax_h3_colab.ipynb`、`h3_resume.ipynb`、`h3_studio.ipynb` 共 3 本 Notebook（13 个代码单元）通过 `ast.parse` 语法检查、空输出（`outputs == []`, `execution_count is None`）校验及旧 `Q2_K`/旧 revision 拦截检查；`model_manifest.json` 精确合计 `34,846,537,424` bytes（32.45 GiB）与 `cache_subdir: "leejet"` 路径映射保持不变。
- **双后端图片预处理校验（`prepare_init_image`）**：
  - Python 3.13（本地无 Pillow，自动回退 `ffmpeg` 后端）：`py validate.py` **16/16 通过**；
  - Python 3.12（本地有 Pillow，走主后端）：`py -3.12 validate.py` **16/16 通过**；
  - 覆盖仓库 `assets/ref_640x384.png`、动态生成的竖图透明底 RGBA PNG（`160×320`，分别测白底与黑底填充）与超宽非 5:3 PNG（`480×120`），核实输出均为严格 `640×384` RGB PNG（`color_type=2`）。
- **提示词预设与进度解析校验**：验证 8 组 `PROMPT_PRESETS`（含无声约束）、17k+5 帧网格校验、`parse_progress_line`（权重加载 `272/438`、文本/视觉编码、采样 `9/20 · 5.92s/it · ETA 06:25`、VAE 解码 `8/8 · 1.39it/s` 与完成耗时）、`stream_command` 对 `\r` 回车进度条的实时切分，以及 `generate_silent_stream` / `progress_callback` 与 `find_cached_cli` 架构匹配。
- **Gradio 工作台构建校验（本地 Mock）**：使用完整模拟 Gradio 组件验证 `h3_studio.build_studio(...)` 无报错构建、顶部 GPU/权重/防扣费提醒横幅渲染、参考图即时预处理回调、预设切换回调及流式生成事件处理。
- **`h3_job.py` 标准化脚本生成校验**：验证 `--list-presets` CLI、`i2v`（自动预处理竖图并 base64 内嵌，解码复核为严格 `640×384` RGB PNG）与 `t2v` 生成的 Colab 执行脚本均通过 `ast.parse` 语法检查，并包含缓存校验、推理、`SUCCESS.json`、`files.download` 与 `drive.flush_and_unmount(timeout_ms=240000)`。
- 原有 8 项安全守卫单测（RAM/GPU 早停、无 `--audio-vae`、`-i` I2V、帧网格、配额、远程元数据早停、`cache_subdir: "leejet"` 缓存解析）全部继续通过。

## 尚未验证范围

- **Colab 实机 Gradio 工作台启动（`h3_studio.ipynb`）**：本次严禁连接 Colab GPU，因此 `h3_studio.ipynb` 在 Colab 真实 GPU 会话中安装/启动 Gradio 内嵌与 `share=True` 界面的端到端实机表现尚未实测，**待下次实际生片时顺带完成云端实机验证**。
- **Colab T4（16 GiB VRAM，sm75）**：尚未运行端到端真实生成（当前推荐在 Colab 中选择 L4 或 A100 + 高 RAM）。
- **音频生成（`--audio-vae`）**：不在当前无声路径验证范围内。
