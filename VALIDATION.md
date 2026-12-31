# 验证记录

最后核查日期：2026-12-31（Asia/Shanghai）。

## 已完成云端端到端实测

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

## 离线与仓库校验

- `validate.py`：检查全部 `.py` 语法、`minimax_h3_colab.ipynb` 与 `h3_resume.ipynb` 代码单元语法与空输出、`model_manifest.json` 精确字节合计（`34,846,537,424` bytes = `32.45 GiB`）、`assets/ref_640x384.png` 存在性，以及 RAM/GPU/配额/帧网格/元数据早停和 `-i` I2V 命令构造单元测试。
- 本地硬件为 Windows / RTX 2070 8 GiB，未在本地执行模型推理。

## 尚未验证范围

- **Colab T4（16 GiB VRAM，sm75）** 尚未运行端到端真实生成（受 32B 文本编码器内存占用及 L4/A100 验证优先级影响，当前推荐在 Colab 中选择 L4 或 A100 + 高 RAM）。
- **音频生成（`--audio-vae`）** 不在当前无声路径验证范围内。
