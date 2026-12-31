# MiniMax H3：Colab 无声视频推理与 Drive 持久化

仅部署 **MiniMax-H3 FL2VA 视频生成**（支持无声文生视频 T2VA 与 `-i` 首帧图生视频 I2VA），不是 H3-Image、M3 或训练。GitHub 保存 notebook、代码、固定依赖与测试参考图；个人 Google Drive（`MyDrive/minimax-h3-colab/`）保存权重缓存、输出视频与日志，可跨会话直接复用。只使用现有计算单元，不购买、充值或升级。

## 快速入口

- **日常复用入口（推荐，已缓存直接跑 GPU）**：[在 Colab 打开 h3_resume.ipynb](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_resume.ipynb)
- **完整单本入口（首次全流程/自包含版）**：[在 Colab 打开 minimax_h3_colab.ipynb](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/minimax_h3_colab.ipynb)

**已验证状态（2026-12-31）：** 已在 Google Colab **L4** 完成 39 帧（1.63 秒）无声文生视频、在 **A100** 完成 124 帧（5.17 秒）`-i` 无声图生视频真实端到端生成与 `ffprobe` 解码核验。T4（16 GiB VRAM）尚未在云端实测。详见 [VALIDATION.md](VALIDATION.md)。

## 仓库与网盘目录约定

### GitHub 仓库结构

| 路径 | 职责 |
| --- | --- |
| `h3_resume.ipynb` | 分阶段复用笔记本（`1. CPU 缓存`、`2. 同步`、`3. GPU 推理`，支持 T2V 与 `-i` I2V） |
| `minimax_h3_colab.ipynb` | 完整自包含笔记本（由 `build_notebook.py` 生成，保留外部直达链接兼容） |
| `h3_runtime.py` | 固定 commit 源码拉取、`sd-cli` 编译、HF 元数据校验、断点缓存与 T2V/I2V 推理封装 |
| `resource_utils.py` | GPU / RAM / 磁盘检测与早停门槛 |
| `model_manifest.json` | 当前有效 3 组件精确字节数、revision、SHA256 与 `cache_subdir` |
| `assets/ref_640x384.png` | 5 秒图生视频验证使用的默认 640×384 首帧参考图（19,695 bytes） |
| `requirements.txt` / `requirements.lock` | Colab 临时 Python 工具依赖锁定清单 |
| `validate.py` / `build_notebook.py` | 离线校验与笔记本生成脚本 |
| `VALIDATION.md` | 2026-12-31 实测证据与硬件边界记录 |

### Google Drive 目录结构（`MyDrive/minimax-h3-colab/`）

- `model-cache/`：固定三组件持久化缓存（合计 **32.45 GiB**）：
  - `unsloth--MiniMax-H3-GGUF/babc040eff0084465460ead58fdb8ec44296f8dd/minimax_h3_fl2va_pruned-Q4_K.gguf`
  - `leejet/leejet--MiniMax-H3-GGUF/eee1dd2f05b755b28bd1b785925cbfeebfcba9d9/qwen3vl_32b_minimax_h3-Q4_K_M.gguf`
  - `Comfy-Org--MiniMax-H3/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_video_vae_fp16.safetensors`
  - `complete-manifest.json` / `compatible-candidate.json`
- `outputs/`：每次推理的成片与元信息（`h3-silent.avi`、`h3-silent.mp4`、`request.json`、`ffprobe.json`、`inference.log`、`SUCCESS.json`）。
- `logs/`：每次运行的 `hardware.json`、`configure.log`、`build.log`、`build-info.json` 与编译产物 `sd-cli`。
- `code/<sha>/`：对应 GitHub commit 的代码快照备份。

## 下次在 Colab 复用的运行顺序

1. 点击上方 `h3_resume.ipynb` 链接；**确认已挂载并存在 Drive 三组件缓存时**，在菜单「代码执行程序 → 更改运行时类型」选择 **L4** 或 **A100** 并开启 **高 RAM**，直接运行顶部 **3. GPU 推理** 单元（无需再运行 CPU 缓存）。
2. 若为全新账号或缓存缺失，先保持 **CPU（关闭高 RAM，0 计算单元）**，依次运行 **1. CPU 缓存**（需确认 Drive 至少 40 GiB 可用）与 **2. 同步后切换运行时**，见 `H3_DRIVE_SYNCED` 后再切换 GPU。
3. 在 GPU 单元顶部按需切换 `MODE = 'i2v'`（默认 124 帧 / 5.17 秒，使用 `-i` 与 `assets/ref_640x384.png` 或自定义 `CUSTOM_INIT_IMG`）或 `MODE = 't2v'`（39 帧 / 1.63 秒）。
4. 推理完成或中止后，确认已执行 `drive.flush_and_unmount(timeout_ms=240000)`，再点击 Colab 右上角连接状态下拉箭头 → **「断开连接并删除运行时」** → 确认「是」，在右侧资源面板核实 **「您有 0 个有效会话」**（避免通过“管理会话”弹窗触发已知前端异常导致未释放）。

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
