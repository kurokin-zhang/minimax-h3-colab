# MiniMax H3：Colab 无声视频推理与 Drive 持久化

## 2026-12-31 恢复入口

[打开分阶段 Colab 笔记本](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_resume.ipynb)

已有新版缓存时，选择 L4 或 A100 和高 RAM，直接运行顶部 GPU 单元。首次运行先执行 CPU 缓存和同步，确认 Drive 至少 40 GiB 可用。三个活动组件约 32.45 GiB。新版编码器保存在 `MyDrive/minimax-h3-colab/model-cache/leejet/`。

原版 Q2_K 编码器在 L4 上出现视觉层张量形状错误。恢复笔记本改用运行时文档示例中的 leejet Q4_K_M，保留原 DiT 与 VAE。下方原版笔记本仅保留供复查。

## 原版记录

[直接在 Colab 打开](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/minimax_h3_colab.ipynb)

仅部署 **MiniMax-H3 FL2VA 视频生成**，不是 H3-Image、M3 或训练。GitHub 保存 notebook、代码与固定配置，自己的 Drive 保存权重缓存、参数和结果，下一次可复用。只使用现有计算单元，不购买、充值或升级。

**当前状态：已制作可执行的资源检查、固定版本构建、按需下载和生成流程；尚未在用户 Colab GPU 上完成 H3 真实生成。** 静态检查不能证明 T4 已跑通。

## 运行顺序

1. 点击上面的 Colab 链接，使用已登录的账户。在设置/订阅和资源面板确认计算单元余额，在「运行时 → 更改运行时类型」选择已有权益允许的 GPU。
2. 先运行资源检查。可用 CPU RAM 至少28 GiB，空闲显存至少14 GiB，临时磁盘至少16 GiB；缺少 GPU、nvcc、ffmpeg 或其他工具会在下载权重前停止，并打印实数原因。
3. 挂载自己的 Drive，确认至少30 GiB可用配额，把 `DRIVE_QUOTA_CONFIRMED` 改为 `True`。挂载盘的 `disk_usage` 不一定准确反映账户配额，需要在 Drive 页面核查。
4. 核对三个固定组件的元数据，安装锁定的小型工具依赖，先构建与实际 GPU 架构匹配的 `sd-cli`。编译失败时不会开始下载模型。
5. 下载约23.39 GiB组件至 Drive，校验SHA256；断网保留 `.cache/huggingface/download`，重跑继续。
6. 生成640×384、39帧、24fps、20步的无声功能验证短片。最长45分钟，保存日志、参数和seed；视频通过 ffprobe 流检查才写 `SUCCESS.json`。
7. 成片已在Drive，也可直接下载。用完主动断开并删除Colab运行时。

默认路径为 `MyDrive/minimax-h3-colab/`。下次打开同一链接，挂载同一目录并重跑流程，权重可复用；临时运行环境和GPU内存中的模型仍需重建与加载。缓存不等于恢复已经中断的视频采样过程。

## 路径依据与硬件边界

[MiniMax 官方模型](https://huggingface.co/MiniMaxAI/MiniMax-H3)及[官方集成索引](https://github.com/MiniMax-AI/awesome-minimax-h3-integration/blob/main/docs/run-h3-locally.md)列有低显存量化路线，但12–16GB条目**不是Colab T4验证报告**。本项目选择 [stable-diffusion.cpp 固定H3实现](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/minimax_h3.md)，不用视频教程的 llama.cpp 语言模型命令。

固定运行时为 `400a53052b71177602590abfb33f8a39829d7d0a`，GGML按该提交的子模块指针获取。CMake/Ninja与下载依赖全量版本固定在 `requirements.lock` 并嵌入 notebook。CUDA编译器和驱动沿用Colab现有环境，实际版本写入构建日志；不自动安装大型CUDA组件或替换PyTorch。

T4是Turing sm75。构建按检测到的实际架构设置 `CMAKE_CUDA_ARCHITECTURES`，关闭CUTLASS与FlashAttention编译路径，生成时选择普通attention，避免直接照搬BF16、FP8、NVFP4、Sage或Sol专用新架构内核。文本编码器在CPU，另用CPU offload和VAE tiling减轻显存压力。普通attention速度可能较慢；这些设置仍需云端实测验证。

| 组件 | 固定来源 | 精确大小 |
| --- | --- | ---: |
| H3 FL2VA pruned Q4_K DiT | [Unsloth社区GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) | 11,420,663,904 bytes |
| H3专用32B Q2_K文本编码器 | [realrebelai社区GGUF](https://huggingface.co/realrebelai/MiniMax-H3_GGUFs) | 8,487,968,160 bytes |
| 视频VAE FP16 | [Comfy-Org重打包](https://huggingface.co/Comfy-Org/MiniMax-H3) | 5,207,808,496 bytes |
| 合计 | revision及SHA256见 `model_manifest.json` | 25,116,440,560 bytes，23.39 GiB |

固定运行时的H3文档明确说明：省略 `--audio-vae` 仍做联合扩散，但不解码音轨。因此本次无声验证不下载音频VAE，命令中也不加载它；最后还以 `-an` 导出MP4并检查无音轨。提示词明确无音乐无配乐，不下载演示音视频。39帧约1.63秒，短于常用训练时长，仅用于功能验证，不代表最佳生成质量。

GGUF是社区量化衍生模型，仍遵循[MiniMax-H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)，不是MiniMax原始BF16权重。代码路径和组件组合尚未在本账户T4上完成端到端实测。资源门槛是保守排除条件，不能保证不发生OOM或数值问题；失败时停止检查日志，不自动提高分辨率、下载整库或安排付费机器。

## Colab访问与计算单元

协调者已经在用户可见Chrome中确认Colab已登录并显示PRO。**具体套餐、剩余计算单元、实际分配GPU仍待资源面板或诊断输出确认**，不能由PRO标志推断余额或GPU。

[Colab FAQ](https://research.google.com/colaboratory/faq.html#g1-what-is-google-one-ai)说明符合条件的付费Google AI套餐可能带Colab计算单元，但因套餐、地区、试用状态而异，资源也不保证。[官方Colab CLI](https://github.com/googlecolab/google-colab-cli)当前只支持Linux/macOS，本机Windows无WSL，未安装不支持的Windows CLI或大型系统组件。CLI认证未完成；浏览器登录与CLI认证是两件事。

本任务ego空间曾返回 `Not allowed`，它与已登录的原生Chrome不是同一个自动化会话；不据此要求用户重复登录。后续真实云端运行证据会写入 `VALIDATION.md`；现有状态不得表述为模型已跑通。

## 验证与文件边界

见 [VALIDATION.md](VALIDATION.md)。已做语法、版本清单、资源早停及无声命令构造检查；尚无H3真实生成视频。权重不在本地下载，不上传GitHub；Drive中的权重、凭据、环境和生成成片不进入仓库。

源代码只取固定提交并排除演示媒体，不运行常驻服务、不公开端口、不保活或绕过Colab限制。`research/` 和本地工具不发布。
