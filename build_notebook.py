import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append(dict(cell_type='markdown', metadata={}, source=text.strip().splitlines(True)))


def code(text):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.strip().splitlines(True)))


md('''# MiniMax H3 · Colab 视频推理与 Drive 持久化

**对象：MiniMax-H3 视频 FL2VA（支持文生视频 T2VA 与首帧图生视频 I2VA 无声路径），不是 H3-Image，不是 M3，也不是训练。**

本笔记本已在 Google Colab L4（39 帧 1.63 秒无声 T2V）与 A100（124 帧 5.17 秒无声 I2V）完成真实端到端验证。首次运行会先检查硬件和工具链，通过后按白名单下载约 32.45 GiB 的三个必要组件至自己的 Google Drive；后续可直接使用 [h3_resume.ipynb](https://colab.research.google.com/github/kurokin-zhang/minimax-h3-colab/blob/main/h3_resume.ipynb) 分阶段复用缓存。

仅使用已有计算单元，不购买、充值或升级。T4（16 GiB VRAM）仍未经过云端实测，建议使用 L4 或 A100（配合高 RAM）。
''')
md('## 1. 加载自包含工具（不下载模型）')
code((ROOT/'resource_utils.py').read_text(encoding='utf-8') + '\n' + (ROOT/'h3_runtime.py').read_text(encoding='utf-8'))
md('''## 2. 资源实测与下载前早停

保守门槛：可用 CPU RAM ≥28 GiB、空闲显存 ≥14 GiB、`/content` 空闲磁盘 ≥16 GiB。Drive 另需至少 40 GiB 可用空间（三组件共 32.45 GiB）。
CPU 文本编码器与 CPU offload 会占用主内存；建议使用 Colab L4 或 A100 并开启高 RAM。
''')
code('''REPORT = resource_report()
require_resources(REPORT, min_ram_gib=28, min_disk_gib=16, min_vram_gib=14)
if sys.platform != 'linux':
    raise RuntimeError('这是云端 Colab Linux 笔记本，不在本地 Windows 下载模型')
print('Python:', sys.version)
toolchain_report()  # nvcc / cmake / ninja / ffmpeg 缺失即停止，权重尚未下载
try:
    import torch
    print('Colab已有PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
except ImportError:
    print('本方案为C++运行时，不依赖PyTorch；CUDA工具链仍必须通过检查。')
''')
md('''## 3. 挂载自己的 Drive，并确认存储配额

挂载授权由本人完成。模型默认保存在自己的 `MyDrive/minimax-h3-colab`，不会上传 GitHub。
先在 Drive 查看剩余配额至少 40 GiB，再把 `DRIVE_QUOTA_CONFIRMED` 改为 `True`。不要把 `/content` 临时目录当持久化存储。
''')
code('''from google.colab import drive
drive.mount('/content/drive')
PERSISTENT_ROOT = Path('/content/drive/MyDrive/minimax-h3-colab')
DRIVE_QUOTA_CONFIRMED = False
PERSISTENT_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT = PERSISTENT_ROOT/'model-cache'
OUTPUT_ROOT = PERSISTENT_ROOT/'outputs'
LOG_ROOT = PERSISTENT_ROOT/'logs'/time.strftime('%Y%m%d-%H%M%S')
LOG_ROOT.mkdir(parents=True, exist_ok=True)
print('现有缓存:', (CACHE_ROOT/'complete-manifest.json').exists())
print('持久化目录:', PERSISTENT_ROOT)
''')
md('''## 4. 固定组件清单、精确大小与远程元数据校验

- DiT：`unsloth/MiniMax-H3-GGUF` `minimax_h3_fl2va_pruned-Q4_K.gguf`（10.64 GiB）
- 文本编码器：`leejet/MiniMax-H3-GGUF` `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`（16.97 GiB，保存在 `model-cache/leejet/`，已替换早期视觉层形状不匹配的 Q2_K）
- 视频 VAE：`Comfy-Org/MiniMax-H3` `vae/minimax_h3_video_vae_fp16.safetensors`（4.85 GiB）

固定 Hugging Face revision 和 SHA256，只取白名单文件；无声路径不传 `--audio-vae`，不解码音轨。
''')
code('MANIFEST = ' + repr(json.loads((ROOT/'model_manifest.json').read_text(encoding='utf-8'))) + '''
TOTAL_BYTES = verify_remote_manifest(MANIFEST)
print('三组件净大小:', round(TOTAL_BYTES/GIB, 2), 'GiB（建议 Drive 至少预留 40 GiB）')
if not DRIVE_QUOTA_CONFIRMED:
    raise RuntimeError('下载尚未开始：确认Drive至少40 GiB可用后，将上一步标志设为True再继续')
''')
md('''## 5. 安装固定的小型工具依赖，并构建匹配 GPU 架构的运行时

所有 Python 下载依赖与 CMake/Ninja 版本已固定，安装在临时目录，不替换 Colab PyTorch/CUDA。
固定运行时 commit `400a53052b71177602590abfb33f8a39829d7d0a`，GGML 使用该 commit 的子模块指针。仅构建 `sd-cli`，关闭 CUTLASS 与 FlashAttention 编译路径，并保留 `--init-img` 支持。
''')
code('LOCK_TEXT = ' + repr((ROOT/'requirements.lock').read_text(encoding='utf-8')) + '''
deps = Path('/content/h3-python-deps')
lock = Path('/content/h3-requirements.lock')
lock.write_text(LOCK_TEXT, encoding='utf-8')
subprocess.run([sys.executable,'-m','pip','install','--target',str(deps),'-r',str(lock)],check=True)
sys.path.insert(0,str(deps))
os.environ['PATH'] = str(deps/'bin') + os.pathsep + os.environ['PATH']
os.environ['PYTHONPATH'] = str(deps) + os.pathsep + os.environ.get('PYTHONPATH','')
os.environ['HF_HUB_DISABLE_XET'] = '1'
CLI = build_h3('/content/h3-work', REPORT['gpu'][0]['compute_capability'], LOG_ROOT)
print('运行时就绪:', CLI)
''')
md('''## 6. 按需下载与断点缓存

下载会检查本次空闲资源、文件大小和 SHA256。已有缓存且大小与 `.verified.json` 一致时会直接复用，不会重复下载。
''')
code('''require_resources(resource_report(), min_ram_gib=28, min_disk_gib=8, min_vram_gib=14)
MODELS = cache_models(MANIFEST, CACHE_ROOT, quota_confirmed=DRIVE_QUOTA_CONFIRMED)
print('三个组件已缓存并完成校验。')
''')
md('''## 7. 真实生成一个无声短片（支持 T2V 与 `-i` 首帧 I2V）

默认运行 39 帧（1.63s）文生视频；如需复现 5 秒图生视频（`124` 帧），传入 `init_img`（例如先克隆仓库的 `assets/ref_640x384.png` 或上传图片路径）并设 `frames=124`。
''')
code('''PROMPT = 'A small red wooden boat gently floating on a calm lake at sunrise. A single continuous fixed camera shot. Soft natural light, realistic ripples, smooth subtle motion. Silent video. No music, no soundtrack, no speech, no singing, no text or logos.'
INIT_IMG = None  # 图生视频可设为本地图片路径，例如 '/content/ref_640x384.png'，并把 frames 改为 124
FRAMES = 39      # 17k+5 网格：39 (1.63s), 56 (2.33s), 124 (5.17s)
VIDEO = generate_silent(CLI, MODELS, OUTPUT_ROOT, PROMPT, frames=FRAMES, steps=20, seed=42, init_img=INIT_IMG)
print('真实生成通过文件流检查:', VIDEO)
from IPython.display import Video, display
display(Video(str(VIDEO), embed=True))
''')
md('''## 8. 同步 Drive 并下载成片

成片、参数、seed、日志都已保存在 `MyDrive/minimax-h3-colab/outputs/`。用完务必执行 `flush_and_unmount()` 并通过右上角连接下拉菜单点击「断开连接并删除运行时」，核实 `0 个有效会话`。
''')
code('''from google.colab import drive, files
drive.flush_and_unmount(timeout_ms=240000)
print('DRIVE_SYNCED')
files.download(str(VIDEO))
''')
md('''## 来源与验证范围

[官方H3模型](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [官方集成索引](https://github.com/MiniMax-AI/awesome-minimax-h3-integration/blob/main/docs/run-h3-locally.md) · [固定运行时H3文档](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/minimax_h3.md) · [验证记录](https://github.com/kurokin-zhang/minimax-h3-colab/blob/main/VALIDATION.md)

GGUF 是社区衍生量化，不是 MiniMax 原始权重；遵循 H3 Community License。
''')
for i, c in enumerate(cells):
    c['id'] = f'h3-{i:02d}'
nb = dict(
    cells=cells,
    nbformat=4,
    nbformat_minor=5,
    metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python'),
        colab=dict(name='minimax_h3_colab.ipynb'),
    ),
)
(ROOT/'minimax_h3_colab.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('Notebook built:', len(cells), 'cells')
