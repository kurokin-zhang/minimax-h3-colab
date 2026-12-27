import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
cells=[]
def md(text):
    cells.append(dict(cell_type='markdown',metadata={},source=text.strip().splitlines(True)))
def code(text):
    cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.strip().splitlines(True)))

md('''# MiniMax H3 · Colab 视频推理与 Drive 持久化

**对象：MiniMax-H3 视频 FL2VA，不是 H3-Image，不是 M3，也不是训练。**

本笔记本是候选 GGUF 推理方案，尚未在本账户 Colab GPU 上完成模型生成验证。它先检查资源和工具链，通过后才下载约 23.39 GiB 的三个必要组件。
代码可从 GitHub 重开，权重、断点缓存、参数和结果保存在自己的 Drive。下次需重建临时运行环境、重新加载模型，不能保留已经消失的 GPU 进程。

仅使用已有额度，不购买、充值或升级。运行前在 Colab 设置/订阅及资源面板核对账户计算单元；PRO 标志不能说明具体剩余额度。运行时选择已有权益允许的 GPU。
首轮仅做 640×384、39帧（约1.63秒）无声短片，属于低成本功能验证，短于训练常用时长，不代表最终质量。无音乐、无配乐、不使用任何演示音视频。
''')
md('## 1. 加载自包含工具（不下载模型）')
code((ROOT/'resource_utils.py').read_text(encoding='utf-8')+'\n'+(ROOT/'h3_runtime.py').read_text(encoding='utf-8'))
md('''## 2. 资源实测与下载前早停

保守门槛：可用 CPU RAM ≥28 GiB、空闲显存 ≥14 GiB、`/content` 空闲磁盘 ≥16 GiB。Drive 另需至少30 GiB可用空间。
这些门槛不是 T4 已验证可运行的承诺；只用于排除明显不足的环境。CPU 文本编码器与 CPU offload 会占用主内存。
T4 为 sm75，使用量化权重、FP16兼容路径和普通 attention，不启用 BF16/FP8/NVFP4、Sage、Sol 等新架构专用内核。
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

挂载授权由本人完成。模型默认直接保存在自己的 `MyDrive/minimax-h3-colab`，不会上传 GitHub。
先在 Drive 查看剩余配额，至少30 GiB，再把 `DRIVE_QUOTA_CONFIRMED` 改为 `True`；挂载盘的 `disk_usage` 可能不能反映真实账户配额。
若换用自己的其他持久化挂载，可直接修改 `PERSISTENT_ROOT`。不要把 `/content` 临时目录当持久化存储。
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

DiT：pruned Q4_K；文本编码器：H3 专用 Q2_K（CPU运行）；视频VAE：FP16。
固定 Hugging Face revision 和 SHA256，只取白名单文件。当前固定的 stable-diffusion.cpp 文档明确支持**不传 audio VAE 时不解码音轨**，因此无声首轮不下载音频VAE。
原始官方 H3 权重整库数百 GiB，禁止整库下载。本步骤只查元数据。
''')
code('MANIFEST = '+repr(json.loads((ROOT/'model_manifest.json').read_text()))+'''\nTOTAL_BYTES = verify_remote_manifest(MANIFEST)
print('缓存至少需要', round(TOTAL_BYTES/GIB + 4, 2), 'GiB（仍须核查Drive真实配额）')
if not DRIVE_QUOTA_CONFIRMED:
    raise RuntimeError('下载尚未开始：确认Drive至少30 GiB可用后，将上一步标志设为True再继续')
''')
md('''## 5. 安装固定的小型工具依赖，并构建匹配 GPU 架构的运行时

所有 Python 下载依赖与 CMake/Ninja 版本已固定，安装在临时目录，不替换 Colab PyTorch/CUDA。
固定运行时 commit，GGML 使用该 commit 的子模块指针。源代码通过 partial clone + sparse checkout 获取，排除演示媒体与模型文件，不克隆教程音视频。
仅构建 `sd-cli`，不用服务器或隧道。根据实际 GPU 设置 CUDA arch（T4=75），关闭 CUTLASS 与 FlashAttention 构建路径。
编译在下载权重前完成，工具链不兼容会先停止。日志写入自己的 Drive；首次编译可能需要较长时间。
''')
code('LOCK_TEXT = '+repr((ROOT/'requirements.lock').read_text())+'''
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

下载会检查本次空闲资源、文件大小和SHA256。中断后保留模型目录中的 `.cache/huggingface/download`，重跑可继续。
完整下载后写入 `complete-manifest.json`。重开笔记本挂载同一目录，会复用相同revision文件；SHA验证标记仅在文件大小和修改时间均未变化时复用。
凭据只可放Colab Secrets/环境变量，不写入此笔记本、manifest或GitHub。选定公开组件无需默认登录 Hugging Face。
''')
code('''require_resources(resource_report(), min_ram_gib=28, min_disk_gib=8, min_vram_gib=14)
MODELS = cache_models(MANIFEST, CACHE_ROOT, quota_confirmed=DRIVE_QUOTA_CONFIRMED)
print('三个组件已缓存并完成校验；这仍不等于生成成功。')
''')
md('''## 7. 真实生成一个无声短片

使用文本到视频 FL2VA 路径，无输入音乐或演示素材。Qwen文本编码器放CPU、CPU offload、VAE tiling、普通attention与低分辨率用于降低风险。
最长运行45分钟，失败保留日志，不做保活或常驻服务。只有生成文件并通过 ffprobe 验证后才写 `SUCCESS.json`。
如OOM/NaN/工具链错误，停止并查看日志；不要自动增加资源开销或下载其他模型。
''')
code('''PROMPT = 'A small red wooden boat gently floating on a calm lake at sunrise. A single continuous fixed camera shot. Soft natural light, realistic ripples, smooth subtle motion. Silent video. No music, no soundtrack, no speech, no singing, no text or logos.'
VIDEO = generate_silent(CLI, MODELS, OUTPUT_ROOT, PROMPT, frames=39, steps=20, seed=42)
print('真实生成通过文件流检查:', VIDEO)
from IPython.display import Video, display
display(Video(str(VIDEO), embed=True))
''')
md('''## 8. 下载成片，下次复用

成片、参数、seed、日志都已经在自己的Drive中；不会提交到GitHub。下次用同一Colab链接重跑，挂载同一路径即可复用权重。
临时构建目录随Colab运行时结束而消失，需要重建并重新加载模型；缓存不能恢复已经中断的采样过程。
使用结束后主动断开并删除运行时，不购买或追加计算单元。
''')
code('''from google.colab import files
files.download(str(VIDEO))
''')
md('''## 来源与验证范围

[官方H3模型](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [官方集成索引](https://github.com/MiniMax-AI/awesome-minimax-h3-integration/blob/main/docs/run-h3-locally.md) · [固定运行时H3文档](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/minimax_h3.md) · [GGUF模型卡](https://huggingface.co/unsloth/MiniMax-H3-GGUF)

GGUF是社区衍生量化，不是MiniMax原始权重；遵循H3 Community License。集成索引的12–16GB条目不代表Colab T4验证。
仓库已做源码/笔记本语法与防误下载检查；是否真实生成，以你本次日志、视频和SUCCESS.json为准。不存在成果时不得表述为已跑通。
''')
for i,c in enumerate(cells): c['id']=f'h3-{i:02d}'
nb=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(
    kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python'),colab=dict(name='minimax_h3_colab.ipynb')))
(ROOT/'minimax_h3_colab.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('Notebook built:',len(cells),'cells')
