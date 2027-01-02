"""Chinese Gradio visual workbench for MiniMax-H3 silent video generation on Colab.

Compatible with Gradio 4 and Gradio 5. Preserves Drive model-cache reuse
(32.45 GiB including cache_subdir='leejet') and adds live progress streaming,
instant 640x384 image preprocessing preview, MP4 playback/download, and
Drive flush-and-unmount reminders.
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import random
import tempfile
import time

import h3_runtime as rt
from h3_utils import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FRAME_CHOICES,
    PROMPT_PRESETS,
    compose_prompt,
    frame_label_for,
    get_preset,
    normalize_bg_color,
    parse_frame_choice,
    prepare_init_image,
    validate_frames,
)

GIB = 1024 ** 3

BG_CHOICES = ['白底 (#FFFFFF)', '黑底 (#000000)']
PRESET_LABELS = [f"[{p['mode']}] {p['name']}" for p in PROMPT_PRESETS]
FRAME_LABELS = [item['label'] for item in FRAME_CHOICES]

STUDIO_CSS = """
.h3-warning-box {
    background: #fff7ed;
    border: 1.5px solid #f97316;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 10px;
    color: #9a3412;
}
.h3-status-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
}
.h3-progress-box {
    background: #f0f9ff;
    border: 1px solid #7dd3fc;
    border-radius: 10px;
    padding: 12px 14px;
}
"""

_STAGE_TITLES = {
    'idle': '待命',
    'starting': '启动推理进程',
    'loading_weights': '阶段 1/4 · 加载模型权重',
    'encoding': '阶段 2/4 · 文本/视觉条件编码',
    'sampling': '阶段 3/4 · 扩散采样',
    'vae_decoding': '阶段 4/4 · VAE 视频解码',
    'postprocess': '封装无声 MP4 与 ffprobe 核验',
    'done': '生成完成',
    'error': '运行失败',
}


def format_status_banner(report=None, models=None, cli_path=None, cache_root=None) -> str:
    """Render top HTML status bar + prominent Colab billing-safety reminder."""
    gpu_text = '未检测到 GPU（预览/离线模式）'
    ram_text = '未知'
    if report:
        gpus = report.get('gpu') or []
        if gpus:
            g = gpus[0]
            gpu_text = (
                f"{g.get('name', 'NVIDIA GPU')} · 显存空闲 "
                f"{g.get('free_gib', 0):.1f} / {g.get('total_gib', 0):.1f} GiB "
                f"(sm{str(g.get('compute_capability', '')).replace('.', '')})"
            )
        ram = report.get('ram_bytes') or {}
        if 'MemAvailable' in ram:
            total_ram = ram.get('MemTotal', 0) / GIB
            avail_ram = ram.get('MemAvailable', 0) / GIB
            ram_text = f'{avail_ram:.1f} / {total_ram:.1f} GiB 可用'

    if models and all(k in models for k in ('dit', 'text_encoder', 'video_vae')):
        weight_text = '已核验 3 组件缓存（32.45 GiB，含 leejet 32B Q4_K_M 编码器）'
    elif cache_root and (Path(cache_root) / 'complete-manifest.json').is_file():
        weight_text = f'检测到缓存清单（{cache_root}）'
    else:
        weight_text = '未绑定已验证权重（请先完成 Drive 模型缓存核验）'

    cli_text = str(cli_path) if cli_path else '尚未指定 sd-cli'

    return (
        '<div class="h3-status-box">'
        '<strong>MiniMax-H3 无声视频工作台（640×384 · 24 fps）</strong><br/>'
        f'<b>GPU：</b>{gpu_text} &nbsp;|&nbsp; <b>RAM：</b>{ram_text}<br/>'
        f'<b>权重状态：</b>{weight_text}<br/>'
        f'<b>运行时：</b><code>{cli_text}</code>'
        '</div>'
        '<div class="h3-warning-box">'
        '<strong>防扣费醒目提醒：</strong>生成并下载成片后，请先点击右侧'
        '<b>「同步并卸载网盘（准备释放 GPU）」</b>，等待提示已卸载后，再点击 Colab 右上角连接状态下拉菜单 → '
        '<b>「断开连接并删除运行时」</b> → 确认「是」，并在右侧资源面板核实<b>「您有 0 个有效会话」</b>'
        '（请勿仅通过“管理会话”弹窗终止，避免已知前端异常导致持续扣费）。'
        '</div>'
    )


def format_progress_markdown(event: dict | None = None) -> str:
    """Format a streaming progress event into clean Chinese Markdown."""
    if not event:
        return '### 当前状态：待命\n配置好左侧参数后，点击「开始生成无声视频」。'

    stage = event.get('stage', 'starting')
    title = _STAGE_TITLES.get(stage, stage)
    label = event.get('label') or title
    lines = [f'### {title}', f'**进展：** {label}']

    metrics = []
    if event.get('current') is not None and event.get('total'):
        pct = event.get('percent')
        pct_str = f' ({pct:.1f}%)' if pct is not None else ''
        metrics.append(f"进度 `{event['current']}/{event['total']}`{pct_str}")
    if event.get('speed'):
        metrics.append(f"速度 `{event['speed']}`")
    if event.get('eta'):
        metrics.append(f"预计剩余 `{event['eta']}`")
    if event.get('elapsed_s') is not None:
        metrics.append(f"阶段耗时 `{event['elapsed_s']:.2f} s`")
    if metrics:
        lines.append(' · '.join(metrics))

    if event.get('output_dir'):
        lines.append(f"输出目录：`{event['output_dir']}`")
    return '\n\n'.join(lines)


def preview_init_image(image_path, bg_choice='白底 (#FFFFFF)', work_dir=None) -> tuple[str | None, str]:
    """Preprocess an uploaded reference image to 640x384 centered RGB PNG for instant preview."""
    if not image_path:
        return None, '未选择参考图（i2v 模式需要上传参考图或点击下方按钮载入默认测试图）。'
    src = Path(image_path)
    if not src.is_file():
        return None, f'参考图文件不存在：{src}'
    out_dir = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / 'h3-studio-preview'
    out_dir.mkdir(parents=True, exist_ok=True)
    bg_rgb = normalize_bg_color(bg_choice)
    tag = 'white' if bg_rgb == (255, 255, 255) else 'black' if bg_rgb == (0, 0, 0) else 'custom'
    dst = out_dir / f'preview_{int(time.time() * 1000)}_{tag}.png'
    info = prepare_init_image(src, dst, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, bg_color=bg_rgb)
    src_dim = f"{info['src_size'][0]}×{info['src_size'][1]}" if info.get('src_size') else '原始尺寸'
    msg = (
        f"预处理完成：{src_dim} → {info['dst_size'][0]}×{info['dst_size'][1]} RGB PNG"
        f"（{bg_choice}，居中不拉扁，后端：{info['backend']}，{info['size_bytes']:,} bytes）"
    )
    return str(dst), msg


def apply_preset(preset_label: str) -> tuple[str, str]:
    """Return (prompt_text, description_markdown) for a selected preset."""
    if not preset_label:
        return '', '未选择模板，可自由编写英文提示词（建议末尾保留无声约束）。'
    preset = get_preset(preset_label)
    desc = f"**模板说明（适用 `{preset['mode']}`）：** {preset['description']}"
    return preset['prompt'], desc


def sync_and_unmount_drive(timeout_ms: int = 240000) -> str:
    """Flush and unmount Google Drive safely before disconnecting Colab runtime."""
    try:
        from google.colab import drive
    except ImportError:
        return (
            '当前不是 Google Colab 环境，跳过 drive.flush_and_unmount()。'
            '在 Colab 中点击此按钮会自动同步并卸载 Google Drive。'
        )
    drive.flush_and_unmount(timeout_ms=timeout_ms)
    return (
        'DRIVE_SYNCED：Google Drive 已完成同步并安全卸载！'
        '请立即点击 Colab 右上角连接状态下拉箭头 →「断开连接并删除运行时」→ 确认「是」，'
        '并在右侧资源面板核实「您有 0 个有效会话」。'
    )


def _supports_kwarg(callable_obj, name: str) -> bool:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def build_studio(
    cli_path=None,
    models=None,
    output_root=None,
    cache_root=None,
    report=None,
    repo_root=None,
    gr_module=None,
):
    """Build the Gradio 4/5 compatible Blocks interface for MiniMax-H3."""
    if gr_module is None:
        try:
            import gradio as gr
        except ImportError as exc:
            raise RuntimeError('未安装 gradio；在 Colab 中可执行 pip install -q gradio 后重试') from exc
    else:
        gr = gr_module

    repo_dir = Path(repo_root) if repo_root else Path(__file__).resolve().parent
    default_ref = repo_dir / 'assets' / 'ref_640x384.png'
    out_root = Path(output_root) if output_root else Path('/content/drive/MyDrive/minimax-h3-colab/outputs')
    preview_dir = Path(tempfile.gettempdir()) / 'h3-studio-preview'
    default_preset = PROMPT_PRESETS[1]  # character_bounce for i2v default

    blocks_kwargs = dict(title='MiniMax-H3 中文视频工作台')
    if _supports_kwarg(gr.Blocks, 'css'):
        blocks_kwargs['css'] = STUDIO_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(format_status_banner(report=report, models=models, cli_path=cli_path, cache_root=cache_root))

        with gr.Row():
            with gr.Column(scale=5):
                mode_radio = gr.Radio(
                    choices=['i2v', 't2v'],
                    value='i2v',
                    label='生成模式（i2v 图生视频 / t2v 文生视频）',
                )
                with gr.Row():
                    init_img_input = gr.Image(
                        type='filepath',
                        label='上传参考图（i2v 首帧，支持任意比例或透明 PNG）',
                    )
                    preview_img = gr.Image(
                        type='filepath',
                        interactive=False,
                        label='即时预处理预览（640×384 居中不拉扁）',
                    )
                with gr.Row():
                    bg_radio = gr.Radio(
                        choices=BG_CHOICES,
                        value=BG_CHOICES[0],
                        label='缩放填充背景色',
                    )
                    load_default_btn = gr.Button('载入默认测试图 (ref_640x384.png)')
                preview_status = gr.Markdown(
                    value='上传参考图后自动等比缩放并居中填充至 640×384 RGB PNG。'
                )

                preset_dropdown = gr.Dropdown(
                    choices=PRESET_LABELS,
                    value=f"[{default_preset['mode']}] {default_preset['name']}",
                    label='镜头与动作预设模板（选中自动填入英文提示词）',
                )
                preset_desc = gr.Markdown(
                    value=f"**模板说明（适用 `{default_preset['mode']}`）：** {default_preset['description']}"
                )
                prompt_box = gr.Textbox(
                    label='提示词（推荐英文，默认自动保留无声约束避免杂音）',
                    value=default_preset['prompt'],
                    lines=4,
                    placeholder='输入英文提示词，或从上方下拉选择模板后微调...',
                )

                frame_dropdown = gr.Dropdown(
                    choices=FRAME_LABELS,
                    value=frame_label_for(124),
                    label='时长 / 帧数（严格 17k+5 网格，24 fps）',
                )
                with gr.Row():
                    steps_slider = gr.Slider(
                        minimum=8, maximum=40, step=1, value=20,
                        label='采样步数（默认 20）',
                    )
                    seed_number = gr.Number(
                        value=42, precision=0,
                        label='随机种子（默认 42）',
                    )
                    random_seed_chk = gr.Checkbox(
                        value=False,
                        label='随机种子',
                    )
                tag_box = gr.Textbox(
                    label='输出目录标签（可选）',
                    value='studio',
                    placeholder='例如 studio-i2v',
                )
                generate_btn = gr.Button('🚀 开始生成无声视频', variant='primary')

            with gr.Column(scale=6):
                progress_md = gr.Markdown(
                    value=format_progress_markdown(None),
                    elem_classes=['h3-progress-box'],
                )
                log_box = gr.Textbox(
                    label='实时推理日志（最新 120 行）',
                    value='',
                    lines=12,
                    max_lines=18,
                    interactive=False,
                )
                video_player = gr.Video(label='成片在线预览（无声 MP4）')
                download_file = gr.File(label='一键下载 MP4 文件')
                drive_path_box = gr.Textbox(
                    label='Drive 持久化存档路径与校验摘要',
                    value='',
                    interactive=False,
                    lines=2,
                )
                unmount_btn = gr.Button('💾 同步并卸载网盘（准备释放 GPU）', variant='secondary')
                unmount_status = gr.Markdown(value='')

        # --- Event handlers ---
        def _on_image_or_bg(img_path, bg_choice):
            return preview_init_image(img_path, bg_choice, work_dir=preview_dir)

        def _on_load_default(bg_choice):
            if not default_ref.is_file():
                return None, None, f'未找到仓库默认测试图：{default_ref}'
            prev_path, msg = preview_init_image(str(default_ref), bg_choice, work_dir=preview_dir)
            return str(default_ref), prev_path, msg

        def _on_mode_change(mode):
            if mode == 't2v':
                t2v_preset = get_preset('sunrise_lake')
                return (
                    f"[{t2v_preset['mode']}] {t2v_preset['name']}",
                    t2v_preset['prompt'],
                    f"**模板说明（适用 `{t2v_preset['mode']}`）：** {t2v_preset['description']}",
                    frame_label_for(39),
                )
            i2v_preset = get_preset('character_bounce')
            return (
                f"[{i2v_preset['mode']}] {i2v_preset['name']}",
                i2v_preset['prompt'],
                f"**模板说明（适用 `{i2v_preset['mode']}`）：** {i2v_preset['description']}",
                frame_label_for(124),
            )

        def _on_generate(mode, img_path, bg_choice, prompt_text, frame_label,
                         steps, seed, use_random_seed, tag_text):
            logs = []

            def _log_tail():
                return '\n'.join(logs[-120:])

            if not cli_path or not models:
                err_md = format_progress_markdown(dict(
                    stage='error',
                    label='未绑定已验证的 sd-cli 或模型权重，请通过 h3_studio.ipynb 在 Colab GPU 中启动。',
                ))
                yield err_md, _log_tail(), None, None, ''
                return

            try:
                frames = validate_frames(parse_frame_choice(frame_label))
                final_prompt = compose_prompt(preset=None, custom_prompt=prompt_text, ensure_silent=True)
                actual_steps = int(steps)
                actual_seed = random.randint(1, 2**31 - 1) if use_random_seed else int(seed)
            except Exception as exc:
                err_md = format_progress_markdown(dict(stage='error', label=f'参数检查未通过：{exc}'))
                yield err_md, _log_tail(), None, None, ''
                return

            prepared_img = None
            if mode == 'i2v':
                if not img_path:
                    err_md = format_progress_markdown(dict(
                        stage='error',
                        label='i2v 图生视频模式必须先上传参考图，或点击「载入默认测试图」。',
                    ))
                    yield err_md, _log_tail(), None, None, ''
                    return
                try:
                    pre_path, pre_msg = preview_init_image(img_path, bg_choice, work_dir=preview_dir)
                    prepared_img = pre_path
                    logs.append(f'[预处理] {pre_msg}')
                except Exception as exc:
                    err_md = format_progress_markdown(dict(stage='error', label=f'参考图预处理失败：{exc}'))
                    yield err_md, _log_tail(), None, None, ''
                    return

            clean_tag = ''.join(ch if ch.isalnum() or ch in '-_' else '-' for ch in (tag_text or '').strip()).strip('-')
            run_tag = f'{clean_tag}-{mode}' if clean_tag else f'studio-{mode}'
            logs.append(f'[任务] mode={mode}, frames={frames}, steps={actual_steps}, seed={actual_seed}')
            yield (
                format_progress_markdown(dict(stage='starting', label=f'准备启动（seed={actual_seed}，{frames} 帧）')),
                _log_tail(), None, None, '',
            )

            try:
                for event in rt.generate_silent_stream(
                    cli_path, models, out_root, final_prompt,
                    frames=frames, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
                    steps=actual_steps, seed=actual_seed,
                    init_img=prepared_img, tag=run_tag,
                ):
                    line = event.get('line')
                    if line:
                        logs.append(line)
                    elif event.get('label'):
                        logs.append(f"[{event.get('stage', 'info')}] {event['label']}")

                    if event.get('type') == 'done':
                        mp4_path = event['video']
                        s = event.get('success') or {}
                        summary = (
                            f"MP4 存档：{mp4_path}\n"
                            f"尺寸：{s.get('width')}×{s.get('height')} | 帧数：{s.get('nb_frames')} | "
                            f"时长：{s.get('duration')}s | 大小：{s.get('size_bytes', 0):,} bytes | 无音轨已核验"
                        )
                        yield (
                            format_progress_markdown(event),
                            _log_tail(),
                            mp4_path,
                            mp4_path,
                            summary,
                        )
                    else:
                        yield (
                            format_progress_markdown(event),
                            _log_tail(),
                            None,
                            None,
                            event.get('output_dir', ''),
                        )
            except Exception as exc:
                logs.append(f'[ERROR] {exc}')
                yield (
                    format_progress_markdown(dict(stage='error', label=str(exc))),
                    _log_tail(),
                    None,
                    None,
                    '',
                )

        init_img_input.change(
            _on_image_or_bg,
            inputs=[init_img_input, bg_radio],
            outputs=[preview_img, preview_status],
        )
        bg_radio.change(
            _on_image_or_bg,
            inputs=[init_img_input, bg_radio],
            outputs=[preview_img, preview_status],
        )
        load_default_btn.click(
            _on_load_default,
            inputs=[bg_radio],
            outputs=[init_img_input, preview_img, preview_status],
        )
        preset_dropdown.change(
            apply_preset,
            inputs=[preset_dropdown],
            outputs=[prompt_box, preset_desc],
        )
        mode_radio.change(
            _on_mode_change,
            inputs=[mode_radio],
            outputs=[preset_dropdown, prompt_box, preset_desc, frame_dropdown],
        )
        generate_btn.click(
            _on_generate,
            inputs=[
                mode_radio, init_img_input, bg_radio, prompt_box,
                frame_dropdown, steps_slider, seed_number, random_seed_chk, tag_box,
            ],
            outputs=[progress_md, log_box, video_player, download_file, drive_path_box],
        )
        unmount_btn.click(
            sync_and_unmount_drive,
            inputs=[],
            outputs=[unmount_status],
        )

    return demo


def launch_studio(
    cli_path=None,
    models=None,
    output_root=None,
    cache_root=None,
    report=None,
    repo_root=None,
    share: bool = True,
    inline: bool = True,
    server_port: int | None = None,
    debug: bool = False,
):
    """Build, queue, and launch the Gradio studio workbench."""
    demo = build_studio(
        cli_path=cli_path,
        models=models,
        output_root=output_root,
        cache_root=cache_root,
        report=report,
        repo_root=repo_root,
    )
    if hasattr(demo, 'queue'):
        demo.queue()
    launch_kwargs = dict(share=share, inline=inline, debug=debug)
    if server_port is not None:
        launch_kwargs['server_port'] = server_port
    if _supports_kwarg(demo.launch, 'css') and not _supports_kwarg(type(demo), 'css'):
        launch_kwargs['css'] = STUDIO_CSS
    if output_root and _supports_kwarg(demo.launch, 'allowed_paths'):
        launch_kwargs['allowed_paths'] = [str(output_root), str(Path(tempfile.gettempdir()))]
    return demo.launch(**launch_kwargs)
