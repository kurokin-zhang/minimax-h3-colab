"""Local standardized Colab job generator for MiniMax-H3 silent video inference.

Preprocesses arbitrary reference images into strict 640x384 centered RGB PNGs
locally and emits a self-contained Colab Python script ready for single-cell execution.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import time

from h3_utils import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    VALID_FRAMES,
    compose_prompt,
    list_presets,
    normalize_bg_color,
    prepare_init_image,
    validate_frames,
)

REPO_URL = 'https://github.com/kurokin-zhang/minimax-h3-colab.git'


def _format_b64_literal(raw_bytes: bytes) -> str:
    b64 = base64.b64encode(raw_bytes).decode('ascii')
    lines = textwrap.wrap(b64, 76)
    return '\n'.join(lines)


def _sanitize_tag(tag: str) -> str:
    cleaned = ''.join(ch if ch.isalnum() or ch in '-_' else '-' for ch in (tag or '').strip()).strip('-')
    return cleaned or 'job'


def generate_colab_job_script(
    *,
    mode: str,
    prompt: str = '',
    preset: str | None = None,
    image: str | Path | None = None,
    frames: int | None = None,
    steps: int = 20,
    seed: int = 42,
    bg_color='white',
    tag: str | None = None,
    out_script: str | Path | None = None,
    prepared_image_path: str | Path | None = None,
    download_mp4: bool = True,
    unmount_drive: bool = True,
    ensure_silent: bool = True,
) -> dict:
    """Prepare inputs locally and render a self-contained Colab execution script."""
    mode = (mode or '').strip().lower()
    if mode not in ('i2v', 't2v'):
        raise ValueError(f'不支持的 --mode：{mode!r}（仅支持 i2v 或 t2v）')

    default_frames = 124 if mode == 'i2v' else 39
    actual_frames = validate_frames(default_frames if frames is None else frames)
    if steps < 1 or steps > 100:
        raise ValueError(f'步数 --steps 超出合理范围（1..100）：{steps}')

    if mode == 'i2v' and not image:
        raise ValueError('i2v 模式必须通过 --image 提供参考图路径')

    final_prompt = compose_prompt(preset=preset, custom_prompt=prompt, ensure_silent=ensure_silent)
    bg_rgb = normalize_bg_color(bg_color)
    run_tag = _sanitize_tag(tag or (f'{mode}-{actual_frames}f'))

    init_b64 = ''
    init_sha256 = ''
    img_info = None
    if mode == 'i2v':
        if prepared_image_path:
            dst_img = Path(prepared_image_path)
            img_info = prepare_init_image(
                image, dst_img, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, bg_color=bg_rgb
            )
            raw_png = dst_img.read_bytes()
        else:
            with tempfile.TemporaryDirectory(prefix='h3_job_') as tmpdir:
                dst_img = Path(tmpdir) / 'init_640x384.png'
                img_info = prepare_init_image(
                    image, dst_img, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, bg_color=bg_rgb
                )
                raw_png = dst_img.read_bytes()
                img_info['dst'] = '(embedded base64 in script)'
        init_sha256 = hashlib.sha256(raw_png).hexdigest()
        init_b64 = _format_b64_literal(raw_png)

    generated_at = time.strftime('%Y-%m-%d %H:%M:%S')
    script_lines = [
        '#!/usr/bin/env python3',
        f'"""Auto-generated MiniMax-H3 Colab job script ({generated_at}).',
        '',
        f'Mode: {mode} | Frames: {actual_frames} ({actual_frames / 24:.2f}s @ 24fps) | Steps: {steps} | Seed: {seed}',
        'Paste and run in a Colab L4/A100 (High-RAM) cell, or run via `%run <script.py>`.',
        '"""',
        'import base64',
        'import hashlib',
        'import json',
        'import os',
        'from pathlib import Path',
        'import shutil',
        'import subprocess as sp',
        'import sys',
        'import time',
        '',
        f'MODE = {mode!r}',
        f'PROMPT = {final_prompt!r}',
        f'FRAMES = {actual_frames}',
        f'WIDTH = {DEFAULT_WIDTH}',
        f'HEIGHT = {DEFAULT_HEIGHT}',
        f'STEPS = {int(steps)}',
        f'SEED = {int(seed)}',
        f'TAG = {run_tag!r}',
        f'REPO_URL = {REPO_URL!r}',
        f'DOWNLOAD_MP4 = {bool(download_mp4)!r}',
        f'UNMOUNT_DRIVE = {bool(unmount_drive)!r}',
        f'INIT_IMG_SHA256 = {init_sha256!r}',
        'INIT_IMG_B64 = """',
        init_b64,
        '""".strip()',
        '',
        '',
        'def _print_progress(event):',
        '    kind = event.get("type")',
        '    if kind == "progress":',
        '        parts = [f"[{event.get(\'stage\', \'run\')}]", event.get("label", "")]',
        '        if event.get("percent") is not None:',
        '            parts.append(f"({event[\'percent\']:.1f}%)")',
        '        print(" ".join(p for p in parts if p), flush=True)',
        '    elif kind in ("stage", "done"):',
        '        print(f"[{event.get(\'stage\', kind)}] {event.get(\'label\', \'\')}", flush=True)',
        '',
        '',
        'def main():',
        '    from google.colab import drive, files',
        '    if not os.path.ismount("/content/drive"):',
        '        drive.mount("/content/drive")',
        '',
        '    root = Path("/content/drive/MyDrive/minimax-h3-colab")',
        '    assert root.parent.is_dir() and os.path.ismount("/content/drive"), "Drive 未成功挂载"',
        '    cache = root / "model-cache"',
        '    outputs_dir = root / "outputs"',
        '    logs_root = root / "logs"',
        '    outputs_dir.mkdir(parents=True, exist_ok=True)',
        '    logs_root.mkdir(parents=True, exist_ok=True)',
        '    assert (cache / "complete-manifest.json").is_file(), (',
        '        "未检测到 Drive 缓存 complete-manifest.json，请先在 CPU 运行 h3_resume.ipynb 缓存 32.45 GiB 权重"',
        '    )',
        '',
        '    src = Path("/content/h3-src")',
        '    if not src.exists():',
        '        sp.run(["git", "clone", "--depth", "1", "--branch", "main", REPO_URL, str(src)], check=True)',
        '    else:',
        '        sp.run(["git", "-C", str(src), "fetch", "--depth", "1", "origin", "main"], check=True)',
        '        sp.run(["git", "-C", str(src), "checkout", "-q", "FETCH_HEAD"], check=True)',
        '    if str(src) not in sys.path:',
        '        sys.path.insert(0, str(src))',
        '',
        '    import resource_utils as ru',
        '    import h3_runtime as h3',
        '    from h3_utils import read_png_info',
        '',
        '    report = ru.resource_report()',
        '    ru.require_resources(report, min_ram_gib=28, min_disk_gib=20, min_vram_gib=14)',
        '    manifest = json.loads((src / "model_manifest.json").read_text(encoding="utf-8"))',
        '    models = h3.resolve_cached_models(manifest, cache)',
        '    print("MODELS_READY:", list(models.keys()), flush=True)',
        '',
        '    gpu_cap = report["gpu"][0]["compute_capability"]',
        '    run_log_dir = logs_root / ("job-" + time.strftime("%Y%m%d-%H%M%S"))',
        '    run_log_dir.mkdir(parents=True, exist_ok=True)',
        '    (run_log_dir / "hardware.json").write_text(',
        '        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"',
        '    )',
        '',
        '    cli = h3.find_cached_cli(gpu_cap, workdir="/content/h3-work", persistent_logs_root=logs_root)',
        '    if cli is None:',
        '        deps = "/content/h3-python-deps"',
        '        sp.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", deps,',
        '                "-r", str(src / "requirements.lock")], check=True)',
        '        os.environ["PATH"] = deps + "/bin:" + os.environ["PATH"]',
        '        cli = h3.find_or_build_h3("/content/h3-work", gpu_cap, run_log_dir, persistent_logs_root=logs_root)',
        '    else:',
        '        print("CLI_REUSED:", cli, flush=True)',
        '',
        '    init_img = None',
        '    if MODE == "i2v":',
        '        assert INIT_IMG_B64, "i2v 脚本缺少内嵌参考图数据"',
        '        raw = base64.b64decode(INIT_IMG_B64)',
        '        actual_sha = hashlib.sha256(raw).hexdigest()',
        '        assert actual_sha == INIT_IMG_SHA256, f"参考图 SHA256 校验不符: {actual_sha}"',
        '        init_path = Path("/content/h3-job-init.png")',
        '        init_path.write_bytes(raw)',
        '        png_info = read_png_info(init_path)',
        '        assert (png_info["width"], png_info["height"]) == (WIDTH, HEIGHT), f"参考图尺寸异常: {png_info}"',
        '        init_img = str(init_path)',
        '        print("INIT_IMG_READY:", init_img, png_info, flush=True)',
        '',
        '    video = h3.generate_silent(',
        '        cli, models, outputs_dir, PROMPT,',
        '        frames=FRAMES, width=WIDTH, height=HEIGHT,',
        '        steps=STEPS, seed=SEED, init_img=init_img, tag=TAG,',
        '        progress_callback=_print_progress,',
        '    )',
        '    success_json = video.parent / "SUCCESS.json"',
        '    assert success_json.is_file(), "缺少 SUCCESS.json，未确认生成成功"',
        '    print("SUCCESS_JSON:", success_json.read_text(encoding="utf-8"), flush=True)',
        '',
        '    local_copy = Path("/content") / f"H3-{TAG}-{video.parent.name}.mp4"',
        '    shutil.copyfile(video, local_copy)',
        '    print("VIDEO_ARCHIVE:", video, "SIZE:", video.stat().st_size, flush=True)',
        '',
        '    if UNMOUNT_DRIVE:',
        '        drive.flush_and_unmount(timeout_ms=240000)',
        '        print("H3_DRIVE_SYNCED", flush=True)',
        '',
        '    if DOWNLOAD_MP4:',
        '        files.download(str(local_copy))',
        '        print("DOWNLOAD_TRIGGERED:", local_copy, flush=True)',
        '',
        '    print("H3_JOB_DONE: 请在右上角下拉菜单点击「断开连接并删除运行时」并核实 0 个有效会话。", flush=True)',
        '',
        '',
        'if __name__ == "__main__":',
        '    main()',
        '',
    ]
    script_text = '\n'.join(script_lines)

    out_path = None
    if out_script is not None:
        out_path = Path(out_script)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(script_text, encoding='utf-8')

    return dict(
        mode=mode,
        frames=actual_frames,
        duration_s=round(actual_frames / 24, 2),
        steps=int(steps),
        seed=int(seed),
        tag=run_tag,
        prompt=final_prompt,
        bg_color=bg_rgb,
        init_img_info=img_info,
        init_img_sha256=init_sha256 or None,
        out_script=str(out_path) if out_path else None,
        script_text=script_text,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='h3_job.py',
        description='MiniMax-H3 本机标准化作业脚本生成器（自动预处理参考图并输出自包含 Colab 执行脚本）',
    )
    parser.add_argument('--list-presets', action='store_true', help='列出全部内置镜头/动作提示词模板后退出')
    parser.add_argument('--mode', choices=['i2v', 't2v'], default='i2v', help='生成模式：i2v 图生视频（默认）或 t2v 文生视频')
    parser.add_argument('--image', default=None, help='i2v 模式参考图路径（任意比例/透明 PNG，自动缩放白底居中至 640×384）')
    parser.add_argument('--preset', default=None, help='提示词模板 ID 或中文名称（可用 --list-presets 查看）')
    parser.add_argument('--prompt', default='', help='自定义或补充提示词（可与 --preset 组合使用）')
    parser.add_argument('--frames', type=int, default=None,
                        help=f'输出帧数（严格 17k+5 网格：{", ".join(map(str, VALID_FRAMES))}；默认 i2v=124, t2v=39）')
    parser.add_argument('--steps', type=int, default=20, help='采样步数（默认 20）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')
    parser.add_argument('--bg', default='white', help='参考图缩放填充背景色（white/black/#RRGGBB，默认 white）')
    parser.add_argument('--tag', default=None, help='输出目录标签（可选）')
    parser.add_argument('--out-script', default=None, help='生成的 Colab Python 脚本输出路径')
    parser.add_argument('--prepared-image', default=None, help='可选：额外保存本地预处理后的 640×384 PNG 路径')
    parser.add_argument('--no-download', action='store_true', help='不在 Colab 结束时自动调用 files.download()')
    parser.add_argument('--no-unmount', action='store_true', help='不在 Colab 结束时自动调用 drive.flush_and_unmount()')
    parser.add_argument('--json', dest='as_json', action='store_true', help='以 JSON 格式打印生成结果摘要')
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        presets = list_presets(None)
        if args.as_json:
            print(json.dumps(presets, ensure_ascii=False, indent=2))
        else:
            print('MiniMax-H3 内置提示词模板：')
            for idx, p in enumerate(presets, 1):
                print(f"  {idx}. [{p['mode']:4s}] {p['id']:18s} | {p['name']} — {p['description']}")
        return 0

    out_script = args.out_script
    if not out_script:
        out_script = f'h3_colab_job_{args.mode}_{time.strftime("%Y%m%d-%H%M%S")}.py'

    result = generate_colab_job_script(
        mode=args.mode,
        prompt=args.prompt,
        preset=args.preset,
        image=args.image,
        frames=args.frames,
        steps=args.steps,
        seed=args.seed,
        bg_color=args.bg,
        tag=args.tag,
        out_script=out_script,
        prepared_image_path=args.prepared_image,
        download_mp4=not args.no_download,
        unmount_drive=not args.no_unmount,
    )

    summary = {k: v for k, v in result.items() if k != 'script_text'}
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"已生成 Colab 标准作业脚本：{summary['out_script']}")
        print(f"  模式：{summary['mode']} | 帧数：{summary['frames']}（约 {summary['duration_s']}s）| 步数：{summary['steps']} | 种子：{summary['seed']}")
        if summary['init_img_info']:
            info = summary['init_img_info']
            print(f"  参考图：640×384 RGB PNG（后端：{info['backend']}，SHA256：{summary['init_img_sha256'][:12]}...）")
        print(f"  提示词：{summary['prompt']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
