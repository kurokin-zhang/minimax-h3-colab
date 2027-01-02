#!/usr/bin/env python3
"""MiniMax-H3 本机可视化调动工作台（纯 Python 标准库服务端）.

提供本地中文网页工作台（默认 http://127.0.0.1:8765），支持：
- 参考图拖拽/上传即时预处理为严格 640×384 RGB PNG（白底/黑底居中）
- 8 组内置中文镜头/动作模板选择与自由编辑
- 仅使用 antigravity 下的 Gemini 模型通过 `orca agent launch` 自动调度 Colab 出片
- 生成自包含 Colab 脚本（支持手动粘贴兜底）
- 扫描本机成片库（local_runs/ 与桌面 H3 视频）并支持 HTTP Range 拖动播放
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, quote, urlparse
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h3_job
import h3_utils

DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 32 * 1024 * 1024  # 32 MiB

COLAB_STUDIO_URL = (
    'https://colab.research.google.com/github/'
    'kurokin-zhang/minimax-h3-colab/blob/main/h3_studio.ipynb'
)
COLAB_RESUME_URL = (
    'https://colab.research.google.com/github/'
    'kurokin-zhang/minimax-h3-colab/blob/main/h3_resume.ipynb'
)
ORCA_WORKTREE_SELECTOR = (
    r'id:4958e1db-8173-4563-ae86-89a104378d7c::G:\Codex项目\日常使用'
)

# 严格仅暴露 antigravity 下的 Gemini 模型，绝不包含其他厂商/执行器
GEMINI_MODELS = (
    {
        'id': 'gemini-4-neon:high',
        'agent': 'antigravity',
        'model': 'gemini-4-neon',
        'effort': 'high',
        'label': 'Gemini Neon (High)',
        'badge': '默认推荐',
        'description': '综合理解与 Colab 网页自动化最稳妥，推荐作为日常主力。',
    },
    {
        'id': 'gemini-4-hydrogen:high',
        'agent': 'antigravity',
        'model': 'gemini-4-hydrogen',
        'effort': 'high',
        'label': 'Gemini Hydrogen (High)',
        'badge': '轻快高配',
        'description': '响应更轻快，适合常规单步调度执行。',
    },
    {
        'id': 'gemini-4-neon:medium',
        'agent': 'antigravity',
        'model': 'gemini-4-neon',
        'effort': 'medium',
        'label': 'Gemini Neon (Medium)',
        'badge': '均衡省时',
        'description': '均衡档位，在保持准确度的同时缩短思考耗时。',
    },
)

GEMINI_MODEL_MAP = {item['id']: item for item in GEMINI_MODELS}
DEFAULT_MODEL_ID = GEMINI_MODELS[0]['id']

GPU_PREFERENCES = (
    {
        'id': 'a100',
        'label': 'A100 优先（推荐 5 秒）',
        'colab_runtime': 'A100 GPU + 高 RAM',
        'description': '40GB 显存，124 帧（5.17 秒）实测通过，出片速度最快。',
    },
    {
        'id': 'l4',
        'label': 'L4 优先（省额度）',
        'colab_runtime': 'L4 GPU + 高 RAM',
        'description': '22.5GB 显存，39–73 帧（1.63–3.04 秒）省计算单元。',
    },
)
GPU_PREFERENCE_MAP = {item['id']: item for item in GPU_PREFERENCES}
DEFAULT_GPU_ID = 'a100'

_DATA_URL_RE = re.compile(
    r'^data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,(?P<data>.+)$',
    re.DOTALL,
)
_MIME_EXT_MAP = {
    'image/png': '.png',
    'image/jpeg': '.jpg',
    'image/jpg': '.jpg',
    'image/webp': '.webp',
    'image/bmp': '.bmp',
    'image/gif': '.gif',
}
_DESKTOP_VIDEO_RE = re.compile(r'^(h3-.*\.mp4|h3-silent\.mp4)$', re.IGNORECASE)
_JOB_ID_RE = re.compile(r'^[A-Za-z0-9._-]+$')


def _no_window_flags() -> int:
    if os.name == 'nt':
        return getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    return 0


def _human_size(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ('B', 'KB', 'MB', 'GB'):
        if val < 1024 or unit == 'GB':
            return f'{val:.0f} {unit}' if unit == 'B' else f'{val:.2f} {unit}'
        val /= 1024.0
    return f'{num_bytes} B'


def _format_ts(ts: float) -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))


def find_orca_cli() -> str | None:
    """Locate Orca CLI executable on Windows/POSIX even when launched via pythonw."""
    candidates: list[str] = []
    env_cmd = os.environ.get('ORCA_CLI_COMMAND')
    if env_cmd:
        candidates.append(env_cmd)
    which = shutil.which('orca')
    if which:
        candidates.append(which)
    local_app = os.environ.get('LOCALAPPDATA')
    if local_app:
        candidates.append(
            str(Path(local_app) / 'Programs' / 'orca' / 'resources' / 'bin' / 'orca.exe')
        )
    candidates.append(
        str(Path.home() / 'AppData' / 'Local' / 'Programs' / 'orca' / 'resources' / 'bin' / 'orca.exe')
    )
    for item in candidates:
        if item and Path(item).is_file():
            return str(Path(item))
    return None


def check_orca_status(timeout: float = 3.0) -> dict:
    """Probe whether Orca CLI is installed and its local runtime is reachable."""
    orca_bin = find_orca_cli()
    if not orca_bin:
        return {
            'orca_found': False,
            'orca_path': None,
            'reachable': False,
            'app_running': False,
            'runtime_state': 'missing',
            'app_version': None,
            'message': '未找到 orca 命令，仅可使用“生成 Colab 脚本”手动粘贴执行。',
        }
    try:
        proc = subprocess.run(
            [orca_bin, 'status', '--json'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            creationflags=_no_window_flags(),
        )
        raw_out = (proc.stdout or '').strip()
        if proc.returncode == 0 and raw_out:
            data = json.loads(raw_out)
            res = data.get('result') or {}
            app = res.get('app') or {}
            rt = res.get('runtime') or {}
            reachable = bool(rt.get('reachable'))
            app_running = bool(app.get('running'))
            state = rt.get('state') or ('ready' if reachable else 'offline')
            version = rt.get('appVersion')
            if reachable:
                msg = f'Orca 本机服务在线（v{version}），可直接一键调起 Gemini。' if version else 'Orca 本机服务在线，可直接一键调起 Gemini。'
            else:
                msg = '已找到 Orca，但桌面客户端尚未就绪，请先打开 Orca 后再一键启动。'
            return {
                'orca_found': True,
                'orca_path': orca_bin,
                'reachable': reachable,
                'app_running': app_running,
                'runtime_state': state,
                'app_version': version,
                'message': msg,
            }
        err = (proc.stderr or proc.stdout or '').strip().splitlines()
        detail = err[0] if err else f'exit={proc.returncode}'
        return {
            'orca_found': True,
            'orca_path': orca_bin,
            'reachable': False,
            'app_running': False,
            'runtime_state': 'unreachable',
            'app_version': None,
            'message': f'Orca 未就绪（{detail}），请确认 Orca 已打开；也可先生成脚本手动粘贴。',
        }
    except subprocess.TimeoutExpired:
        return {
            'orca_found': True,
            'orca_path': orca_bin,
            'reachable': False,
            'app_running': False,
            'runtime_state': 'timeout',
            'app_version': None,
            'message': '检测 Orca 状态超时，请稍后刷新或确认 Orca 客户端是否响应。',
        }
    except Exception as exc:
        return {
            'orca_found': True,
            'orca_path': orca_bin,
            'reachable': False,
            'app_running': False,
            'runtime_state': 'error',
            'app_version': None,
            'message': f'检测 Orca 状态出错：{exc}',
        }


def resolve_gemini_model(model_id: str | None = None, model: str | None = None, effort: str | None = None) -> dict:
    """Resolve and strictly validate a Gemini model spec under antigravity."""
    if model_id:
        key = str(model_id).strip()
        if key in GEMINI_MODEL_MAP:
            return dict(GEMINI_MODEL_MAP[key])
        raise ValueError(
            f'不支持的执行模型：{model_id!r}（仅允许 antigravity 下的 Gemini 预设：'
            f'{", ".join(GEMINI_MODEL_MAP.keys())}）'
        )
    if model:
        m = str(model).strip()
        e = str(effort or 'high').strip().lower()
        combo = f'{m}:{e}'
        if combo in GEMINI_MODEL_MAP:
            return dict(GEMINI_MODEL_MAP[combo])
        raise ValueError(
            f'仅允许使用 antigravity 下的 Gemini 预设模型，收到 model={model!r}, effort={effort!r}'
        )
    return dict(GEMINI_MODEL_MAP[DEFAULT_MODEL_ID])


def resolve_gpu_preference(gpu_id: str | None = None) -> dict:
    key = (gpu_id or DEFAULT_GPU_ID).strip().lower()
    if key in GPU_PREFERENCE_MAP:
        return dict(GPU_PREFERENCE_MAP[key])
    raise ValueError(f'不支持的显卡偏好：{gpu_id!r}（仅支持 a100 或 l4）')


def decode_uploaded_image(image_base64: str, filename: str | None = None) -> tuple[bytes, str]:
    """Decode base64/data-URL uploaded image bytes and infer a safe extension."""
    if not image_base64 or not isinstance(image_base64, str):
        raise ValueError('未提供参考图内容')
    text = image_base64.strip()
    ext = ''
    match = _DATA_URL_RE.match(text)
    if match:
        mime = match.group('mime').lower()
        ext = _MIME_EXT_MAP.get(mime, '')
        payload = match.group('data')
    else:
        payload = text

    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception:
        try:
            raw = base64.b64decode(payload)
        except Exception as exc:
            raise ValueError('参考图 Base64 数据格式无效') from exc

    if not raw:
        raise ValueError('参考图文件内容为空')
    if len(raw) > 25 * 1024 * 1024:
        raise ValueError('参考图文件过大（上限 25 MB），请压缩后再上传')

    if not ext and filename:
        suffix = Path(filename).suffix.lower()
        if suffix in ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'):
            ext = suffix
    if not ext:
        if raw.startswith(b'\x89PNG\r\n\x1a\n'):
            ext = '.png'
        elif raw.startswith(b'\xff\xd8\xff'):
            ext = '.jpg'
        elif raw.startswith(b'RIFF') and raw[8:12] == b'WEBP':
            ext = '.webp'
        elif raw.startswith(b'BM'):
            ext = '.bmp'
        else:
            ext = '.png'
    return raw, ext


def build_agent_prompt(
    *,
    job_id: str,
    script_path: Path,
    job_json_path: Path,
    target_mp4_path: Path,
    video_mode: str,
    frames: int,
    gpu_spec: dict,
    prompt_text: str,
) -> str:
    """Build a concise, unambiguous Chinese instruction for the Gemini agent session."""
    mode_label = '图生视频（I2V）' if video_mode == 'i2v' else '文生视频（T2V）'
    duration_s = round(frames / h3_utils.DEFAULT_FPS, 2)
    prompt_brief = prompt_text.replace('\n', ' ').strip()
    if len(prompt_brief) > 140:
        prompt_brief = prompt_brief[:137] + '...'
    return (
        f'执行 MiniMax-H3 本机工作台视频生成任务 {job_id}（{mode_label}，{frames} 帧约 {duration_s}s，推荐运行时：{gpu_spec["colab_runtime"]}）。\n'
        f'1. 直接读取已生成的自包含 Colab 脚本：{script_path}\n'
        f'2. 在本机已登录的 Chrome Google Colab 中打开或新建笔记本，将运行时切换为「{gpu_spec["colab_runtime"]}」，'
        f'在单个代码单元格中完整运行该脚本（参考图已 base64 内嵌校验，无需手动改代码；提示词摘要：{prompt_brief}）。\n'
        f'3. 等待推理输出 SUCCESS.json、H3_DRIVE_SYNCED 与浏览器自动下载成片 MP4；将成片复制一份保存到：{target_mp4_path}。\n'
        f'4. 完成后务必在 Colab 右上角连接状态下拉菜单点击「断开连接并删除运行时」并确认，在右侧资源面板核实「您有 0 个有效会话」（防止继续扣计算单元）。\n'
        f'5. 更新元数据文件 {job_json_path}：成功时设 status="completed"、output_video="{target_mp4_path}" 与 completed_at；'
        f'若失败设 status="failed" 并写入 error 原因。'
    )


def build_orca_launch_command(
    *,
    orca_bin: str,
    model_spec: dict,
    agent_prompt: str,
    worktree_selector: str = ORCA_WORKTREE_SELECTOR,
) -> list[str]:
    """Construct the exact `orca agent launch` argv strictly pinned to antigravity + Gemini."""
    if model_spec.get('agent') != 'antigravity':
        raise ValueError(f'安全限制：仅允许 antigravity 执行器，收到 {model_spec.get("agent")!r}')
    if not str(model_spec.get('model', '')).startswith('gemini-'):
        raise ValueError(f'安全限制：仅允许 Gemini 模型，收到 {model_spec.get("model")!r}')
    return [
        orca_bin,
        'agent',
        'launch',
        '--environment',
        'local',
        '--agent',
        'antigravity',
        '--model',
        model_spec['model'],
        '--effort',
        model_spec['effort'],
        '--worktree',
        worktree_selector,
        '--prompt',
        agent_prompt,
        '--json',
    ]


@dataclass
class WorkbenchContext:
    repo_root: Path
    ui_dir: Path
    runs_dir: Path
    desktop_dir: Path
    example_image: Path
    worktree_selector: str = ORCA_WORKTREE_SELECTOR
    orca_status_cache_ttl: float = 4.0

    def __post_init__(self) -> None:
        self._status_lock = threading.Lock()
        self._status_cache: tuple[float, dict] | None = None
        self._launch_lock = threading.Lock()

    def get_orca_status(self, force_refresh: bool = False) -> dict:
        now = time.monotonic()
        with self._status_lock:
            if not force_refresh and self._status_cache is not None:
                ts, cached = self._status_cache
                if now - ts < self.orca_status_cache_ttl:
                    return dict(cached)
        fresh = check_orca_status()
        with self._status_lock:
            self._status_cache = (time.monotonic(), fresh)
        return dict(fresh)

    def create_run_dir(self, video_mode: str) -> tuple[str, Path]:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        base_id = f'{time.strftime("%Y%m%d-%H%M%S")}-{video_mode}'
        with self._launch_lock:
            job_id = base_id
            idx = 2
            while (self.runs_dir / job_id).exists():
                job_id = f'{base_id}-{idx}'
                idx += 1
            run_dir = self.runs_dir / job_id
            run_dir.mkdir(parents=True, exist_ok=False)
            return job_id, run_dir

    def _safe_run_dir(self, job_id: str) -> Path | None:
        if not job_id or not _JOB_ID_RE.fullmatch(job_id):
            return None
        candidate = (self.runs_dir / job_id).resolve()
        runs_resolved = self.runs_dir.resolve()
        try:
            candidate.relative_to(runs_resolved)
        except ValueError:
            return None
        return candidate if candidate.is_dir() else None

    def list_videos(self) -> tuple[list[dict], dict[str, Path]]:
        items: list[dict] = []
        index: dict[str, Path] = {}

        # 1. Scan local_runs/**/*.mp4
        if self.runs_dir.is_dir():
            for mp4 in self.runs_dir.rglob('*.mp4'):
                if not mp4.is_file():
                    continue
                try:
                    rel = mp4.resolve().relative_to(self.runs_dir.resolve()).as_posix()
                except ValueError:
                    continue
                vid_id = f'run:{rel}'
                stat = mp4.stat()
                job_meta = {}
                job_json = mp4.parent / 'job.json'
                if job_json.is_file():
                    try:
                        job_meta = json.loads(job_json.read_text(encoding='utf-8'))
                    except Exception:
                        job_meta = {}
                index[vid_id] = mp4.resolve()
                items.append({
                    'id': vid_id,
                    'name': mp4.name,
                    'title': job_meta.get('job_id') or mp4.stem,
                    'source': 'local_run',
                    'source_label': '工作台成片',
                    'size_bytes': stat.st_size,
                    'size_human': _human_size(stat.st_size),
                    'mtime': stat.st_mtime,
                    'mtime_str': _format_ts(stat.st_mtime),
                    'path': str(mp4.resolve()),
                    'url': f'/api/video-file?id={quote(vid_id, safe="")}',
                    'download_url': f'/api/video-file?id={quote(vid_id, safe="")}&download=1',
                    'job_id': job_meta.get('job_id'),
                    'video_mode': job_meta.get('video_mode'),
                    'frames': job_meta.get('frames'),
                    'prompt': job_meta.get('prompt'),
                })

        # 2. Scan Desktop for H3-*.mp4 and h3-silent.mp4
        if self.desktop_dir.is_dir():
            for entry in self.desktop_dir.iterdir():
                if not entry.is_file():
                    continue
                if not _DESKTOP_VIDEO_RE.match(entry.name):
                    continue
                vid_id = f'desktop:{entry.name}'
                stat = entry.stat()
                index[vid_id] = entry.resolve()
                items.append({
                    'id': vid_id,
                    'name': entry.name,
                    'title': entry.stem,
                    'source': 'desktop',
                    'source_label': '桌面成片',
                    'size_bytes': stat.st_size,
                    'size_human': _human_size(stat.st_size),
                    'mtime': stat.st_mtime,
                    'mtime_str': _format_ts(stat.st_mtime),
                    'path': str(entry.resolve()),
                    'url': f'/api/video-file?id={quote(vid_id, safe="")}',
                    'download_url': f'/api/video-file?id={quote(vid_id, safe="")}&download=1',
                    'job_id': None,
                    'video_mode': None,
                    'frames': None,
                    'prompt': None,
                })

        items.sort(key=lambda x: x['mtime'], reverse=True)
        return items, index

    def list_jobs(self) -> list[dict]:
        jobs: list[dict] = []
        if not self.runs_dir.is_dir():
            return jobs
        for child in self.runs_dir.iterdir():
            if not child.is_dir():
                continue
            meta_file = child / 'job.json'
            if not meta_file.is_file():
                continue
            try:
                data = json.loads(meta_file.read_text(encoding='utf-8'))
            except Exception:
                continue
            job_id = data.get('job_id') or child.name
            script_path = child / 'colab_job.py'
            init_path = child / 'init_640x384.png'

            # Detect completed output mp4 inside run folder
            found_mp4: Path | None = None
            preferred = child / 'output.mp4'
            if preferred.is_file():
                found_mp4 = preferred
            else:
                mp4s = sorted(child.glob('*.mp4'), key=lambda p: p.stat().st_mtime, reverse=True)
                if mp4s:
                    found_mp4 = mp4s[0]

            effective_status = data.get('status', 'unknown')
            video_id = None
            video_url = None
            if found_mp4 is not None:
                rel = found_mp4.resolve().relative_to(self.runs_dir.resolve()).as_posix()
                video_id = f'run:{rel}'
                video_url = f'/api/video-file?id={quote(video_id, safe="")}'
                if effective_status in ('launched', 'running', 'script_ready'):
                    effective_status = 'completed'

            prompt_text = data.get('prompt', '') or ''
            prompt_summary = prompt_text if len(prompt_text) <= 96 else prompt_text[:93] + '...'
            jobs.append({
                'job_id': job_id,
                'created_at': data.get('created_at') or _format_ts(meta_file.stat().st_mtime),
                'created_ts': data.get('created_ts') or meta_file.stat().st_mtime,
                'video_mode': data.get('video_mode') or data.get('mode') or 'i2v',
                'launch_mode': data.get('launch_mode') or 'gemini',
                'frames': data.get('frames'),
                'duration_s': data.get('duration_s'),
                'steps': data.get('steps'),
                'seed': data.get('seed'),
                'gpu_preference': data.get('gpu_preference'),
                'gpu_label': data.get('gpu_label'),
                'model_id': data.get('model_id'),
                'model_label': data.get('model_label'),
                'preset': data.get('preset'),
                'prompt': prompt_text,
                'prompt_summary': prompt_summary,
                'status': effective_status,
                'raw_status': data.get('status'),
                'error': data.get('error') or data.get('orca_error'),
                'orca_receipt': data.get('orca_receipt'),
                'has_script': script_path.is_file(),
                'has_init_image': init_path.is_file(),
                'init_image_url': f'/api/job-file?id={quote(job_id, safe="")}&file=init_640x384.png' if init_path.is_file() else None,
                'video_id': video_id,
                'video_url': video_url,
                'run_dir': str(child.resolve()),
                'script_path': str(script_path.resolve()) if script_path.is_file() else None,
            })

        jobs.sort(key=lambda x: x.get('created_ts') or 0, reverse=True)
        return jobs

    def preview_image(self, payload: dict) -> dict:
        use_example = bool(payload.get('use_example'))
        bg_color = payload.get('bg_color') or 'white'
        with tempfile.TemporaryDirectory(prefix='h3_wb_preview_') as tmp:
            tmp_dir = Path(tmp)
            if use_example:
                if not self.example_image.is_file():
                    raise FileNotFoundError(f'内置示例图不存在：{self.example_image}')
                src_path = self.example_image
                source_name = self.example_image.name
            else:
                raw_bytes, ext = decode_uploaded_image(
                    payload.get('image_base64', ''),
                    filename=payload.get('filename'),
                )
                src_path = tmp_dir / f'upload{ext}'
                src_path.write_bytes(raw_bytes)
                source_name = payload.get('filename') or f'upload{ext}'

            dst_path = tmp_dir / 'preview_640x384.png'
            info = h3_utils.prepare_init_image(
                src_path,
                dst_path,
                width=h3_utils.DEFAULT_WIDTH,
                height=h3_utils.DEFAULT_HEIGHT,
                bg_color=bg_color,
            )
            png_bytes = dst_path.read_bytes()
            png_meta = h3_utils.read_png_info(dst_path)
            b64 = base64.b64encode(png_bytes).decode('ascii')
            return {
                'ok': True,
                'source_name': source_name,
                'preview_data_url': f'data:image/png;base64,{b64}',
                'width': png_meta['width'],
                'height': png_meta['height'],
                'is_rgb': png_meta['is_rgb'],
                'backend': info['backend'],
                'src_size': list(info['src_size']) if info.get('src_size') else None,
                'content_size': list(info['content_size']) if info.get('content_size') else None,
                'bg_color': list(info['bg_color']),
                'size_bytes': len(png_bytes),
                'sha256': hashlib.sha256(png_bytes).hexdigest(),
            }

    def launch_job(self, payload: dict) -> dict:
        # 兼容两种传参风格：
        # 1) {video_mode: "i2v", mode: "script_only"} 或 {mode: "script_only", task_mode: "i2v"}
        # 2) {mode: "i2v", launch_mode: "script_only"} 或 {mode: "i2v", script_only: true}
        raw_mode = str(payload.get('mode') or '').strip().lower()
        raw_launch_mode = str(payload.get('launch_mode') or payload.get('action') or '').strip().lower()
        if raw_mode == 'script_only' or raw_launch_mode == 'script_only' or bool(payload.get('script_only')):
            launch_mode = 'script_only'
        elif raw_launch_mode in ('', 'gemini', 'auto'):
            launch_mode = 'gemini'
        else:
            raise ValueError(f'不支持的启动方式：{raw_launch_mode!r}')

        video_mode_raw = (
            payload.get('video_mode')
            or payload.get('task_mode')
            or (raw_mode if raw_mode in ('i2v', 't2v') else '')
        )
        video_mode = str(video_mode_raw or '').strip().lower()
        if not video_mode:
            video_mode = 'i2v' if (payload.get('image_base64') or payload.get('use_example')) else 't2v'
        if video_mode not in ('i2v', 't2v'):
            raise ValueError(f'不支持的生成模式：{video_mode!r}（仅支持 i2v 或 t2v）')

        frames = h3_utils.validate_frames(
            payload.get('frames') if payload.get('frames') is not None else (124 if video_mode == 'i2v' else 39)
        )
        try:
            steps = int(payload.get('steps', 20))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'采样步数必须为整数：{payload.get("steps")!r}') from exc
        if steps < 1 or steps > 100:
            raise ValueError(f'采样步数必须在 1..100 之间：{steps}')

        try:
            seed = int(payload.get('seed', 42))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'随机种子必须为整数：{payload.get("seed")!r}') from exc

        gpu_spec = resolve_gpu_preference(payload.get('gpu_preference'))
        model_spec = resolve_gemini_model(
            model_id=payload.get('model_id'),
            model=payload.get('model'),
            effort=payload.get('effort'),
        )

        bg_color = payload.get('bg_color') or 'white'
        h3_utils.normalize_bg_color(bg_color)
        preset = (payload.get('preset') or '').strip() or None
        custom_prompt = (payload.get('prompt') or '').strip()
        # Validate prompt early before creating directory
        h3_utils.compose_prompt(preset=preset, custom_prompt=custom_prompt, ensure_silent=True)

        use_example = bool(payload.get('use_example'))
        image_b64 = payload.get('image_base64') or ''
        image_filename = payload.get('image_filename') or payload.get('filename') or ''
        raw_img_bytes = None
        img_ext = '.png'
        if video_mode == 'i2v':
            if use_example:
                if not self.example_image.is_file():
                    raise FileNotFoundError(f'内置示例图不存在：{self.example_image}')
            else:
                if not image_b64:
                    raise ValueError('图生视频（I2V）必须上传参考图或点击“使用内置示例图”')
                raw_img_bytes, img_ext = decode_uploaded_image(image_b64, filename=image_filename)

        dry_run = bool(payload.get('dry_run', False))
        job_id, run_dir = self.create_run_dir(video_mode)
        script_path = run_dir / 'colab_job.py'
        job_json_path = run_dir / 'job.json'
        target_mp4_path = run_dir / 'output.mp4'
        prepared_img_path = run_dir / 'init_640x384.png' if video_mode == 'i2v' else None

        src_image_path: Path | None = None
        if video_mode == 'i2v':
            if use_example:
                src_image_path = self.example_image
            else:
                src_image_path = run_dir / f'source_input{img_ext}'
                src_image_path.write_bytes(raw_img_bytes or b'')

        gen_result = h3_job.generate_colab_job_script(
            mode=video_mode,
            prompt=custom_prompt,
            preset=preset,
            image=src_image_path,
            frames=frames,
            steps=steps,
            seed=seed,
            bg_color=bg_color,
            tag=job_id,
            out_script=script_path,
            prepared_image_path=prepared_img_path,
            download_mp4=True,
            unmount_drive=True,
            ensure_silent=True,
        )

        agent_prompt = build_agent_prompt(
            job_id=job_id,
            script_path=script_path,
            job_json_path=job_json_path,
            target_mp4_path=target_mp4_path,
            video_mode=video_mode,
            frames=frames,
            gpu_spec=gpu_spec,
            prompt_text=gen_result['prompt'],
        )

        now_ts = time.time()
        job_meta = {
            'job_id': job_id,
            'created_at': _format_ts(now_ts),
            'created_ts': now_ts,
            'video_mode': video_mode,
            'launch_mode': launch_mode,
            'frames': frames,
            'duration_s': gen_result['duration_s'],
            'steps': steps,
            'seed': seed,
            'bg_color': gen_result['bg_color'],
            'gpu_preference': gpu_spec['id'],
            'gpu_label': gpu_spec['label'],
            'colab_runtime': gpu_spec['colab_runtime'],
            'agent': model_spec['agent'],
            'model_id': model_spec['id'],
            'model': model_spec['model'],
            'effort': model_spec['effort'],
            'model_label': model_spec['label'],
            'preset': preset,
            'prompt': gen_result['prompt'],
            'run_dir': str(run_dir.resolve()),
            'script_path': str(script_path.resolve()),
            'prepared_image_path': str(prepared_img_path.resolve()) if prepared_img_path else None,
            'target_mp4_path': str(target_mp4_path.resolve()),
            'init_img_sha256': gen_result['init_img_sha256'],
            'status': 'script_ready' if launch_mode == 'script_only' else 'pending',
            'dry_run': dry_run,
            'orca_command': None,
            'orca_receipt': None,
            'orca_error': None,
        }

        if launch_mode == 'script_only':
            job_json_path.write_text(json.dumps(job_meta, ensure_ascii=False, indent=2), encoding='utf-8')
            return {
                'ok': True,
                'launched': False,
                'launch_mode': 'script_only',
                'dry_run': dry_run,
                'job': job_meta,
                'script_text': gen_result['script_text'],
                'colab_studio_url': COLAB_STUDIO_URL,
                'colab_resume_url': COLAB_RESUME_URL,
                'message': '已生成自包含 Colab 脚本，点击下方即可一键复制并去 Colab 粘贴运行。',
            }

        orca_bin = find_orca_cli() or 'orca'
        cmd = build_orca_launch_command(
            orca_bin=orca_bin,
            model_spec=model_spec,
            agent_prompt=agent_prompt,
            worktree_selector=self.worktree_selector,
        )
        job_meta['orca_command'] = cmd

        if dry_run:
            job_meta['status'] = 'dry_run'
            job_json_path.write_text(json.dumps(job_meta, ensure_ascii=False, indent=2), encoding='utf-8')
            return {
                'ok': True,
                'launched': False,
                'launch_mode': 'gemini',
                'dry_run': True,
                'job': job_meta,
                'orca_command': cmd,
                'agent_prompt': agent_prompt,
                'script_text': gen_result['script_text'],
                'colab_studio_url': COLAB_STUDIO_URL,
                'message': 'Dry-run 验证完成：已生成脚本与 Gemini 启动命令（未真实拉起会话）。',
            }

        real_orca = find_orca_cli()
        if not real_orca:
            err_msg = '本机未检测到 orca 命令，无法自动调起 Gemini 会话。你可以直接复制下方 Colab 脚本手动运行。'
            job_meta['status'] = 'launch_failed'
            job_meta['orca_error'] = err_msg
            job_json_path.write_text(json.dumps(job_meta, ensure_ascii=False, indent=2), encoding='utf-8')
            return {
                'ok': False,
                'launched': False,
                'launch_mode': 'gemini',
                'dry_run': False,
                'job': job_meta,
                'error': err_msg,
                'script_text': gen_result['script_text'],
                'colab_studio_url': COLAB_STUDIO_URL,
                'fallback_hint': '已保留生成的 colab_job.py，可点击“复制 Colab 脚本”并打开 Colab 手动执行。',
            }

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=30,
                cwd=str(self.repo_root),
                creationflags=_no_window_flags(),
            )
            stdout_text = (proc.stdout or '').strip()
            stderr_text = (proc.stderr or '').strip()
            parsed_receipt = None
            if stdout_text:
                try:
                    parsed_receipt = json.loads(stdout_text)
                except Exception:
                    parsed_receipt = {'raw_stdout': stdout_text}

            if proc.returncode == 0 and (parsed_receipt is None or parsed_receipt.get('ok', True) is not False):
                job_meta['status'] = 'launched'
                job_meta['orca_receipt'] = parsed_receipt
                job_json_path.write_text(json.dumps(job_meta, ensure_ascii=False, indent=2), encoding='utf-8')
                return {
                    'ok': True,
                    'launched': True,
                    'launch_mode': 'gemini',
                    'dry_run': False,
                    'job': job_meta,
                    'orca_receipt': parsed_receipt,
                    'script_text': gen_result['script_text'],
                    'colab_studio_url': COLAB_STUDIO_URL,
                    'message': f'已成功调起 {model_spec["label"]} 执行会话！请在 Orca 中查看执行进度，完成后成片会自动出现在右侧视频库。',
                }

            err_detail = stderr_text or stdout_text or f'orca 返回状态码 {proc.returncode}'
            job_meta['status'] = 'launch_failed'
            job_meta['orca_receipt'] = parsed_receipt
            job_meta['orca_error'] = err_detail
            job_json_path.write_text(json.dumps(job_meta, ensure_ascii=False, indent=2), encoding='utf-8')
            return {
                'ok': False,
                'launched': False,
                'launch_mode': 'gemini',
                'dry_run': False,
                'job': job_meta,
                'orca_receipt': parsed_receipt,
                'error': f'调起 Gemini 会话失败：{err_detail}',
                'script_text': gen_result['script_text'],
                'colab_studio_url': COLAB_STUDIO_URL,
                'fallback_hint': '你可以先检查 Orca 是否已打开，或直接点击“复制 Colab 脚本”在浏览器中手动粘贴执行。',
            }
        except subprocess.TimeoutExpired:
            err_msg = '调用 orca agent launch 超时（30 秒），请到 Orca 窗口确认是否已创建会话。'
            job_meta['status'] = 'launch_failed'
            job_meta['orca_error'] = err_msg
            job_json_path.write_text(json.dumps(job_meta, ensure_ascii=False, indent=2), encoding='utf-8')
            return {
                'ok': False,
                'launched': False,
                'launch_mode': 'gemini',
                'dry_run': False,
                'job': job_meta,
                'error': err_msg,
                'script_text': gen_result['script_text'],
                'colab_studio_url': COLAB_STUDIO_URL,
                'fallback_hint': '脚本已生成完毕，可一键复制脚本去 Colab 手动粘贴运行。',
            }

    def open_folder(self, payload: dict) -> dict:
        target = str(payload.get('target') or 'runs').strip().lower()
        item_id = str(payload.get('id') or '').strip()
        dry_run = bool(payload.get('dry_run', False))
        select_file = False
        resolved: Path | None = None

        if target == 'runs':
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            resolved = self.runs_dir.resolve()
        elif target == 'desktop':
            resolved = self.desktop_dir.resolve()
        elif target == 'job':
            run_dir = self._safe_run_dir(item_id)
            if run_dir is None:
                raise FileNotFoundError(f'未找到任务目录：{item_id}')
            resolved = run_dir
        elif target == 'video':
            _, vid_index = self.list_videos()
            resolved = vid_index.get(item_id)
            if resolved is None or not resolved.is_file():
                raise FileNotFoundError(f'未找到视频文件：{item_id}')
            select_file = True
        else:
            raise ValueError(f'不支持的打开目标：{target!r}')

        if os.name == 'nt':
            if select_file:
                cmd = ['explorer.exe', f'/select,{resolved}']
            else:
                cmd = ['explorer.exe', str(resolved)]
        elif sys.platform == 'darwin':
            cmd = ['open', '-R', str(resolved)] if select_file else ['open', str(resolved)]
        else:
            cmd = ['xdg-open', str(resolved.parent if select_file else resolved)]

        if not dry_run:
            subprocess.Popen(cmd)
        return {
            'ok': True,
            'path': str(resolved),
            'selected': select_file,
            'dry_run': dry_run,
            'command': cmd,
        }


def parse_range_header(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse an HTTP Range header (`bytes=start-end`) into inclusive (start, end)."""
    if not range_header or not range_header.lower().startswith('bytes='):
        return None
    spec = range_header[6:].split(',', 1)[0].strip()
    if '-' not in spec:
        return None
    start_s, end_s = spec.split('-', 1)
    start_s = start_s.strip()
    end_s = end_s.strip()
    if file_size <= 0:
        return None
    if start_s == '':
        # Suffix range: bytes=-500
        if not end_s.isdigit():
            return None
        length = int(end_s)
        if length <= 0:
            return None
        start = max(0, file_size - length)
        end = file_size - 1
        return start, end
    if not start_s.isdigit():
        return None
    start = int(start_s)
    if end_s == '':
        end = file_size - 1
    elif end_s.isdigit():
        end = min(int(end_s), file_size - 1)
    else:
        return None
    if start > end or start >= file_size:
        return None
    return start, end


class WorkbenchHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_cls, context: WorkbenchContext):
        self.context = context
        super().__init__(server_address, handler_cls)


class WorkbenchHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format: str, *args) -> None:
        # Keep stdout clean unless H3_WORKBENCH_DEBUG=1
        if os.environ.get('H3_WORKBENCH_DEBUG') == '1':
            super().log_message(format, *args)

    @property
    def ctx(self) -> WorkbenchContext:
        return self.server.context  # type: ignore[attr-defined]

    def _send_bytes(
        self,
        body: bytes,
        *,
        status: int = HTTPStatus.OK,
        content_type: str = 'application/octet-stream',
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only and body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

    def _send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self._send_bytes(raw, status=status, content_type='application/json; charset=utf-8')

    def _read_json_body(self) -> dict:
        length_str = self.headers.get('Content-Length', '0').strip()
        try:
            length = int(length_str)
        except ValueError as exc:
            raise ValueError('无效的 Content-Length') from exc
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError(f'请求体超出限制（最大 {MAX_REQUEST_BYTES // (1024 * 1024)} MB）')
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode('utf-8'))
        except Exception as exc:
            raise ValueError('请求体不是有效的 UTF-8 JSON') from exc
        if not isinstance(parsed, dict):
            raise ValueError('JSON 请求体必须为对象')
        return parsed

    def _serve_static(self, rel_path: str, head_only: bool = False) -> None:
        ui_root = self.ctx.ui_dir.resolve()
        target = (ui_root / rel_path).resolve()
        try:
            target.relative_to(ui_root)
        except ValueError:
            self._send_json({'ok': False, 'error': '禁止访问该路径'}, status=HTTPStatus.FORBIDDEN)
            return
        if not target.is_file():
            self._send_json({'ok': False, 'error': '静态资源不存在'}, status=HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(target))
        if not mime:
            mime = 'application/octet-stream'
        if mime.startswith('text/') or mime in ('application/javascript', 'application/json'):
            mime = f'{mime}; charset=utf-8'
        self._send_bytes(target.read_bytes(), content_type=mime, head_only=head_only)

    def _serve_video_file(self, query: dict, head_only: bool = False) -> None:
        vid_id = (query.get('id') or [''])[0]
        download = (query.get('download') or ['0'])[0] in ('1', 'true', 'yes')
        _, vid_index = self.ctx.list_videos()
        path = vid_index.get(vid_id)
        if path is None or not path.is_file():
            self._send_json({'ok': False, 'error': '视频文件不存在'}, status=HTTPStatus.NOT_FOUND)
            return

        file_size = path.stat().st_size
        range_header = self.headers.get('Range')
        status = HTTPStatus.OK
        start = 0
        end = max(0, file_size - 1)
        headers: dict[str, str] = {
            'Accept-Ranges': 'bytes',
            'Cache-Control': 'no-cache',
        }
        if download:
            encoded_name = quote(path.name)
            headers['Content-Disposition'] = f"attachment; filename*=UTF-8''{encoded_name}"

        if range_header:
            parsed = parse_range_header(range_header, file_size)
            if parsed is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{file_size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            start, end = parsed
            status = HTTPStatus.PARTIAL_CONTENT
            headers['Content-Range'] = f'bytes {start}-{end}/{file_size}'

        content_length = (end - start + 1) if file_size > 0 else 0
        self.send_response(status)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Length', str(content_length))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        if head_only or content_length == 0:
            return

        try:
            with path.open('rb') as fp:
                fp.seek(start)
                remaining = content_length
                chunk_size = 64 * 1024
                while remaining > 0:
                    buf = fp.read(min(chunk_size, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == '/api/video-file':
            self._serve_video_file(query, head_only=True)
            return
        if path in ('/', '/index.html'):
            self._serve_static('index.html', head_only=True)
            return
        if path.startswith('/static/'):
            self._serve_static(path[len('/static/'):], head_only=True)
            return
        if path == '/api/health':
            self._send_bytes(b'', status=HTTPStatus.OK, content_type='application/json; charset=utf-8', head_only=True)
            return
        self._send_bytes(b'', status=HTTPStatus.NOT_FOUND, head_only=True)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ('/', '/index.html'):
            self._serve_static('index.html')
            return
        if path.startswith('/static/'):
            self._serve_static(path[len('/static/'):])
            return
        if path == '/api/health':
            self._send_json({
                'ok': True,
                'service': 'minimax-h3-local-workbench',
                'pid': os.getpid(),
                'port': self.server.server_port,
            })
            return
        if path == '/api/status':
            force = (query.get('refresh') or ['0'])[0] in ('1', 'true', 'yes')
            self._send_json({'ok': True, 'orca': self.ctx.get_orca_status(force_refresh=force)})
            return
        if path == '/api/meta':
            force = (query.get('refresh') or ['0'])[0] in ('1', 'true', 'yes')
            self._send_json({
                'ok': True,
                'frames': list(h3_utils.FRAME_CHOICES),
                'presets': list(h3_utils.PROMPT_PRESETS),
                'models': list(GEMINI_MODELS),
                'gpu_preferences': list(GPU_PREFERENCES),
                'default_model_id': DEFAULT_MODEL_ID,
                'default_gpu': DEFAULT_GPU_ID,
                'colab_studio_url': COLAB_STUDIO_URL,
                'colab_resume_url': COLAB_RESUME_URL,
                'runs_dir': str(self.ctx.runs_dir.resolve()),
                'desktop_dir': str(self.ctx.desktop_dir.resolve()),
                'has_example_image': self.ctx.example_image.is_file(),
                'orca': self.ctx.get_orca_status(force_refresh=force),
            })
            return
        if path == '/api/videos':
            videos, _ = self.ctx.list_videos()
            self._send_json({'ok': True, 'videos': videos, 'count': len(videos)})
            return
        if path == '/api/video-file':
            self._serve_video_file(query, head_only=False)
            return
        if path == '/api/jobs':
            jobs = self.ctx.list_jobs()
            self._send_json({'ok': True, 'jobs': jobs, 'count': len(jobs)})
            return
        if path == '/api/job-script':
            job_id = (query.get('id') or [''])[0]
            run_dir = self.ctx._safe_run_dir(job_id)
            if run_dir is None or not (run_dir / 'colab_job.py').is_file():
                self._send_json({'ok': False, 'error': '未找到该任务的 Colab 脚本'}, status=HTTPStatus.NOT_FOUND)
                return
            script_file = run_dir / 'colab_job.py'
            self._send_json({
                'ok': True,
                'job_id': job_id,
                'script_path': str(script_file.resolve()),
                'script_text': script_file.read_text(encoding='utf-8'),
            })
            return
        if path == '/api/job-file':
            job_id = (query.get('id') or [''])[0]
            filename = (query.get('file') or [''])[0]
            if filename not in ('init_640x384.png',):
                self._send_json({'ok': False, 'error': '不允许访问该文件'}, status=HTTPStatus.FORBIDDEN)
                return
            run_dir = self.ctx._safe_run_dir(job_id)
            if run_dir is None or not (run_dir / filename).is_file():
                self._send_json({'ok': False, 'error': '文件不存在'}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_bytes((run_dir / filename).read_bytes(), content_type='image/png')
            return

        self._send_json({'ok': False, 'error': f'未知路径：{path}'}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json({'ok': False, 'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == '/api/preview-image':
                result = self.ctx.preview_image(payload)
                self._send_json(result)
                return
            if path == '/api/launch':
                result = self.ctx.launch_job(payload)
                self._send_json(result)
                return
            if path == '/api/open-folder':
                result = self.ctx.open_folder(payload)
                self._send_json(result)
                return
            self._send_json({'ok': False, 'error': f'未知接口：{path}'}, status=HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            self._send_json({'ok': False, 'error': str(exc)}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({'ok': False, 'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({'ok': False, 'error': f'服务内部错误：{exc}'}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    repo_root: Path | None = None,
    runs_dir: Path | None = None,
    desktop_dir: Path | None = None,
) -> WorkbenchHTTPServer:
    root = (repo_root or ROOT).resolve()
    ctx = WorkbenchContext(
        repo_root=root,
        ui_dir=root / 'workbench_ui',
        runs_dir=(runs_dir or (root / 'local_runs')).resolve(),
        desktop_dir=(desktop_dir or (Path.home() / 'Desktop')).resolve(),
        example_image=root / 'assets' / 'ref_640x384.png',
    )
    return WorkbenchHTTPServer((host, port), WorkbenchHandler, ctx)


def check_health(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 0.8) -> dict | None:
    """Return parsed /api/health payload if this workbench is already listening."""
    url = f'http://{host}:{port}/api/health'
    try:
        req = urllib.request.Request(url, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode('utf-8'))
                if data.get('service') == 'minimax-h3-local-workbench':
                    return data
    except Exception:
        return None
    return None


def is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.35)
        return sock.connect_ex((host, port)) == 0


def _pick_background_python() -> str:
    exe = Path(sys.executable)
    if os.name == 'nt' and exe.name.lower() == 'python.exe':
        pythonw = exe.with_name('pythonw.exe')
        if pythonw.is_file():
            return str(pythonw)
    return str(exe)


def ensure_running_and_open(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, open_browser: bool = True) -> int:
    """Ensure the workbench server is listening on host:port, then open the browser."""
    url = f'http://{host}:{port}'
    if check_health(host, port) is not None:
        if open_browser:
            webbrowser.open(url)
        return 0

    if is_port_in_use(host, port):
        # Something is already bound on the port; try opening it rather than crashing
        if open_browser:
            webbrowser.open(url)
        return 0

    log_dir = ROOT / 'local_runs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'workbench_server.log'

    py_bin = _pick_background_python()
    cmd = [py_bin, str(Path(__file__).resolve()), '--host', host, '--port', str(port)]
    creationflags = 0
    if os.name == 'nt':
        creationflags = (
            getattr(subprocess, 'DETACHED_PROCESS', 0)
            | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
            | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        )

    with log_path.open('ab') as log_fp:
        subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=log_fp,
            close_fds=True,
            creationflags=creationflags,
        )

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if check_health(host, port, timeout=0.6) is not None:
            if open_browser:
                webbrowser.open(url)
            return 0
        time.sleep(0.15)

    print(f'工作台启动超时，请检查日志：{log_path}', file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='local_workbench.py',
        description='MiniMax-H3 本机中文可视化调动工作台服务端',
    )
    parser.add_argument('--host', default=DEFAULT_HOST, help=f'监听地址（默认 {DEFAULT_HOST}）')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help=f'监听端口（默认 {DEFAULT_PORT}）')
    parser.add_argument('--open-browser', action='store_true', help='启动后自动在默认浏览器打开工作台')
    parser.add_argument('--launcher', action='store_true', help='桌面入口模式：若已运行则直接开网页，否则后台启动并开网页')
    parser.add_argument('--no-browser', action='store_true', help='配合 --launcher 使用：仅确保后台运行，不自动弹出浏览器')
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.launcher:
        return ensure_running_and_open(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )

    url = f'http://{args.host}:{args.port}'
    if check_health(args.host, args.port) is not None:
        print(f'MiniMax-H3 工作台已在运行：{url}', flush=True)
        if args.open_browser:
            webbrowser.open(url)
        return 0

    try:
        server = create_server(args.host, args.port)
    except OSError as exc:
        if check_health(args.host, args.port) is not None:
            print(f'MiniMax-H3 工作台已在运行：{url}', flush=True)
            if args.open_browser:
                webbrowser.open(url)
            return 0
        print(f'无法监听 {args.host}:{args.port}：{exc}', file=sys.stderr)
        return 1

    actual_url = f'http://{args.host}:{server.server_port}'
    print(f'MiniMax-H3 本机工作台已启动：{actual_url}', flush=True)
    if args.open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(actual_url)).start()

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
