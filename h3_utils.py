"""Shared utilities for MiniMax-H3 Colab Studio and local job generation.

Handles 640x384 aspect-preserving image preprocessing (Pillow with ffmpeg fallback),
curated silent prompt presets, and 17k+5 frame grid metadata.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 384
DEFAULT_FPS = 24

VALID_FRAMES = (39, 56, 73, 90, 107, 124)

FRAME_CHOICES = (
    dict(frames=39, seconds=round(39 / DEFAULT_FPS, 2), recommended_gpu='L4 / A100',
         note='L4 实测通过', label='39 帧（约 1.63 秒 · 推荐 L4 / A100，L4 实测通过）'),
    dict(frames=56, seconds=round(56 / DEFAULT_FPS, 2), recommended_gpu='L4 / A100',
         note='轻量短片', label='56 帧（约 2.33 秒 · 推荐 L4 / A100）'),
    dict(frames=73, seconds=round(73 / DEFAULT_FPS, 2), recommended_gpu='L4 / A100',
         note='中等时长', label='73 帧（约 3.04 秒 · 推荐 L4 / A100）'),
    dict(frames=90, seconds=round(90 / DEFAULT_FPS, 2), recommended_gpu='A100 / L4',
         note='较长动态', label='90 帧（约 3.75 秒 · 推荐 A100 / L4）'),
    dict(frames=107, seconds=round(107 / DEFAULT_FPS, 2), recommended_gpu='A100',
         note='高显存推荐', label='107 帧（约 4.46 秒 · 推荐 A100）'),
    dict(frames=124, seconds=round(124 / DEFAULT_FPS, 2), recommended_gpu='A100',
         note='A100 实测通过', label='124 帧（约 5.17 秒 · 推荐 A100，A100 实测通过）'),
)

SILENT_CONSTRAINT = (
    'Silent video. No music, no soundtrack, no speech, no singing, no text or logos.'
)

PROMPT_PRESETS = (
    dict(
        id='character_blink',
        name='角色自然眨眼微动',
        mode='i2v',
        description='适合角色立绘或头像首帧：自然眨眼、轻微歪头与柔和呼吸微动，保持形象稳定。',
        prompt=(
            'The character blinks naturally with a gentle head tilt and subtle breathing motion, '
            'keeping consistent identity, crisp details, and steady centered framing. '
            'Soft clean studio lighting, smooth subtle motion. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='character_bounce',
        name='角色弹跳互动',
        mode='i2v',
        description='适合 Q 版或吉祥物角色首帧：自然眨眼、轻快歪头并柔和弹跳互动（A100 5 秒实测风格）。',
        prompt=(
            'The character blinks naturally, tilts slightly, and bounces gently with playful energy '
            'on a clean solid background, keeping consistent proportions and sharp edges. '
            'Smooth organic motion. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='fixed_breeze',
        name='固定机位自然风吹',
        mode='both',
        description='固定镜头，微风轻轻拂动发丝、衣物或植物叶片，氛围自然安静。',
        prompt=(
            'A single continuous fixed camera shot with a gentle natural breeze softly rustling '
            'hair, fabric, and nearby foliage. Warm soft natural light, realistic subtle motion, '
            'stable framing. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='slow_dolly_in',
        name='缓慢推近特写',
        mode='both',
        description='镜头平稳缓慢前推至主体特写，呈现柔和景深与细腻光影层次。',
        prompt=(
            'A slow smooth dolly-in camera movement gradually approaching the central subject '
            'with natural shallow depth of field. Balanced cinematic lighting, crisp focus, '
            'steady fluid motion. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='gentle_orbit',
        name='轻柔环绕展示',
        mode='both',
        description='相机围绕主体缓慢平稳半环绕运镜，适合角色、手办或产品立体展示。',
        prompt=(
            'A gentle slow orbital camera movement smoothly circling around the subject '
            'while keeping it centered and geometrically consistent. Soft even lighting, '
            'clean background, smooth continuous motion. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='sunrise_lake',
        name='日出湖面涟漪',
        mode='t2v',
        description='日出平静湖面上的红木小船与真实水波涟漪（L4 1.63 秒实测同款）。',
        prompt=(
            'A small red wooden boat gently floating on a calm lake at sunrise. '
            'A single continuous fixed camera shot. Soft golden natural light, '
            'realistic water ripples, smooth subtle motion. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='rain_window',
        name='雨夜窗景微光',
        mode='t2v',
        description='固定镜头下细雨沿玻璃滑落，窗外映出温暖柔和的城市散景光点。',
        prompt=(
            'Fine raindrops gliding slowly down a glass window at dusk with warm soft-focus '
            'city bokeh lights outside. A single continuous fixed camera shot, calm atmospheric '
            'reflections, realistic liquid motion. ' + SILENT_CONSTRAINT
        ),
    ),
    dict(
        id='product_pan',
        name='微距横移质感展示',
        mode='i2v',
        description='平滑微距横移镜头展示主体表面材质纹理与细腻高光变化。',
        prompt=(
            'A smooth subtle horizontal macro camera pan gliding past the subject to reveal '
            'fine surface textures and gentle shifting specular highlights. Steady framing, '
            'clean studio lighting, realistic detail. ' + SILENT_CONSTRAINT
        ),
    ),
)

_BG_ALIASES = {
    'white': (255, 255, 255),
    'w': (255, 255, 255),
    '白': (255, 255, 255),
    '白底': (255, 255, 255),
    '白底 (#ffffff)': (255, 255, 255),
    '#ffffff': (255, 255, 255),
    '#fff': (255, 255, 255),
    'black': (0, 0, 0),
    'b': (0, 0, 0),
    '黑': (0, 0, 0),
    '黑底': (0, 0, 0),
    '黑底 (#000000)': (0, 0, 0),
    '#000000': (0, 0, 0),
    '#000': (0, 0, 0),
}


def validate_frames(frames) -> int:
    """Validate and normalize frame count to the supported 17k+5 grid (<= 124)."""
    val = parse_frame_choice(frames)
    if val < 5 or val % 17 != 5 or val > 124:
        raise ValueError(f'帧数必须符合 17k+5 网格且不超过 124（可选：{", ".join(map(str, VALID_FRAMES))}），收到：{frames}')
    return val


def parse_frame_choice(value) -> int:
    """Parse either an integer frame count or a Studio dropdown label like '124 帧（...）'."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    text = str(value).strip()
    m = re.match(r'^(\d+)', text)
    if not m:
        raise ValueError(f'无法解析帧数选项：{value}')
    return int(m.group(1))


def frame_label_for(frames: int) -> str:
    for item in FRAME_CHOICES:
        if item['frames'] == frames:
            return item['label']
    return f'{frames} 帧（约 {frames / DEFAULT_FPS:.2f} 秒）'


def list_presets(mode: str | None = None) -> list[dict]:
    """Return prompt presets filtered by mode ('i2v' or 't2v'); 'both' matches either."""
    if not mode or mode == 'all':
        return [dict(p) for p in PROMPT_PRESETS]
    mode_l = mode.lower().strip()
    return [dict(p) for p in PROMPT_PRESETS if p['mode'] in (mode_l, 'both')]


def get_preset(key_or_name: str) -> dict:
    """Look up a prompt preset by id, Chinese name, or dropdown label."""
    if not key_or_name:
        raise KeyError('未指定提示词模板')
    needle = key_or_name.strip()
    # Strip optional mode prefix like "[i2v] 角色自然眨眼微动"
    cleaned = re.sub(r'^\[[^\]]+\]\s*', '', needle)
    for preset in PROMPT_PRESETS:
        if needle.lower() == preset['id'].lower() or needle == preset['name'] or cleaned == preset['name']:
            return dict(preset)
    available = ', '.join(f"{p['id']}({p['name']})" for p in PROMPT_PRESETS)
    raise KeyError(f'未找到提示词模板 {key_or_name!r}；可用模板：{available}')


def ensure_silent_prompt(prompt: str) -> str:
    """Append silent-video guidance if the prompt does not already mention silent/no music."""
    text = (prompt or '').strip()
    if not text:
        return ''
    lower = text.lower()
    if 'silent video' in lower or 'no music' in lower or 'no soundtrack' in lower:
        return text
    sep = ' ' if text.endswith(('.', '!', '?')) else '. '
    return text + sep + SILENT_CONSTRAINT


def compose_prompt(preset: str | None = None, custom_prompt: str = '', ensure_silent: bool = True) -> str:
    """Combine optional preset template and custom/supplementary prompt cleanly."""
    custom = (custom_prompt or '').strip()
    preset_prompt = ''
    if preset:
        preset_prompt = get_preset(preset)['prompt']
    if preset_prompt and custom:
        if custom == preset_prompt or preset_prompt in custom:
            combined = custom
        else:
            sep = ' ' if custom.endswith(('.', '!', '?')) else '. '
            combined = custom + sep + preset_prompt
    else:
        combined = custom or preset_prompt
    if not combined:
        raise ValueError('提示词不能为空：请指定 --preset 或 --prompt')
    return ensure_silent_prompt(combined) if ensure_silent else combined


def normalize_bg_color(bg_color) -> tuple[int, int, int]:
    """Normalize RGB tuple, hex string, or Chinese/English alias into (R, G, B)."""
    if isinstance(bg_color, (tuple, list)) and len(bg_color) == 3:
        rgb = tuple(int(c) for c in bg_color)
        if all(0 <= c <= 255 for c in rgb):
            return rgb
        raise ValueError(f'背景色通道必须在 0..255 之间：{bg_color}')
    if isinstance(bg_color, str):
        key = bg_color.strip().lower()
        if key in _BG_ALIASES:
            return _BG_ALIASES[key]
        hex_match = re.fullmatch(r'#?([0-9a-f]{6})', key)
        if hex_match:
            h = hex_match.group(1)
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    raise ValueError(f'不支持的背景填充色：{bg_color!r}（支持白底/黑底、#RRGGBB 或 (R,G,B) 元组）')


def find_ffmpeg() -> str | None:
    """Locate ffmpeg executable on PATH, FFMPEG_BIN, or known Windows local installation."""
    candidates = []
    if os.environ.get('FFMPEG_BIN'):
        candidates.append(os.environ['FFMPEG_BIN'])
    which = shutil.which('ffmpeg')
    if which:
        candidates.append(which)
    candidates.extend([
        r'C:\Users\Kurokin\AppData\Roaming\bilibili\ffmpeg\ffmpeg.exe',
        str(Path.home() / 'AppData' / 'Roaming' / 'bilibili' / 'ffmpeg' / 'ffmpeg.exe'),
    ])
    for path in candidates:
        if path and Path(path).is_file():
            return str(Path(path))
    return None


def read_png_info(path) -> dict:
    """Read PNG IHDR metadata using Python stdlib only."""
    data = Path(path).read_bytes()
    if len(data) < 26 or data[:8] != b'\x89PNG\r\n\x1a\n' or data[12:16] != b'IHDR':
        raise ValueError(f'不是有效的 PNG 文件：{path}')
    width, height, bit_depth, color_type = struct.unpack('>IIBB', data[16:26])
    return dict(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        is_rgb=(color_type == 2),
    )


def prepare_init_image(
    src_path,
    dst_path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    bg_color=(255, 255, 255),
    prefer_backend: str | None = None,
) -> dict:
    """Resize any aspect-ratio/format image proportionally and pad centered to strict RGB PNG.

    Uses Pillow when available (default in Colab), and falls back cleanly to ffmpeg
    when Pillow is not installed locally.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f'参考图文件不存在：{src}')
    if width <= 0 or height <= 0:
        raise ValueError(f'目标尺寸必须为正整数：{width}x{height}')
    bg_rgb = normalize_bg_color(bg_color)
    dst.parent.mkdir(parents=True, exist_ok=True)

    pil_error = None
    if prefer_backend != 'ffmpeg':
        try:
            from PIL import Image, ImageOps
            with Image.open(src) as raw:
                img = ImageOps.exif_transpose(raw)
                orig_w, orig_h = img.size
                has_alpha = img.mode in ('RGBA', 'LA') or (
                    img.mode == 'P' and 'transparency' in img.info
                )
                img = img.convert('RGBA' if has_alpha else 'RGB')
                scale = min(width / orig_w, height / orig_h)
                new_w = max(1, min(width, round(orig_w * scale)))
                new_h = max(1, min(height, round(orig_h * scale)))
                resample = getattr(getattr(Image, 'Resampling', Image), 'LANCZOS')
                resized = img.resize((new_w, new_h), resample)
                canvas = Image.new('RGB', (width, height), bg_rgb)
                offset_x = (width - new_w) // 2
                offset_y = (height - new_h) // 2
                if has_alpha:
                    canvas.paste(resized, (offset_x, offset_y), mask=resized.split()[-1])
                else:
                    canvas.paste(resized, (offset_x, offset_y))
                canvas.save(dst, format='PNG')
            info = read_png_info(dst)
            return dict(
                src=str(src),
                dst=str(dst),
                backend='pillow',
                src_size=(orig_w, orig_h),
                dst_size=(info['width'], info['height']),
                content_size=(new_w, new_h),
                bg_color=bg_rgb,
                is_rgb=info['is_rgb'],
                size_bytes=dst.stat().st_size,
            )
        except ImportError as exc:
            pil_error = exc
            if prefer_backend == 'pillow':
                raise RuntimeError('已指定 Pillow 后端，但当前环境未安装 Pillow（pip install pillow）') from exc

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        hint = '未安装 Pillow（pip install pillow），且未检测到 ffmpeg（请加入 PATH 或设置 FFMPEG_BIN）'
        raise RuntimeError(f'无法预处理参考图：{hint}') from pil_error

    src_size = None
    try:
        src_png = read_png_info(src)
        src_size = (src_png['width'], src_png['height'])
    except Exception:
        src_size = None

    hex_color = f'0x{bg_rgb[0]:02X}{bg_rgb[1]:02X}{bg_rgb[2]:02X}'
    filter_complex = (
        f'[1:v]format=rgba,'
        f'scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos[fg];'
        f'[0:v][fg]overlay=(W-w)/2:(H-h)/2:shortest=1,format=rgb24'
    )
    cmd = [
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'lavfi', '-i', f'color=c={hex_color}:s={width}x{height}:d=1',
        '-i', str(src),
        '-filter_complex', filter_complex,
        '-frames:v', '1',
        str(dst),
    ]
    run = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0,
    )
    if run.returncode != 0 or not dst.is_file():
        detail = (run.stderr or run.stdout or '').strip()
        raise RuntimeError(f'ffmpeg 图片预处理失败（exit={run.returncode}）：{detail}')

    info = read_png_info(dst)
    if (info['width'], info['height']) != (width, height):
        raise RuntimeError(f'预处理后尺寸异常：得到 {info["width"]}x{info["height"]}，期望 {width}x{height}')
    return dict(
        src=str(src),
        dst=str(dst),
        backend='ffmpeg',
        src_size=src_size,
        dst_size=(info['width'], info['height']),
        content_size=None,
        bg_color=bg_rgb,
        is_rgb=info['is_rgb'],
        size_bytes=dst.stat().st_size,
    )
