"""Colab resource and bounded model cache helpers; no model execution."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

GIB = 1024 ** 3


def resource_report(root='/content'):
    root = Path(root)
    if not root.exists():
        root = Path.cwd()
    memory = {}
    if Path('/proc/meminfo').exists():
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable'):
                memory[key] = int(value.split()[0]) * 1024
    gpu = []
    error = None
    try:
        fields = 'name,memory.total,memory.free,compute_cap,driver_version'
        result = subprocess.run(['nvidia-smi', f'--query-gpu={fields}',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=20, check=True)
        for line in result.stdout.strip().splitlines():
            name, total, free, capability, driver = [x.strip() for x in line.split(',')]
            gpu.append(dict(name=name, total_gib=float(total)/1024,
                            free_gib=float(free)/1024,
                            compute_capability=capability, driver=driver))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        error = str(exc)
    disk = shutil.disk_usage(root)
    report = dict(python=sys.version, platform=platform.platform(),
                  cpu_count=os.cpu_count(), ram_bytes=memory,
                  disk_path=str(root.resolve()), disk_free_gib=disk.free/GIB,
                  gpu=gpu, gpu_query_error=error)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def require_resources(report, min_ram_gib=28, min_disk_gib=55, min_vram_gib=14):
    """Conservative configurable gates, not a guarantee that a model fits."""
    reasons = []
    available = report['ram_bytes'].get('MemAvailable', 0)/GIB
    if available < min_ram_gib:
        reasons.append(f'CPU 可用 RAM {available:.2f} GiB < 要求 {min_ram_gib} GiB')
    if report['disk_free_gib'] < min_disk_gib:
        reasons.append(f"本地磁盘空闲 {report['disk_free_gib']:.2f} GiB < 要求 {min_disk_gib} GiB")
    if not report['gpu']:
        reasons.append('没有可查询的 NVIDIA GPU')
    elif report['gpu'][0]['free_gib'] < min_vram_gib:
        reasons.append(f"GPU 空闲显存 {report['gpu'][0]['free_gib']:.2f} GiB < 要求 {min_vram_gib} GiB")
    if reasons:
        raise RuntimeError('下载前早停：' + '；'.join(reasons))
    return True


def model_plan(repo_id, revision='main', filenames=(), max_download_gib=30, token=None):
    """Metadata only. Resolve immutable revision and exact file bytes before download."""
    if not repo_id or len(repo_id.split('/')) != 2 or not filenames:
        raise ValueError('必须先填写模型 repo_id 和明确的文件白名单，禁止默认整库下载')
    url = ('https://huggingface.co/api/models/' +
           urllib.parse.quote(repo_id, safe='/') + '/revision/' +
           urllib.parse.quote(revision, safe='') + '?blobs=true')
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=40) as response:
        data = json.load(response)
    by_name = {x['rfilename']: x for x in data['siblings']}
    selected = []
    for name in dict.fromkeys(filenames):
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:
            raise ValueError('文件名不得越过模型目录')
        item = by_name.get(name)
        if not item or not isinstance(item.get('size'), int):
            raise ValueError(f'文件不存在或大小未知，拒绝下载：{name}')
        selected.append(dict(filename=name, bytes=item['size'],
                             sha256=item.get('lfs', {}).get('sha256')))
    size = sum(x['bytes'] for x in selected)
    if size > max_download_gib * GIB:
        raise RuntimeError(f'下载前早停：所选文件 {size/GIB:.2f} GiB > 上限 {max_download_gib} GiB')
    return dict(repo_id=repo_id, revision=data['sha'], files=selected,
                total_bytes=size, max_download_gib=max_download_gib)


def download_plan(plan, cache_dir, approve_download=False, reserve_gib=8):
    """HF cache resumes interrupted files. Does not load or execute remote model code."""
    if not approve_download:
        raise RuntimeError('尚未启用下载；请先阅读元数据计划与模型硬件要求')
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache_dir).free
    # Conservative: counts all selected bytes even if some blobs are already cached.
    required = plan['total_bytes'] + reserve_gib*GIB
    if free < required:
        raise RuntimeError(f'缓存盘早停：空闲 {free/GIB:.2f} GiB < 保守需求 {required/GIB:.2f} GiB')
    from huggingface_hub import hf_hub_download
    # local_dir writes payload and resumable metadata in the persistent directory.
    # HF_HOME remains separate: credentials are never saved into the shared model folder.
    local_dir = cache_dir / plan['repo_id'].replace('/', '--') / plan['revision']
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir/'colab-download-plan.json').write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    paths = []
    for item in plan['files']:
        path = hf_hub_download(repo_id=plan['repo_id'], revision=plan['revision'],
                               filename=item['filename'], local_dir=str(local_dir),
                               token=os.environ.get('HF_TOKEN'))
        if Path(path).stat().st_size != item['bytes']:
            raise RuntimeError(f"文件大小不符：{item['filename']}")
        paths.append(path)
    manifest = local_dir / 'colab-download-manifest.json'
    temporary = manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(manifest)
    return paths

