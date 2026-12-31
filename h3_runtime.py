"""Finite MiniMax-H3 GGUF CLI workflow. No server, no keepalive, no remote code loading."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

SD_COMMIT = '400a53052b71177602590abfb33f8a39829d7d0a'
SD_REPO = 'https://github.com/leejet/stable-diffusion.cpp.git'
GIB = 1024**3


def command(args, cwd=None, timeout=1800, log_path=None):
    """Stream progress, enforce a finite timeout, preserve logs if requested."""
    print(' '.join(map(str, args)), flush=True)
    if log_path is None:
        return subprocess.run(list(map(str, args)), cwd=cwd, check=True, timeout=timeout)
    with Path(log_path).open('w', encoding='utf-8') as log:
        # subprocess.run kills and waits on a timed-out child; no background service remains.
        result = subprocess.run(list(map(str, args)), cwd=cwd, stdout=log,
                                stderr=subprocess.STDOUT, text=True, timeout=timeout)
    tail = Path(log_path).read_text(encoding='utf-8', errors='replace').splitlines()[-35:]
    print('\n'.join(tail), flush=True)
    result.check_returncode()
    return result


def toolchain_report():
    result = {}
    for name, flag in [('git', '--version'), ('cmake', '--version'), ('ninja', '--version'),
                       ('nvcc', '--version'), ('ffmpeg', '-version'), ('ffprobe', '-version')]:
        path = shutil.which(name)
        if not path:
            raise RuntimeError(f'下载权重前早停：缺少 {name}；未自动安装大型 CUDA 或系统组件')
        run = subprocess.run([path, flag], capture_output=True, text=True, timeout=20, check=True)
        result[name] = (run.stdout + run.stderr).strip()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def sparse_source(url, commit, destination):
    """Partial clone source only, excluding media, models and test fixture directories."""
    destination = Path(destination)
    if not (destination/'.git').exists():
        destination.mkdir(parents=True, exist_ok=True)
        command(['git', 'init', str(destination)])
        command(['git', 'remote', 'add', 'origin', url], cwd=destination)
        command(['git', 'config', 'remote.origin.promisor', 'true'], cwd=destination)
        command(['git', 'config', 'remote.origin.partialclonefilter', 'blob:none'], cwd=destination)
        command(['git', 'sparse-checkout', 'init', '--no-cone'], cwd=destination)
        patterns = ['/*', '!/assets/', '!/docs/', '!/tests/', '!/tests-unit/']
        patterns += ['!**/*.' + extension for extension in
                     ('mp4','mp3','wav','webm','ogg','flac','m4a','avi','mov','gif',
                      'gguf','safetensors','ckpt','bin','pt','pth')]
        (destination/'.git/info/sparse-checkout').write_text('\n'.join(patterns)+'\n', encoding='utf-8')
    command(['git', 'fetch', '--depth', '1', '--filter=blob:none', 'origin', commit], cwd=destination)
    command(['git', 'checkout', '--detach', commit], cwd=destination)
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=destination, text=True).strip()
    if actual != commit:
        raise RuntimeError('源代码 commit 核查不符')
    return destination


def build_h3(workdir, gpu_capability, log_dir):
    workdir, log_dir = Path(workdir), Path(log_dir)
    workdir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tools = toolchain_report()
    source = sparse_source(SD_REPO, SD_COMMIT, workdir/'stable-diffusion.cpp')
    entry = subprocess.check_output(['git','ls-tree',SD_COMMIT,'ggml'], cwd=source, text=True)
    ggml_commit = entry.split()[2]
    sparse_source('https://github.com/leejet/ggml.git', ggml_commit, source/'ggml')
    arch = gpu_capability.replace('.', '')
    if not arch.isdigit() or int(arch) < 75:
        raise RuntimeError(f'此候选路径未覆盖 sm{arch}，停止编译与下载')
    build = source/'build-colab'
    command(['cmake','-S',source,'-B',build,'-G','Ninja',
             '-DCMAKE_BUILD_TYPE=Release','-DSD_CUDA=ON',
             f'-DCMAKE_CUDA_ARCHITECTURES={arch}',
             '-DSD_CUDA_CUTLASS_PATH:PATH=', '-DGGML_CUDA_FA=OFF',
             '-DSD_WEBP=OFF','-DSD_WEBM=OFF','-DSD_OPUS=OFF', '-DSD_OPENSSL=OFF',
             '-DBUILD_SHARED_LIBS=OFF','-DSD_BUILD_SHARED_LIBS=OFF',
             '-DSD_BUILD_SHARED_GGML_LIB=OFF'], timeout=600,
            log_path=log_dir/'configure.log')
    # Reserve CPU and memory for the notebook while compiling CUDA templates.
    available = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    jobs = max(1, min(10, os.cpu_count() or 2, available // (5 * 1024**2)))
    with (log_dir/'build.log').open('w') as log:
        args = ['cmake', '--build', build, '--target', 'sd-cli', '--parallel', str(jobs)]
        print('Compiling sd-cli, workers:', jobs, flush=True)
        with subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as proc:
            deadline = time.monotonic() + 2400
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if time.monotonic() > deadline:
                        import signal
                        os.killpg(proc.pid, signal.SIGKILL)
                        raise
                    lines = (log_dir/'build.log').read_text(errors='replace').splitlines()
                    if lines:
                        print(lines[-1][:160], flush=True)
            if proc.returncode:
                print((log_dir/'build.log').read_text(errors='replace')[-3000:])
                raise subprocess.CalledProcessError(proc.returncode, args)
    cli = build/'bin/sd-cli'
    if not cli.exists():
        raise RuntimeError(f'编译结束但未找到 {cli}')
    help_run = subprocess.run([str(cli),'--help'], capture_output=True, text=True, timeout=30)
    help_text = help_run.stdout + help_run.stderr
    (log_dir/'sd-cli-help.txt').write_text(help_text, encoding='utf-8')
    for flag in ('--diffusion-model','--backend','--attn-type','--video-frames'):
        if flag not in help_text:
            raise RuntimeError(f'固定运行时未暴露预期参数 {flag}，停止下载')
    (log_dir/'build-info.json').write_text(json.dumps(dict(
        sd_commit=SD_COMMIT, ggml_commit=ggml_commit, arch=arch, tools=tools),
        ensure_ascii=False, indent=2), encoding='utf-8')
    return cli


def verify_remote_manifest(manifest):
    """Only retrieve pinned metadata. Fail before downloading any changed/missing file."""
    cache = {}
    for item in manifest:
        key = (item['repo_id'], item['revision'])
        if key not in cache:
            url = f'https://huggingface.co/api/models/{key[0]}/revision/{key[1]}?blobs=true'
            with urllib.request.urlopen(url, timeout=40) as response:
                data = json.load(response)
            if data['sha'] != key[1]:
                raise RuntimeError('远程 revision 不符')
            cache[key] = {f['rfilename']: f for f in data['siblings']}
        remote = cache[key].get(item['filename'], {})
        if remote.get('size') != item['bytes'] or remote.get('lfs',{}).get('sha256') != item['sha256']:
            raise RuntimeError(f"元数据不符，停止下载：{item['filename']}")
    total = sum(x['bytes'] for x in manifest)
    print(f'固定的三个组件：{total:,} bytes = {total/GIB:.2f} GiB')
    return total


def cache_models(manifest, cache_root, quota_confirmed=False):
    if not quota_confirmed:
        raise RuntimeError('请先在自己的 Drive 确认至少 30 GiB 可用，再启用下载')
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    required = sum(x['bytes'] for x in manifest) + 4*GIB
    if shutil.disk_usage(cache_root).free < required:
        raise RuntimeError(f'缓存盘空间不足：保守需要 {required/GIB:.2f} GiB')
    from huggingface_hub import hf_hub_download
    (cache_root/'requested-manifest.json').write_text(json.dumps(manifest,indent=2), encoding='utf-8')
    resolved = {}
    for item in manifest:
        local_dir = cache_root/item['repo_id'].replace('/','--')/item['revision']
        path = Path(hf_hub_download(repo_id=item['repo_id'], revision=item['revision'],
                                   filename=item['filename'], local_dir=str(local_dir),
                                   token=os.environ.get('HF_TOKEN')))
        if path.stat().st_size != item['bytes']:
            raise RuntimeError(f'大小不符：{path.name}')
        # Verify payload once per immutable file. Reuse only while its stat is unchanged.
        marker = path.with_suffix(path.suffix+'.verified.json')
        stat = path.stat()
        expected = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=item['sha256'])
        verified = marker.exists() and json.loads(marker.read_text()) == expected
        if not verified:
            print('校验 SHA256:', path.name, flush=True)
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                while block := handle.read(8*1024*1024):
                    digest.update(block)
            if digest.hexdigest() != item['sha256']:
                raise RuntimeError(f'SHA256 不符，保留文件供检查：{path.name}')
            marker.write_text(json.dumps(expected), encoding='utf-8')
        resolved[item['role']] = str(path)
    (cache_root/'complete-manifest.json').write_text(json.dumps(manifest,indent=2), encoding='utf-8')
    return resolved


def h3_command(cli, models, output, prompt, frames=39, width=640, height=384, steps=20, seed=42):
    if frames < 5 or frames % 17 != 5 or frames > 124:
        raise ValueError('首轮验证仅接受 17k+5 帧网格且不超过 124 帧')
    if width % 32 or height % 32 or width*height > 640*384:
        raise ValueError('首轮验证限制 640×384 像素面积，边长必须是32的倍数')
    # No audio VAE: the documented CLI path does not decode or save an audio track.
    return [str(cli), '-M','vid_gen','--diffusion-model',models['dit'],
            '--llm',models['text_encoder'],'--vae',models['video_vae'],
            '-p',prompt,'--cfg-scale','1.0','-W',str(width),'-H',str(height),
            '--video-frames',str(frames),'--fps','24','--steps',str(steps),
            '--seed',str(seed),'--rng','cpu','--backend','te=cpu',
            '--attn-type','off','--model-args','minimax_h3_attn_chunk_budget=0.25',
            '--vae-tiling','--offload-to-cpu','-o',str(output)]


def generate_silent(cli, models, output_root, prompt, frames=39, steps=20, seed=42):
    output_root = Path(output_root)/time.strftime('%Y%m%d-%H%M%S')
    output_root.mkdir(parents=True, exist_ok=False)
    args = h3_command(cli, models, output_root/'h3-silent.avi', prompt,
                      frames=frames, steps=steps, seed=seed)
    (output_root/'request.json').write_text(json.dumps(dict(
        model='MiniMax-H3 FL2VA', runtime_commit=SD_COMMIT, prompt=prompt,
        frames=frames, width=640, height=384, steps=steps, seed=seed,
        audio='not decoded; no audio VAE'), ensure_ascii=False, indent=2), encoding='utf-8')
    print('开始真实 GPU 推理；最长45分钟。日志写入自己的输出目录。', flush=True)
    command(args, timeout=2700, log_path=output_root/'inference.log')
    videos = sorted(output_root.glob('*.avi'), key=lambda p:p.stat().st_mtime)
    if not videos:
        raise RuntimeError('运行时没有生成 AVI；检查 inference.log，不能标记成功')
    mp4 = output_root/'h3-silent.mp4'
    command(['ffmpeg','-hide_banner','-loglevel','error','-i',videos[-1],
             '-map','0:v:0','-an','-c:v','libx264','-pix_fmt','yuv420p',mp4], timeout=300)
    probe = subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',mp4],text=True)
    info = json.loads(probe)
    if not any(s['codec_type']=='video' for s in info['streams']) or any(s['codec_type']=='audio' for s in info['streams']):
        raise RuntimeError('成片流验证失败，未判定为成功的无声视频')
    (output_root/'ffprobe.json').write_text(probe, encoding='utf-8')
    (output_root/'SUCCESS.json').write_text(json.dumps(dict(video=str(mp4), silent=True)), encoding='utf-8')
    return mp4
