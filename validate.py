import ast
import base64
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zlib

from resource_utils import require_resources
from h3_runtime import (
    SD_COMMIT,
    cache_models,
    find_cached_cli,
    generate_silent,
    generate_silent_stream,
    h3_command,
    parse_progress_line,
    resolve_cached_models,
    stream_command,
    verify_remote_manifest,
)
from h3_utils import (
    FRAME_CHOICES,
    PROMPT_PRESETS,
    VALID_FRAMES,
    compose_prompt,
    get_preset,
    prepare_init_image,
    read_png_info,
    validate_frames,
)
import h3_job
import h3_studio

ROOT = Path(__file__).resolve().parent


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)


def _write_test_png(path: Path, width: int, height: int, rgba=(220, 40, 40, 255), transparent_border=False):
    """Write a valid RGBA PNG using Python stdlib only (no Pillow dependency)."""
    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            if transparent_border and (x < width // 5 or x >= width - width // 5 or y < height // 5 or y >= height - height // 5):
                row.extend((0, 0, 0, 0))
            else:
                row.extend(rgba)
        rows.append(bytes(row))
    raw = b''.join(rows)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    png = (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', ihdr)
        + _png_chunk(b'IDAT', zlib.compress(raw))
        + _png_chunk(b'IEND', b'')
    )
    path.write_bytes(png)


class _FakeComponent:
    def __init__(self, kind, *args, **kwargs):
        self.kind = kind
        self.args = args
        self.kwargs = kwargs
        self.events = {}

    def change(self, fn, inputs=None, outputs=None):
        self.events['change'] = (fn, inputs or [], outputs or [])
        return self

    def click(self, fn, inputs=None, outputs=None):
        self.events['click'] = (fn, inputs or [], outputs or [])
        return self


class _FakeContainer(_FakeComponent):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def queue(self):
        return self

    def launch(self, **kwargs):
        self.launch_kwargs = kwargs
        return self


def _make_fake_gradio():
    components = []

    def _factory(kind, container=False):
        def _ctor(*args, **kwargs):
            cls = _FakeContainer if container else _FakeComponent
            comp = cls(kind, *args, **kwargs)
            components.append(comp)
            return comp
        return _ctor

    mod = types.SimpleNamespace(
        Blocks=_factory('Blocks', container=True),
        Row=_factory('Row', container=True),
        Column=_factory('Column', container=True),
        HTML=_factory('HTML'),
        Markdown=_factory('Markdown'),
        Radio=_factory('Radio'),
        Image=_factory('Image'),
        Dropdown=_factory('Dropdown'),
        Textbox=_factory('Textbox'),
        Slider=_factory('Slider'),
        Number=_factory('Number'),
        Checkbox=_factory('Checkbox'),
        Button=_factory('Button'),
        Video=_factory('Video'),
        File=_factory('File'),
        _components=components,
    )
    return mod


class GuardTests(unittest.TestCase):
    def test_insufficient_ram_fails_with_real_value(self):
        report = dict(ram_bytes={'MemAvailable': 12*1024**3}, disk_free_gib=80,
                      gpu=[dict(free_gib=15)])
        with self.assertRaisesRegex(RuntimeError, '12.00 GiB < 要求 28 GiB'):
            require_resources(report)

    def test_missing_gpu_fails(self):
        with self.assertRaisesRegex(RuntimeError, 'NVIDIA GPU'):
            require_resources(dict(ram_bytes={'MemAvailable': 40*1024**3}, disk_free_gib=80, gpu=[]))

    def test_no_audio_vae_or_new_arch_attention(self):
        cmd = h3_command('/cli', dict(dit='/dit', text_encoder='/te', video_vae='/vae'),
                         '/out.avi', 'Silent. No music.')
        self.assertNotIn('--audio-vae', cmd)
        self.assertNotIn('-i', cmd)
        self.assertEqual(cmd[cmd.index('--attn-type')+1], 'off')
        self.assertIn('te=cpu', cmd)
        self.assertEqual(cmd[cmd.index('-M')+1], 'vid_gen')

    def test_i2v_init_img_and_5s_frames(self):
        cmd = h3_command('/cli', dict(dit='/dit', text_encoder='/te', video_vae='/vae'),
                         '/out.avi', 'Silent I2V.', frames=124, init_img='/content/ref_640x384.png')
        self.assertEqual(cmd[cmd.index('-i')+1], '/content/ref_640x384.png')
        self.assertEqual(cmd[cmd.index('--video-frames')+1], '124')
        self.assertNotIn('--audio-vae', cmd)

    def test_invalid_frame_grid_stops(self):
        with self.assertRaisesRegex(ValueError, '17k'):
            h3_command('/cli', {}, '/out', 'silent', frames=40)

    def test_quota_required_before_download_import(self):
        with self.assertRaisesRegex(RuntimeError, '40 GiB'):
            cache_models([], ROOT/'unused-cache')

    def test_metadata_mismatch_stops_before_download(self):
        item = dict(repo_id='owner/model', revision='a'*40, filename='x.gguf', bytes=100, sha256='z')
        fake = dict(sha='a'*40, siblings=[dict(rfilename='x.gguf', size=200, lfs=dict(sha256='z'))])
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(fake).encode())):
            with self.assertRaisesRegex(RuntimeError, '元数据不符'):
                verify_remote_manifest([item])

    def test_resolve_cached_models_with_subdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            manifest = [
                dict(role='dit', repo_id='a/b', revision='1'*40, filename='d.gguf', bytes=3, sha256='abc'),
                dict(role='text_encoder', repo_id='leejet/m', revision='2'*40,
                     filename='te.gguf', bytes=4, sha256='def', cache_subdir='leejet'),
            ]
            p1 = cache/'a--b'/('1'*40)/'d.gguf'
            p1.parent.mkdir(parents=True)
            p1.write_bytes(b'123')
            p1.with_suffix('.gguf.verified.json').write_text(json.dumps(dict(bytes=3, sha256='abc')))
            p2 = cache/'leejet'/'leejet--m'/('2'*40)/'te.gguf'
            p2.parent.mkdir(parents=True)
            p2.write_bytes(b'1234')
            p2.with_suffix('.gguf.verified.json').write_text(json.dumps(dict(bytes=4, sha256='def')))
            res = resolve_cached_models(manifest, cache)
            self.assertEqual(res['dit'], str(p1))
            self.assertEqual(res['text_encoder'], str(p2))


class WorkbenchTests(unittest.TestCase):
    def test_prepare_init_image_ref_portrait_wide_and_rgba(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. Existing 640x384 repo asset
            out_ref = tmp_dir / 'ref_out.png'
            res_ref = prepare_init_image(ROOT / 'assets' / 'ref_640x384.png', out_ref)
            self.assertEqual(res_ref['dst_size'], (640, 384))
            info_ref = read_png_info(out_ref)
            self.assertEqual((info_ref['width'], info_ref['height']), (640, 384))
            self.assertTrue(info_ref['is_rgb'])

            # 2. Dynamically generated tall portrait RGBA PNG with transparent border
            portrait = tmp_dir / 'portrait_rgba.png'
            _write_test_png(portrait, 160, 320, rgba=(30, 120, 220, 255), transparent_border=True)
            out_white = tmp_dir / 'portrait_white.png'
            out_black = tmp_dir / 'portrait_black.png'
            res_w = prepare_init_image(portrait, out_white, bg_color=(255, 255, 255))
            res_b = prepare_init_image(portrait, out_black, bg_color='black')
            self.assertEqual(res_w['dst_size'], (640, 384))
            self.assertEqual(res_b['dst_size'], (640, 384))
            self.assertTrue(read_png_info(out_white)['is_rgb'])
            self.assertTrue(read_png_info(out_black)['is_rgb'])
            self.assertNotEqual(out_white.read_bytes(), out_black.read_bytes())

            # 3. Dynamically generated ultra-wide non-5:3 PNG
            wide = tmp_dir / 'wide.png'
            _write_test_png(wide, 480, 120, rgba=(40, 200, 90, 255), transparent_border=False)
            out_wide = tmp_dir / 'wide_out.png'
            res_wide = prepare_init_image(wide, out_wide)
            self.assertEqual(res_wide['dst_size'], (640, 384))
            self.assertTrue(read_png_info(out_wide)['is_rgb'])

    def test_prompt_presets_and_frames(self):
        self.assertGreaterEqual(len(PROMPT_PRESETS), 6)
        self.assertLessEqual(len(PROMPT_PRESETS), 12)
        seen_ids = set()
        for preset in PROMPT_PRESETS:
            self.assertNotIn(preset['id'], seen_ids)
            seen_ids.add(preset['id'])
            self.assertIn(preset['mode'], ('i2v', 't2v', 'both'))
            self.assertTrue(preset['name'].strip())
            self.assertTrue(preset['description'].strip())
            self.assertIn('silent video', preset['prompt'].lower())
        p_by_name = get_preset('角色弹跳互动')
        self.assertEqual(p_by_name['id'], 'character_bounce')
        p_by_label = get_preset('[t2v] 日出湖面涟漪')
        self.assertEqual(p_by_label['id'], 'sunrise_lake')

        composed = compose_prompt(preset='character_blink', custom_prompt='A cute mascot fox')
        self.assertIn('A cute mascot fox', composed)
        self.assertIn('Silent video', composed)

        self.assertEqual(tuple(item['frames'] for item in FRAME_CHOICES), VALID_FRAMES)
        for f in VALID_FRAMES:
            self.assertEqual(validate_frames(f), f)
        with self.assertRaises(ValueError):
            validate_frames(40)

    def test_parse_progress_line(self):
        e_load = parse_progress_line('|===========>     | 272/438')
        self.assertIsNotNone(e_load)
        self.assertEqual(e_load['stage'], 'loading_weights')
        self.assertEqual((e_load['current'], e_load['total']), (272, 438))

        e_enc = parse_progress_line('[I] encode_prompt completed in 223.57 s --- executor.cpp:22')
        self.assertIsNotNone(e_enc)
        self.assertEqual(e_enc['stage'], 'encoding')
        self.assertAlmostEqual(e_enc['elapsed_s'], 223.57)
        self.assertTrue(e_enc['done'])

        e_vis = parse_progress_line('[I] encoding visual init_img features')
        self.assertIsNotNone(e_vis)
        self.assertEqual(e_vis['stage'], 'encoding')

        e_samp = parse_progress_line('|========>  | 9/20 - 5.92s/it - ETA 06:25', total_steps=20)
        self.assertIsNotNone(e_samp)
        self.assertEqual(e_samp['stage'], 'sampling')
        self.assertEqual((e_samp['current'], e_samp['total']), (9, 20))
        self.assertEqual(e_samp['speed'], '5.92s/it')
        self.assertEqual(e_samp['eta'], '06:25')
        self.assertAlmostEqual(e_samp['percent'], 45.0)

        e_vae_bar = parse_progress_line('|===========| 8/8 - 1.39it/s', total_steps=20)
        self.assertIsNotNone(e_vae_bar)
        self.assertEqual(e_vae_bar['stage'], 'vae_decoding')
        self.assertEqual((e_vae_bar['current'], e_vae_bar['total']), (8, 8))
        self.assertEqual(e_vae_bar['speed'], '1.39it/s')

        e_vae_done = parse_progress_line('[I] vae_decode completed in 12.28 s --- executor.cpp:22')
        self.assertIsNotNone(e_vae_done)
        self.assertEqual(e_vae_done['stage'], 'vae_decoding')
        self.assertAlmostEqual(e_vae_done['elapsed_s'], 12.28)
        self.assertTrue(e_vae_done['done'])

        self.assertIsNone(parse_progress_line('[E] some error message'))

    def test_generate_silent_stream_and_callback(self):
        fake_lines = [
            '[I] loading tensors 272/438',
            '[I] encode_prompt completed in 12.50 s --- executor.cpp:22',
            '|========>  | 10/20 - 5.50s/it - ETA 00:55',
            '|===========| 20/20 - 5.40s/it - ETA 00:00',
            '|===========| 8/8 - 1.39it/s',
            '[I] vae_decode completed in 11.74 s --- executor.cpp:22',
            '[I] save result video to /tmp/h3-silent.avi --- main.cpp:544',
        ]
        probe_payload = json.dumps(dict(streams=[dict(
            codec_type='video', width=640, height=384, nb_frames='39', duration='1.625000'
        )]))

        def _fake_stream_command(args, cwd=None, timeout=2700, log_path=None, on_line=None):
            out_avi = Path(args[args.index('-o') + 1])
            out_avi.write_bytes(b'FAKEAVI')
            if log_path is not None:
                Path(log_path).write_text('\n'.join(fake_lines) + '\n', encoding='utf-8')
            if on_line is not None:
                for ln in fake_lines:
                    on_line(ln)
            return 0

        def _fake_command(args, cwd=None, timeout=1800, log_path=None):
            if str(args[0]) == 'ffmpeg':
                Path(args[-1]).write_bytes(b'FAKEMP4')
            return subprocess.CompletedProcess(args, 0)

        with tempfile.TemporaryDirectory() as tmp:
            models = dict(dit='/dit', text_encoder='/te', video_vae='/vae')
            events = []
            with patch('h3_runtime.stream_command', side_effect=_fake_stream_command), \
                 patch('h3_runtime.command', side_effect=_fake_command), \
                 patch('subprocess.check_output', return_value=probe_payload):
                mp4 = generate_silent(
                    '/fake/sd-cli', models, tmp, 'Silent test.',
                    frames=39, steps=20, seed=42, tag='ut',
                    progress_callback=events.append,
                )
            self.assertTrue(mp4.is_file())
            self.assertTrue((mp4.parent / 'SUCCESS.json').is_file())
            stages = [e.get('stage') for e in events if e.get('stage')]
            self.assertIn('loading_weights', stages)
            self.assertIn('encoding', stages)
            self.assertIn('sampling', stages)
            self.assertIn('vae_decoding', stages)
            self.assertIn('done', stages)

    def test_find_cached_cli_matches_commit_and_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            logs_root = tmp_dir / 'logs'
            run_dir = logs_root / '20261231-151756'
            run_dir.mkdir(parents=True)
            (run_dir / 'sd-cli').write_bytes(b'fakebin')
            (run_dir / 'build-info.json').write_text(json.dumps(dict(
                sd_commit=SD_COMMIT, arch='80'
            )), encoding='utf-8')
            with patch('h3_runtime._verify_cli_binary', return_value=True):
                found = find_cached_cli('8.0', workdir=tmp_dir / 'work', persistent_logs_root=logs_root)
                self.assertIsNotNone(found)
                self.assertTrue(found.is_file())
                missed = find_cached_cli('8.9', workdir=tmp_dir / 'work2', persistent_logs_root=logs_root)
                self.assertIsNone(missed)

    def test_studio_build_and_handlers_with_fake_gradio(self):
        fake_gr = _make_fake_gradio()
        fake_report = dict(
            ram_bytes={'MemTotal': 84 * 1024**3, 'MemAvailable': 80 * 1024**3},
            gpu=[dict(name='NVIDIA A100-SXM4-40GB', total_gib=40.0, free_gib=39.5, compute_capability='8.0')],
        )
        fake_models = dict(dit='/m/dit', text_encoder='/m/te', video_vae='/m/vae')
        demo = h3_studio.build_studio(
            cli_path='/fake/sd-cli',
            models=fake_models,
            output_root=ROOT / 'unused-outputs',
            report=fake_report,
            repo_root=ROOT,
            gr_module=fake_gr,
        )
        self.assertIsNotNone(demo)
        html_blocks = [c for c in fake_gr._components if c.kind == 'HTML']
        self.assertTrue(html_blocks)
        banner = html_blocks[0].args[0]
        self.assertIn('NVIDIA A100-SXM4-40GB', banner)
        self.assertIn('32.45 GiB', banner)
        self.assertIn('0 个有效会话', banner)
        self.assertIn('断开连接并删除运行时', banner)

        # Verify preview helper and preset helper directly
        with tempfile.TemporaryDirectory() as tmp:
            prev_path, prev_msg = h3_studio.preview_init_image(
                str(ROOT / 'assets' / 'ref_640x384.png'), '白底 (#FFFFFF)', work_dir=tmp
            )
            self.assertIsNotNone(prev_path)
            self.assertEqual(read_png_info(prev_path)['width'], 640)
            self.assertEqual(read_png_info(prev_path)['height'], 384)
            self.assertIn('640×384', prev_msg)

        prompt_text, desc_md = h3_studio.apply_preset('[i2v] 角色自然眨眼微动')
        self.assertIn('blinks naturally', prompt_text)
        self.assertIn('i2v', desc_md)
        self.assertIn('Google Colab', h3_studio.sync_and_unmount_drive())

        # Verify wired generate button handler streams progress and returns MP4 path
        gen_btn = [c for c in fake_gr._components if c.kind == 'Button' and '开始生成' in str(c.args[0])][0]
        gen_fn, _, _ = gen_btn.events['click']
        fake_events = [
            dict(type='stage', stage='starting', label='启动', output_dir='/tmp/out'),
            dict(type='progress', stage='sampling', label='扩散采样 10/20', current=10, total=20, percent=50.0,
                 speed='5.0s/it', eta='00:50', line='|====> | 10/20 - 5.0s/it - ETA 00:50', output_dir='/tmp/out'),
            dict(type='done', stage='done', label='完成', video='/tmp/out/h3-silent.mp4', output_dir='/tmp/out',
                 success=dict(width=640, height=384, nb_frames='39', duration='1.625', size_bytes=12345)),
        ]
        with patch('h3_runtime.generate_silent_stream', return_value=iter(fake_events)):
            yields = list(gen_fn('t2v', None, '白底 (#FFFFFF)', 'Calm lake', '39 帧（约 1.63 秒）', 20, 42, False, 'ut'))
        self.assertGreaterEqual(len(yields), 3)
        final_md, final_log, final_vid, final_file, final_summary = yields[-1]
        self.assertIn('生成完成', final_md)
        self.assertIn('10/20', final_log)
        self.assertEqual(final_vid, '/tmp/out/h3-silent.mp4')
        self.assertEqual(final_file, '/tmp/out/h3-silent.mp4')
        self.assertIn('640×384', final_summary)

    def test_stream_command_handles_carriage_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / 'stream.log'
            seen = []
            py_code = (
                "import sys; "
                "sys.stdout.write('|==> | 272/438\\r'); sys.stdout.flush(); "
                "sys.stdout.write('|====> | 9/20 - 5.92s/it - ETA 06:25\\r\\n'); sys.stdout.flush()"
            )
            stream_command([sys.executable, '-c', py_code], timeout=30, log_path=log_file, on_line=seen.append)
            self.assertEqual(len(seen), 2)
            self.assertEqual(parse_progress_line(seen[0])['stage'], 'loading_weights')
            self.assertEqual(parse_progress_line(seen[1])['stage'], 'sampling')
            self.assertTrue(log_file.is_file())

    def test_h3_job_cli_and_script_generation(self):
        # 1. --list-presets CLI
        run_list = subprocess.run(
            [sys.executable, str(ROOT / 'h3_job.py'), '--list-presets', '--json'],
            capture_output=True, text=True, check=True, timeout=30,
        )
        presets = json.loads(run_list.stdout)
        self.assertGreaterEqual(len(presets), 6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 2. i2v script from dynamic portrait image
            portrait = tmp_dir / 'char_tall.png'
            _write_test_png(portrait, 150, 300, rgba=(80, 60, 200, 255), transparent_border=True)
            out_i2v = tmp_dir / 'job_i2v.py'
            res_i2v = subprocess.run(
                [
                    sys.executable, str(ROOT / 'h3_job.py'),
                    '--mode', 'i2v',
                    '--image', str(portrait),
                    '--preset', '角色弹跳互动',
                    '--prompt', 'Cute ink mascot waving softly',
                    '--frames', '124',
                    '--out-script', str(out_i2v),
                    '--json',
                ],
                capture_output=True, text=True, check=True, timeout=60,
            )
            summary = json.loads(res_i2v.stdout)
            self.assertEqual(summary['mode'], 'i2v')
            self.assertEqual(summary['frames'], 124)
            script_code = out_i2v.read_text(encoding='utf-8')
            tree = ast.parse(script_code, filename=out_i2v.name)

            # Verify embedded base64 decodes to strict 640x384 RGB PNG
            b64_val = None
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == 'INIT_IMG_B64':
                            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                                b64_val = node.value.func.value.value.strip()
            self.assertTrue(b64_val)
            decoded_png = tmp_dir / 'decoded.png'
            decoded_png.write_bytes(base64.b64decode(b64_val))
            info = read_png_info(decoded_png)
            self.assertEqual((info['width'], info['height']), (640, 384))
            self.assertTrue(info['is_rgb'])

            for expected in (
                'resolve_cached_models',
                'find_or_build_h3',
                'generate_silent',
                'SUCCESS.json',
                'files.download',
                'drive.flush_and_unmount(timeout_ms=240000)',
            ):
                self.assertIn(expected, script_code)

            # 3. t2v script generation + ast.parse
            out_t2v = tmp_dir / 'job_t2v.py'
            res_t2v = h3_job.generate_colab_job_script(
                mode='t2v', preset='sunrise_lake', frames=39, out_script=out_t2v,
            )
            t2v_code = out_t2v.read_text(encoding='utf-8')
            ast.parse(t2v_code, filename=out_t2v.name)
            self.assertEqual(res_t2v['frames'], 39)
            self.assertIn("MODE = 't2v'", t2v_code)
            self.assertIn('FRAMES = 39', t2v_code)


if __name__ == '__main__':
    for p in ROOT.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'), filename=p.name)
    total_cells = 0
    notebooks = ('minimax_h3_colab.ipynb', 'h3_resume.ipynb', 'h3_studio.ipynb')
    for nb_name in notebooks:
        nb_text = (ROOT/nb_name).read_text(encoding='utf-8')
        assert 'qwen3vl-32B-MiniMax-H3-Q2_K.gguf' not in nb_text, f'Legacy Q2_K found in {nb_name}'
        assert '704553f574eca1cadb21c63217cc0543a6c39bc0' not in nb_text, f'Hardcoded old rev in {nb_name}'
        assert 'f3fa3a78203057cb18c1cb027fe321236d8b5051' not in nb_text, f'Hardcoded old rev in {nb_name}'
        nb = json.loads(nb_text)
        count = 0
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                ast.parse(''.join(c['source']), filename=f'{nb_name}-cell-{count}')
                assert c['outputs'] == [] and c['execution_count'] is None
                count += 1
        total_cells += count
    manifest = json.loads((ROOT/'model_manifest.json').read_text(encoding='utf-8'))
    assert sum(x['bytes'] for x in manifest) == 34846537424
    assert (ROOT/'assets/ref_640x384.png').is_file()
    print(f'Syntax OK: {total_cells} notebook code cells across {len(notebooks)} notebooks; empty outputs; exact 32.45 GiB manifest.')
    unittest.main(verbosity=2)
