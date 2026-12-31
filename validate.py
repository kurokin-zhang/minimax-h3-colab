import ast
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from resource_utils import require_resources
from h3_runtime import h3_command, verify_remote_manifest, cache_models, resolve_cached_models

ROOT = Path(__file__).resolve().parent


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


if __name__ == '__main__':
    for p in ROOT.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'), filename=p.name)
    total_cells = 0
    for nb_name in ('minimax_h3_colab.ipynb', 'h3_resume.ipynb'):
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
    print('Syntax OK:', total_cells, 'notebook code cells across 2 notebooks; empty outputs; exact 32.45 GiB manifest.')
    unittest.main(verbosity=2)
