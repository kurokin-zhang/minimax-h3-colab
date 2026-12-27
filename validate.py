import ast
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from resource_utils import require_resources
from h3_runtime import h3_command, verify_remote_manifest, cache_models

ROOT=Path(__file__).resolve().parent
class GuardTests(unittest.TestCase):
    def test_insufficient_ram_fails_with_real_value(self):
        report=dict(ram_bytes={'MemAvailable':12*1024**3},disk_free_gib=80,
                    gpu=[dict(free_gib=15)])
        with self.assertRaisesRegex(RuntimeError,'12.00 GiB < 要求 28 GiB'):
            require_resources(report)
    def test_missing_gpu_fails(self):
        with self.assertRaisesRegex(RuntimeError,'NVIDIA GPU'):
            require_resources(dict(ram_bytes={'MemAvailable':40*1024**3},disk_free_gib=80,gpu=[]))
    def test_no_audio_vae_or_new_arch_attention(self):
        cmd=h3_command('/cli',dict(dit='/dit',text_encoder='/te',video_vae='/vae'),'/out.avi','Silent. No music.')
        self.assertNotIn('--audio-vae',cmd)
        self.assertEqual(cmd[cmd.index('--attn-type')+1],'off')
        self.assertIn('te=cpu',cmd)
        self.assertEqual(cmd[cmd.index('-M')+1],'vid_gen')
    def test_invalid_frame_grid_stops(self):
        with self.assertRaisesRegex(ValueError,'17k'):
            h3_command('/cli',{},'/out','silent',frames=40)
    def test_quota_required_before_download_import(self):
        with self.assertRaisesRegex(RuntimeError,'30 GiB'):
            cache_models([],ROOT/'unused-cache')
    def test_metadata_mismatch_stops_before_download(self):
        item=dict(repo_id='owner/model',revision='a'*40,filename='x.gguf',bytes=100,sha256='z')
        fake=dict(sha='a'*40,siblings=[dict(rfilename='x.gguf',size=200,lfs=dict(sha256='z'))])
        with patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(fake).encode())):
            with self.assertRaisesRegex(RuntimeError,'元数据不符'):
                verify_remote_manifest([item])
if __name__=='__main__':
    for p in ROOT.glob('*.py'): ast.parse(p.read_text(encoding='utf-8'),filename=p.name)
    nb=json.loads((ROOT/'minimax_h3_colab.ipynb').read_text(encoding='utf-8'))
    count=0
    for c in nb['cells']:
        if c['cell_type']=='code':
            ast.parse(''.join(c['source']),filename=f'notebook-cell-{count}')
            assert c['outputs']==[] and c['execution_count'] is None
            count+=1
    assert sum(x['bytes'] for x in json.loads((ROOT/'model_manifest.json').read_text()))==25116440560
    print('Syntax OK:',count,'notebook code cells; empty outputs; exact manifest total.')
    unittest.main(verbosity=2)
