import hashlib
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

from v2 import models,reuse


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)/'v2';self.hub=Path(temp.name)/'hf'
        self.repo='org/lm';self.rev='e'*40
        self.source=self.hub/'models--org--lm'/'snapshots'/self.rev
        self.source.mkdir(parents=True)
        self.values={'first.safetensors':b'A'*124,'second.safetensors':b'B'*528,'chat_template.jinja':b'jinja'}
        self.objects=[]
        for name,blob in self.values.items():
            sha=hashlib.sha256(blob).hexdigest()
            self.objects.append(dict(name=name,sha256=sha,git_blob=None,size=len(blob)))
            if name.endswith('safetensors'):
                (self.source/name).write_bytes(blob)
        self.record=dict(repo_id=self.repo,revision=self.rev,state='pinned',files=self.objects,bytes=sum(map(len,self.values.values())))
        models.atomic_json(models.manifest_path(self.root,self.repo),self.record)
        models.atomic_json(self.root/'reports/blob-reuse-audit.json',dict(repos=[dict(repo_id=self.repo,revision=self.rev,
            matching_weight_bytes=652,exact_snapshots=[dict(path=str(self.source))],files=[])]))
        self.dest=self.root/'.v2-cache/models/org--lm'/self.rev
        self.dest.mkdir(parents=True)
        environ=patch.dict(os.environ,V2_REUSE_HF_HUBS=str(self.hub));environ.start();self.addCleanup(environ.stop)

    def fetch(self):
        patterns=[]
        def download(**kw):
            patterns.extend(kw['allow_patterns'])
            for name in kw['allow_patterns']:
                (Path(kw['local_dir'])/name).write_bytes(self.values[name])
        with warnings.catch_warnings(),patch.object(models,'require_cpu_job'),patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(snapshot_download=download)}):
            warnings.simplefilter('ignore')
            return models.fetch(self.root,self.repo,self.rev,reserve_gib=0),patterns

    def test_crash_resume_without_source_orphan_or_weight_refetch(self):
        def interrupted():
            original=reuse.copy_verified
            def copy(src,dest,obj,partial):
                if obj['name']=='second.safetensors':
                    partial.write_bytes(b'orphaned prefix')
                    os._exit(73)
                return original(src,dest,obj,partial)
            with patch.object(reuse,'copy_verified',side_effect=copy):
                reuse.stage(self.root,self.record,self.dest)
        proc=multiprocessing.get_context('fork').Process(target=interrupted)
        proc.start();proc.join(10)
        self.assertEqual(proc.exitcode,73)
        self.assertTrue(reuse.partial_path(self.dest).exists())
        first=self.source/'first.safetensors'
        self.assertFalse((self.dest/'first.safetensors').is_symlink())
        self.assertNotEqual((self.dest/'first.safetensors').stat().st_ino,first.stat().st_ino)
        first.unlink() # old external cache is pruned independently between jobs
        got,patterns=self.fetch()
        self.assertEqual(patterns,['chat_template.jinja'])
        self.assertFalse(reuse.partial_path(self.dest).exists())
        self.assertEqual(got['blob_reuse']['verified_shared_weight_bytes'],652)
        self.assertEqual(got['blob_reuse']['bytes_copied_this_attempt'],528)
        self.assertEqual((self.dest/'first.safetensors').read_bytes(),self.values['first.safetensors'])

    def test_source_corruption_falls_back_for_only_that_file(self):
        bad=self.source/'second.safetensors'
        bad.write_bytes(b'X'*528)
        before=models.stamp(bad.stat())
        got,patterns=self.fetch()
        self.assertEqual(patterns,['second.safetensors','chat_template.jinja'])
        self.assertEqual(got['blob_reuse']['verified_shared_weight_bytes'],124)
        self.assertIn('digest',got['blob_reuse']['source_errors'][0]['error'])
        self.assertEqual(models.stamp(bad.stat()),before)
        self.assertEqual(bad.read_bytes(),b'X'*528)
        self.assertEqual((self.dest/bad.name).read_bytes(),self.values[bad.name])

    def test_private_target_cannot_be_a_link_into_the_shared_cache(self):
        external=self.source/'first.safetensors'
        (self.dest/'first.safetensors').symlink_to(external)
        before=models.stamp(external.stat())
        with self.assertRaisesRegex(ValueError,"External symlink"):
            self.fetch()
        self.assertEqual(models.stamp(external.stat()),before)
