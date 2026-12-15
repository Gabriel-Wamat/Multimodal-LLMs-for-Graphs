import hashlib
from pathlib import Path
import tempfile
import unittest

from v2.blob_audit import audit_one
from v2.models import atomic_json,manifest_path,model_key


class AuditTest(unittest.TestCase):
    def test_old_revision_different_names_and_same_size_different_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'v2';hub=Path(tmp)/'hf'
            repo='test/model';new='b'*40;old='a'*40
            atomic_json(root/'manifests/registry.json',{'models':{'test':{'state':'pinned','revision':new,'repo_id':repo}}})
            content=b'AAAA'
            sha=hashlib.sha256(content).hexdigest()
            other=hashlib.sha256(b'CCCC').hexdigest()
            atomic_json(manifest_path(root,repo),dict(state='pinned',revision=new,files=[
                dict(name='new-1.safetensors',size=4,sha256=sha),dict(name='new-2.safetensors',size=4,sha256=other)]))
            cached=hub/('models--'+model_key(repo))
            source=cached/'blobs'/sha;source.parent.mkdir(parents=True);source.write_bytes(content)
            snap=cached/'snapshots'/old;snap.mkdir(parents=True)
            (snap/'renamed.safetensors').symlink_to(source)
            (snap/'same-size.safetensors').write_bytes(b'BBBB')
            actual=audit_one(root,repo,[hub],{})
            self.assertEqual([r['matched'] for r in actual['files']],[True,False])
            self.assertEqual(actual['matching_weight_bytes'],4)
            self.assertEqual(source.read_bytes(),content)

    def test_existing_revision_requires_every_sidecar_to_use_readonly_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"v2";hub=Path(tmp)/"hub";revision="f"*40;repo="test/m"
            atomic_json(root/"manifests/registry.json",{"models":{"m":{"state":"pinned","revision":revision,"repo_id":repo}}})
            raw=b"weight";config=b"{}"
            files=[dict(name="model.safetensors",size=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
                   dict(name="config.json",size=len(config),git_blob=hashlib.sha1(b"blob 2\0"+config).hexdigest())]
            atomic_json(manifest_path(root,repo),dict(revision=revision,files=files))
            snap=hub/("models--"+model_key(repo))/"snapshots"/revision
            snap.mkdir(parents=True);(snap/"model.safetensors").write_bytes(raw)
            result=audit_one(root,repo,[hub],{})
            self.assertEqual(result["matching_weight_bytes"],len(raw))
            self.assertEqual(result["cross_revision_weight_bytes"],0)
            self.assertFalse(result["exact_snapshots"][0]["eligible_for_existing_readonly_reuse"])
            (snap/"config.json").write_bytes(config)
            result=audit_one(root,repo,[hub],{})
            self.assertTrue(result["exact_snapshots"][0]["eligible_for_existing_readonly_reuse"])
