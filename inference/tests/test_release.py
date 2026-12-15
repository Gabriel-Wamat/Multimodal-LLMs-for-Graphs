import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from v2.models import atomic_json
from v2.release import capture


class ReleaseTest(unittest.TestCase):
    def test_fleet_configuration_and_its_evidence_are_archived(self):
        with TemporaryDirectory() as dirname:
            root=Path(dirname)
            for name in ("v2/frozen/worker.py","v2/storage.py"):
                path=root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text("# fixture\n")
            for name in ("data/manifest.json","manifests/registry.json"):
                atomic_json(root/name,{})
            inventory="reports/inventario/map.json"
            event="manifests/hardware/nodes/cluster-node3/cuda-access-events/last.json"
            for name in (inventory,event):atomic_json(root/name,{})
            conf="manifests/fleet/settings.json"
            atomic_json(root/conf,{"shards_per_offer":4})
            atomic_json(root/"manifests/fleet/gres-index-health.json",
                        {"nodes":{"cluster-node3":{"inventory":inventory,"faults":{"1":{"evidence":event}}}}})
            key=capture(root)
            with tarfile.open(root/"reports/reproducao"/key/"source.tar.gz") as archive:
                self.assertEqual(json.load(archive.extractfile(conf)),{"shards_per_offer":4})
                self.assertIn(event,archive.getnames())
                self.assertIn(inventory,archive.getnames())
            atomic_json(root/conf,{"shards_per_offer":8})
            self.assertNotEqual(capture(root),key)
