import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from v2 import nfs_lock


def holder(root, published, stop, shared=False):
    with nfs_lock.lock(root,shared=shared):
        published.set()
        time.sleep(10)


class LeaseTests(unittest.TestCase):
    def test_process_crash_recovered_without_expiring_live_holder(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"shard.lock"; ready=mp.Event(); stop=mp.Event()
            child=mp.Process(target=holder,args=(p,ready,stop))
            child.start()
            try:
                self.assertTrue(ready.wait(5))
                with self.assertRaises(BlockingIOError),nfs_lock.lock(p,blocking=False): pass
                child.kill();child.join(5)
                with nfs_lock.lock(p,blocking=False): pass
            finally:
                if child.is_alive(): child.terminate()
                child.join()

    def test_writer_checks_server_even_when_reader_invisible_to_listing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"snapshot.lock"
            # Disable host-only bridge to exercise identical gate/lease path as separate NFS clients.
            with patch.object(nfs_lock.fcntl,"flock",return_value=None):
                with nfs_lock.lock(path,shared=True),nfs_lock.lock(path,shared=True):
                    with patch.object(Path,"iterdir",return_value=[]):
                        with self.assertRaises(BlockingIOError),nfs_lock.lock(path,blocking=False):pass
                with nfs_lock.lock(path,blocking=False):
                    with self.assertRaises(BlockingIOError),nfs_lock.lock(path,shared=True,blocking=False):pass

    def test_reaper_never_deletes_a_different_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"gate";p.mkdir();(p/"new-owner").touch()
            nfs_lock.unmark(p,"old-owner")
            self.assertEqual([x.name for x in p.iterdir()],["new-owner"])
            self.assertFalse(nfs_lock.replace_empty(p))
            self.assertFalse(nfs_lock.dead("not-a-provable-owner"))


if __name__=="__main__":unittest.main()
