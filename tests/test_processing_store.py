import os
import time
import tempfile
import unittest

from app.processing_store import ProcessingStore


class ProcessingStoreTests(unittest.TestCase):
    def test_claim_then_finalize_blocks_reclaim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "processing.db")
            store = ProcessingStore(db_path)

            self.assertTrue(store.claim("msg-1", lease_seconds=30))
            self.assertFalse(store.claim("msg-1", lease_seconds=30))

            store.mark_status("msg-1", "needs_review")
            self.assertFalse(store.claim("msg-1", lease_seconds=30))

    def test_expired_processing_lease_can_be_reclaimed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "processing.db")
            store = ProcessingStore(db_path)

            self.assertTrue(store.claim("msg-2", lease_seconds=1))
            time.sleep(1.1)
            self.assertTrue(store.claim("msg-2", lease_seconds=1))


if __name__ == "__main__":
    unittest.main()
