"""Synthetic-only controls for private POSIX checkpoint publication and restore."""

import os
from pathlib import Path
import subprocess
import stat
import sys
import tempfile
import unittest
from unittest import mock

import tools.checkpoint_transfer_store as transfer_store
from tools.checkpoint_transfer_manifest import (
    TransferManifestError,
    create_manifest,
    verify_manifest,
)
from tools.tests.test_checkpoint_transfer_manifest import IDENTITY


class CheckpointTransferStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.source = self.base / "source"
        self.source.mkdir(mode=0o700)
        (self.source / "experiment.json").write_text('{"synthetic":true}\n', encoding="utf-8")
        os.chmod(self.source / "experiment.json", 0o600)
        dataset = self.source / "dataset"
        dataset.mkdir(mode=0o700)
        (dataset / "payload.jsonl").write_bytes(b'{"synthetic_record":1}\n')
        os.chmod(dataset / "payload.jsonl", 0o600)
        self.store = self.base / "private-store"
        self.store.mkdir(mode=0o700)
        self.restore_parent = self.base / "restore-parent"
        self.restore_parent.mkdir(mode=0o700)
        self.manifest_sha256, self.file_count, self.total_bytes = create_manifest(self.source, IDENTITY)

    def tearDown(self):
        self.temporary.cleanup()

    @property
    def key(self):
        return transfer_store.object_key(IDENTITY, self.manifest_sha256)

    def test_publish_and_restore_roundtrip_preserves_immutable_package(self):
        key, published = transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        self.assertEqual(key, self.key)
        self.assertEqual(published, (self.manifest_sha256, self.file_count, self.total_bytes))
        stored = self.store / key
        self.assertEqual(verify_manifest(stored, self.manifest_sha256, IDENTITY), published)

        destination = self.restore_parent / "restored"
        restored_key, restored = transfer_store.restore(
            self.store, destination, self.manifest_sha256, IDENTITY
        )
        self.assertEqual(restored_key, key)
        self.assertEqual(restored, published)
        self.assertEqual(verify_manifest(destination, self.manifest_sha256, IDENTITY), published)
        self.assertEqual((destination / "experiment.json").read_bytes(), (self.source / "experiment.json").read_bytes())
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((destination / "experiment.json").stat().st_mode), 0o600)

        self.assertEqual(
            transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY),
            (key, published),
        )
        self.assertEqual(
            transfer_store.restore(self.store, destination, self.manifest_sha256, IDENTITY),
            (key, published),
        )

    def test_publish_resumes_an_interrupted_staging_copy(self):
        original_copy = transfer_store._copy_expected_file
        calls = 0

        def interrupt_after_first_file(*arguments):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TransferManifestError("synthetic interrupted transfer")
            return original_copy(*arguments)

        with mock.patch.object(transfer_store, "_copy_expected_file", side_effect=interrupt_after_first_file):
            with self.assertRaisesRegex(TransferManifestError, "synthetic interrupted transfer"):
                transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        self.assertTrue((self.store / (transfer_store.PUBLISH_STAGE_PREFIX + self.key)).is_dir())
        published = (self.manifest_sha256, self.file_count, self.total_bytes)
        self.assertEqual(
            transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY),
            (self.key, published),
        )
        self.assertFalse((self.store / (transfer_store.PUBLISH_STAGE_PREFIX + self.key)).exists())

    def test_restore_resumes_an_interrupted_staging_copy(self):
        transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        destination = self.restore_parent / "restored"
        original_copy = transfer_store._copy_expected_file
        calls = 0

        def interrupt_after_first_file(*arguments):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TransferManifestError("synthetic interrupted restore")
            return original_copy(*arguments)

        with mock.patch.object(transfer_store, "_copy_expected_file", side_effect=interrupt_after_first_file):
            with self.assertRaisesRegex(TransferManifestError, "synthetic interrupted restore"):
                transfer_store.restore(self.store, destination, self.manifest_sha256, IDENTITY)
        self.assertFalse(destination.exists())
        self.assertTrue(
            (self.restore_parent / (transfer_store.RESTORE_STAGE_PREFIX + self.key)).is_dir()
        )
        result = transfer_store.restore(self.store, destination, self.manifest_sha256, IDENTITY)
        self.assertEqual(result[0], self.key)
        self.assertEqual(verify_manifest(destination, self.manifest_sha256, IDENTITY)[0], self.manifest_sha256)

    def test_stale_copy_scratch_is_removed_before_resuming(self):
        stage = self.store / (transfer_store.PUBLISH_STAGE_PREFIX + self.key)
        stage.mkdir(mode=0o700)
        stale = stage / (transfer_store.COPY_TEMP_PREFIX + "interrupted")
        stale.write_bytes(b"partial synthetic copy")
        os.chmod(stale, 0o600)
        key, result = transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        self.assertEqual(key, self.key)
        self.assertEqual(result[0], self.manifest_sha256)
        self.assertFalse(stale.exists())

    def test_mismatched_existing_staged_file_is_rejected_without_overwrite(self):
        stage = self.store / (transfer_store.PUBLISH_STAGE_PREFIX + self.key)
        stage.mkdir(mode=0o700)
        payload_parent = stage / "dataset"
        payload_parent.mkdir(mode=0o700)
        staged_payload = payload_parent / "payload.jsonl"
        staged_payload.write_bytes(b"X" * (self.source / "dataset/payload.jsonl").stat().st_size)
        os.chmod(staged_payload, 0o600)
        original = staged_payload.read_bytes()

        with self.assertRaisesRegex(TransferManifestError, "differs from its immutable manifest"):
            transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        self.assertEqual(staged_payload.read_bytes(), original)

    def test_corrupt_or_extra_stored_bytes_fail_closed_without_restore(self):
        key, _ = transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        stored = self.store / key
        extra = stored / "extra.bin"
        extra.write_bytes(b"extra")
        os.chmod(extra, 0o600)
        destination = self.restore_parent / "restored"
        with self.assertRaises(TransferManifestError):
            transfer_store.restore(self.store, destination, self.manifest_sha256, IDENTITY)
        self.assertFalse(destination.exists())

    def test_wrong_identity_or_manifest_digest_cannot_reuse_an_object(self):
        with self.assertRaises(TransferManifestError):
            transfer_store.publish(self.source, self.store, "0" * 64, IDENTITY)
        other_identity = dict(IDENTITY, dataset_id="4" * 64)
        with self.assertRaises(TransferManifestError):
            transfer_store.publish(self.source, self.store, self.manifest_sha256, other_identity)

    def test_existing_destination_is_never_overwritten(self):
        transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        destination = self.restore_parent / "restored"
        destination.mkdir(mode=0o700)
        sentinel = destination / "owner-data.txt"
        sentinel.write_text("preserve\n", encoding="utf-8")
        os.chmod(sentinel, 0o600)
        with self.assertRaises(TransferManifestError):
            transfer_store.restore(self.store, destination, self.manifest_sha256, IDENTITY)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve\n")

    def test_cleanup_requires_explicit_approval_and_exact_immutable_identity(self):
        transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        object_path = self.store / self.key
        with self.assertRaisesRegex(TransferManifestError, "--approve-cleanup"):
            transfer_store.delete_published(
                self.store,
                self.key,
                self.manifest_sha256,
                IDENTITY,
                approve_cleanup=False,
            )
        with self.assertRaisesRegex(TransferManifestError, "object key does not match"):
            transfer_store.delete_published(
                self.store,
                "another-object",
                self.manifest_sha256,
                IDENTITY,
                approve_cleanup=True,
            )
        self.assertTrue(object_path.is_dir())
        deleted = transfer_store.delete_published(
            self.store,
            self.key,
            self.manifest_sha256,
            IDENTITY,
            approve_cleanup=True,
        )
        self.assertEqual(deleted, self.key)
        self.assertFalse(object_path.exists())

    def test_private_store_mode_is_required_and_lock_is_owner_only(self):
        broad_store = self.base / "broad-store"
        broad_store.mkdir(mode=0o755)
        os.chmod(broad_store, 0o755)
        with self.assertRaises(TransferManifestError):
            transfer_store.publish(self.source, broad_store, self.manifest_sha256, IDENTITY)
        _, _ = transfer_store.publish(self.source, self.store, self.manifest_sha256, IDENTITY)
        lock = self.store / transfer_store.STORE_LOCK_NAME
        self.assertTrue(lock.is_file())
        self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)

    def test_cli_publish_and_restore_use_only_synthetic_data(self):
        script = Path(__file__).resolve().parents[1] / "checkpoint_transfer_store.py"
        common = [
            "--manifest-sha256", self.manifest_sha256,
            "--experiment-id", IDENTITY["experiment_id"],
            "--source-sha", IDENTITY["source_sha"],
            "--config-sha256", IDENTITY["config_sha256"],
            "--dataset-id", IDENTITY["dataset_id"],
            "--tokenizer-sha256", IDENTITY["tokenizer_sha256"],
        ]
        published = subprocess.run(
            [sys.executable, str(script), "publish", str(self.source), str(self.store), *common],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(published.returncode, 0, published.stderr)
        destination = self.restore_parent / "cli-restored"
        restored = subprocess.run(
            [sys.executable, str(script), "restore", str(self.store), str(destination), *common],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(restored.returncode, 0, restored.stderr)
        self.assertEqual(verify_manifest(destination, self.manifest_sha256, IDENTITY)[0], self.manifest_sha256)


if __name__ == "__main__":
    unittest.main()
