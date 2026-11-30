"""Synthetic-only controls for the local checkpoint transfer manifest."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tools.checkpoint_transfer_manifest import (
    MAX_TOTAL_BYTES,
    MANIFEST_NAME,
    TransferManifestError,
    create_manifest,
    verify_manifest,
)


IDENTITY = {
    "experiment_id": "synthetic-control-v1",
    "source_sha": "0123456789abcdef0123456789abcdef01234567",
    "config_sha256": "1" * 64,
    "dataset_id": "2" * 64,
    "tokenizer_sha256": "3" * 64,
}


class CheckpointTransferManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root = self.base / "recovery"
        self.root.mkdir(mode=0o700)
        (self.root / "experiment.json").write_text('{"synthetic":true}\n', encoding="utf-8")
        os.chmod(self.root / "experiment.json", 0o600)
        dataset = self.root / "dataset"
        dataset.mkdir(mode=0o700)
        (dataset / "payload.jsonl").write_bytes(b'{"synthetic_record":1}\n')
        os.chmod(dataset / "payload.jsonl", 0o600)

    def tearDown(self):
        self.temporary.cleanup()

    def create(self, root=None, max_total_bytes=MAX_TOTAL_BYTES):
        return create_manifest(root or self.root, IDENTITY, max_total_bytes)

    def test_manifest_is_deterministic_and_roundtrips_a_synthetic_copy(self):
        digest, count, total = self.create()
        manifest_bytes = (self.root / MANIFEST_NAME).read_bytes()
        self.assertEqual(self.create(), (digest, count, total))
        self.assertEqual((self.root / MANIFEST_NAME).read_bytes(), manifest_bytes)
        restored = self.base / "restored"
        shutil.copytree(self.root, restored, copy_function=shutil.copy2)
        self.assertEqual(verify_manifest(restored, digest, IDENTITY), (digest, count, total))

    def test_cli_create_and_verify_roundtrip(self):
        script = Path(__file__).resolve().parents[1] / "checkpoint_transfer_manifest.py"
        identity_arguments = [
            "--experiment-id", IDENTITY["experiment_id"],
            "--source-sha", IDENTITY["source_sha"],
            "--config-sha256", IDENTITY["config_sha256"],
            "--dataset-id", IDENTITY["dataset_id"],
            "--tokenizer-sha256", IDENTITY["tokenizer_sha256"],
        ]
        created = subprocess.run(
            [sys.executable, str(script), "create", str(self.root), *identity_arguments],
            check=True, capture_output=True, text=True,
        )
        digest = created.stdout.splitlines()[0].split()[1]
        verified = subprocess.run(
            [sys.executable, str(script), "verify", str(self.root), "--manifest-sha256", digest,
             *identity_arguments],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(verified.stdout.splitlines()[0], f"MANIFEST_SHA256 {digest}")

    def test_changed_file_is_rejected(self):
        digest, _, _ = self.create()
        with (self.root / "experiment.json").open("ab") as file:
            file.write(b"changed")
        with self.assertRaises(TransferManifestError):
            verify_manifest(self.root, digest, IDENTITY)

    def test_missing_and_extra_files_are_rejected(self):
        digest, _, _ = self.create()
        (self.root / "experiment.json").unlink()
        with self.assertRaises(TransferManifestError):
            verify_manifest(self.root, digest, IDENTITY)
        (self.root / "experiment.json").write_text("restored\n", encoding="utf-8")
        os.chmod(self.root / "experiment.json", 0o600)
        (self.root / "extra.txt").write_text("extra\n", encoding="utf-8")
        os.chmod(self.root / "extra.txt", 0o600)
        with self.assertRaises(TransferManifestError):
            verify_manifest(self.root, digest, IDENTITY)

    def test_wrong_external_digest_or_identity_is_rejected(self):
        digest, _, _ = self.create()
        with self.assertRaises(TransferManifestError):
            verify_manifest(self.root, "0" * 64, IDENTITY)
        other_identity = dict(IDENTITY, dataset_id="4" * 64)
        with self.assertRaises(TransferManifestError):
            verify_manifest(self.root, digest, other_identity)

    def test_size_cap_is_enforced_before_manifest_publication(self):
        with self.assertRaises(TransferManifestError):
            self.create(max_total_bytes=1)
        self.assertFalse((self.root / MANIFEST_NAME).exists())

    def test_symlinks_and_hardlinks_are_rejected(self):
        external = self.base / "outside.txt"
        external.write_text("synthetic\n", encoding="utf-8")
        os.chmod(external, 0o600)
        (self.root / "link.txt").symlink_to(external)
        with self.assertRaises(TransferManifestError):
            self.create()
        (self.root / "link.txt").unlink()
        os.link(external, self.root / "linked.txt")
        with self.assertRaises(TransferManifestError):
            self.create()

    def test_transient_process_state_and_broad_permissions_are_rejected(self):
        (self.root / "stop.request").write_text("stop\n", encoding="utf-8")
        os.chmod(self.root / "stop.request", 0o600)
        with self.assertRaises(TransferManifestError):
            self.create()
        (self.root / "stop.request").unlink()
        os.chmod(self.root / "experiment.json", 0o644)
        with self.assertRaises(TransferManifestError):
            self.create()
        os.chmod(self.root / "experiment.json", 0o600)
        os.chmod(self.root, 0o755)
        with self.assertRaises(TransferManifestError):
            self.create()

    def test_noncanonical_manifest_is_rejected_even_with_matching_digest(self):
        digest, _, _ = self.create()
        manifest = self.root / MANIFEST_NAME
        payload = json.loads(manifest.read_text(encoding="ascii"))
        manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
        os.chmod(manifest, 0o600)
        changed_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.assertNotEqual(changed_digest, digest)
        with self.assertRaises(TransferManifestError):
            verify_manifest(self.root, changed_digest, IDENTITY)


if __name__ == "__main__":
    unittest.main()
