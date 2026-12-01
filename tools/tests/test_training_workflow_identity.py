"""Synthetic controls for raw-file and native run-configuration identities."""

import unittest

from tools.training_workflow_identity import (
    final_validation_uses_run_config,
    native_run_config_sha256,
)


SOURCE_SHA = "0123456789abcdef0123456789abcdef01234567"
RAW_CONFIG_SHA = "a" * 64
RUN_CONFIG_SHA = "b" * 64


class TrainingWorkflowIdentityTests(unittest.TestCase):
    def validation_report(self):
        return {
            "status": "valid",
            "source_revision": SOURCE_SHA,
            "configuration_file_sha256": RAW_CONFIG_SHA,
            "run_config_sha256": RUN_CONFIG_SHA,
        }

    def test_distinct_raw_and_native_digests_bind_to_the_correct_fields(self):
        digest = native_run_config_sha256(
            self.validation_report(), RAW_CONFIG_SHA, SOURCE_SHA
        )

        self.assertNotEqual(RAW_CONFIG_SHA, RUN_CONFIG_SHA)
        self.assertEqual(digest, RUN_CONFIG_SHA)
        self.assertTrue(final_validation_uses_run_config({"config_sha256": digest}, digest))
        self.assertFalse(
            final_validation_uses_run_config(
                {"config_sha256": RAW_CONFIG_SHA}, digest
            )
        )

    def test_raw_digest_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different configuration bytes"):
            native_run_config_sha256(
                self.validation_report(), "c" * 64, SOURCE_SHA
            )

    def test_source_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different source revision"):
            native_run_config_sha256(
                self.validation_report(), RAW_CONFIG_SHA, "9" * 40
            )


if __name__ == "__main__":
    unittest.main()
