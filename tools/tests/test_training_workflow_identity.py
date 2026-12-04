"""Synthetic controls for raw-file and native run-configuration identities."""

import unittest

from tools.training_workflow_identity import (
    final_validation_uses_run_config,
    matches_run_identity,
    native_run_config_sha256,
    require_native_run_config_sha256,
)


SOURCE_SHA = "0123456789abcdef0123456789abcdef01234567"
RAW_CONFIG_SHA = "a" * 64
RUN_CONFIG_SHA = "b" * 64
RUN_IDENTITY = {
    "repository_id": "samuelindra123/xynoos-cyber-model",
    "source_sha": SOURCE_SHA,
    "config_sha256": RUN_CONFIG_SHA,
    "model_id": "xynoos-cyber-0.1",
    "dataset_id": "d" * 64,
    "dataset_sha256": "e" * 64,
    "tokenizer_sha256": "f" * 64,
}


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

    def test_native_digest_must_match_the_frozen_experiment_identity(self):
        self.assertEqual(
            require_native_run_config_sha256(
                self.validation_report(), RAW_CONFIG_SHA, SOURCE_SHA, RUN_CONFIG_SHA
            ),
            RUN_CONFIG_SHA,
        )
        with self.assertRaisesRegex(ValueError, "differs from the frozen experiment"):
            require_native_run_config_sha256(
                self.validation_report(), RAW_CONFIG_SHA, SOURCE_SHA, "c" * 64
            )

    def test_source_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different source revision"):
            native_run_config_sha256(
                self.validation_report(), RAW_CONFIG_SHA, "9" * 40
            )

    def test_runtime_record_requires_every_identity_field(self):
        self.assertTrue(matches_run_identity(RUN_IDENTITY, RUN_IDENTITY))
        raw_digest_record = {**RUN_IDENTITY, "config_sha256": RAW_CONFIG_SHA}
        self.assertFalse(matches_run_identity(raw_digest_record, RUN_IDENTITY))
        missing_tokenizer = dict(RUN_IDENTITY)
        del missing_tokenizer["tokenizer_sha256"]
        self.assertFalse(matches_run_identity(missing_tokenizer, RUN_IDENTITY))


if __name__ == "__main__":
    unittest.main()
