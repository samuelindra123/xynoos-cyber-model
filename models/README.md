# Model Artifacts

The repository contains the native XYNOOS Cyber 0.1 architecture, training
engine, tokenizer, and CPU inference CLI. Its current reference configuration
has 914,400 parameters. No trained model checkpoint or qualified trained-weight
inference artifact exists yet. Randomly initialized controls are not releases.

See the [pre-release model card](xynoos-cyber-0.1/MODEL_CARD.md) and
[release preparation record](../docs/reports/RELEASE-0.1-PREPARATION.md) for
the present evidence and remaining gates.

Do not commit checkpoints or generated model binaries to Git. Private training
checkpoints, inference-only weights, tokenizer artifacts, and datasets require
separate provenance, retention, and licensing decisions. Do not publish weights
or use public CI artifacts for private checkpoints without explicit approval.
