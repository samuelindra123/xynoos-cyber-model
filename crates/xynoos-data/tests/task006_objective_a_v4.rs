#![forbid(unsafe_code)]

use std::{fs, path::PathBuf};

use xynoos_data::{
    BatchConfig, DatasetLimits, ManifestValidator, Split, StreamConfig, Tail, canonical_line,
};
use xynoos_tokenizer::{Boundaries, SpecialToken, TokenizerLimits};

const SPLITS: [(Split, &str, usize); 3] = [
    (Split::Train, "train", 40),
    (Split::Validation, "validation", 12),
    (Split::Test, "test", 12),
];

fn dataset_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/task006-objective-a-v4")
}

#[test]
fn v4_manifest_train_only_tokenizer_and_full_split_streams_are_deterministic() {
    let root = dataset_root();
    let dataset = ManifestValidator::open(&root, DatasetLimits::MAX).unwrap();
    assert_eq!(dataset.records().len(), 64);
    let audit: serde_json::Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/fixtures/task006-objective-a-v4-audit.json"),
        )
        .unwrap(),
    )
    .unwrap();

    let fit = dataset
        .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
        .unwrap();
    assert_eq!(fit.record().train_records, 40);
    let fit_line = canonical_line(fit.record(), DatasetLimits::MAX).unwrap();
    assert_eq!(
        fit_line,
        fs::read(root.join("tokenizer-fit.jsonl")).unwrap()
    );
    let artifact = fs::read(root.join("tokenizer.tsv")).unwrap();
    assert_eq!(fit.artifact(), artifact);
    let verified_fit = dataset
        .verify_fit(&fit_line, &artifact, TokenizerLimits::MAX)
        .unwrap();

    let config = StreamConfig {
        batch: BatchConfig {
            sequence_length: 32,
            stride: 32,
            batch_size: 1,
            tail: Tail::Pad,
            pad_final_batch: false,
        },
        boundaries: Boundaries {
            bos: true,
            eos: true,
        },
        tokenizer_limits: TokenizerLimits::MAX,
    };

    for (split, split_name, expected_documents) in SPLITS {
        let expected_supervised_targets = audit["supervised_targets_by_split"][split_name]
            .as_u64()
            .unwrap() as usize;
        assert_eq!(
            dataset
                .records()
                .iter()
                .filter(|row| row.split == split)
                .count(),
            expected_documents
        );
        let mut stream = dataset
            .fitted_batches(split, &verified_fit, config)
            .unwrap();
        let identity = stream.order_identity();
        let mut batches = 0;
        let mut supervised_targets = 0;
        let mut padded_tails = 0;
        let mut padded_positions = 0;
        let mut observed_batches = Vec::new();
        while let Some(batch) = stream.next_batch().unwrap() {
            assert_eq!(batch.shape(), [1, 32]);
            assert_eq!(batch.input().len(), 32);
            assert_eq!(batch.target().len(), 32);
            assert_eq!(batch.input()[0], SpecialToken::Bos.id());
            let valid = batch.valid_mask().unwrap();
            let loss = batch.loss_mask().unwrap();
            assert_eq!(valid.len(), 32);
            assert_eq!(loss.len(), 32);
            let first_padding = valid.iter().position(|&value| value == 0).unwrap_or(32);
            assert!(valid[..first_padding].iter().all(|&value| value == 1));
            assert!(valid[first_padding..].iter().all(|&value| value == 0));
            assert_eq!(loss, valid);
            assert!(first_padding > 0);
            assert_eq!(batch.target()[first_padding - 1], SpecialToken::Eos.id());
            if first_padding < 32 {
                padded_tails += 1;
                padded_positions += 32 - first_padding;
            }
            supervised_targets += loss.iter().map(|&value| usize::from(value)).sum::<usize>();
            observed_batches.push((
                batch.input().to_vec(),
                batch.target().to_vec(),
                valid.to_vec(),
                loss.to_vec(),
            ));
            batches += 1;
        }
        let stats = stream.stats();
        assert_eq!(
            batches, expected_documents,
            "every document must produce a batch"
        );
        assert_eq!(stats.documents, expected_documents);
        assert_eq!(stats.samples, expected_documents);
        assert_eq!(stats.batches, expected_documents);
        assert_eq!(stats.dropped_tails, 0);
        assert_eq!(stats.padded_tails, padded_tails);
        assert_eq!(stats.padded_positions, padded_positions);
        assert_eq!(
            padded_positions,
            32 * expected_documents - expected_supervised_targets
        );
        assert_eq!(supervised_targets, expected_supervised_targets);

        let mut repeated = dataset
            .fitted_batches(split, &verified_fit, config)
            .unwrap();
        assert_eq!(repeated.order_identity(), identity);
        let mut replayed_batches = Vec::new();
        while let Some(batch) = repeated.next_batch().unwrap() {
            replayed_batches.push((
                batch.input().to_vec(),
                batch.target().to_vec(),
                batch.valid_mask().unwrap().to_vec(),
                batch.loss_mask().unwrap().to_vec(),
            ));
        }
        assert_eq!(observed_batches, replayed_batches);
    }
}
