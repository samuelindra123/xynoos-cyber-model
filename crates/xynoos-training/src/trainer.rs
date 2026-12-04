use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use xynoos_autograd::{
    AdamW, CandidateTrainingPolicy, GradientClipMetrics, ResourceLimits,
    WeightedGradientAccumulator,
};
use xynoos_data::Batch;
use xynoos_tokenizer::Tokenizer;
use xynoos_transformer::{CandidateTrainingBatch, Config, Transformer};

use crate::{
    BatchSource, CheckpointCodec, CheckpointCounters, CheckpointSnapshot, MemoryPhase, Result,
    RunHandoff, RunIdentity, RunJournal, StopToken, TrainingConfig, TrainingError,
    TrainingRunBudget,
    checkpoint::next_batch_identity,
    process_vm_hwm_bytes,
    runtime::{RunLogWriter, hex, validate_root},
};

// Cumulative-work accounting uses one work unit per maximum checkpoint byte.
// This is a conservative, deterministic I/O allowance under the 16 MiB codec cap.
const CHECKPOINT_IO_WORK: u64 = (16 * 1024 * 1024) as u64;
const FINAL_VALIDATION_FILE: &str = "final-validation.json";
const FINAL_VALIDATION_STATE_IO_WORK: u64 = 64 * 1024;
const METRICS_LOG_BYTES_LIMIT: usize = 2 * 1024 * 1024;

#[cfg(test)]
fn k_pause_at(boundary: &str) {
    use std::{io::Read, os::unix::net::UnixStream};

    if std::env::var("XYNOOS_K_INTERRUPT_AT").as_deref() != Ok(boundary) {
        return;
    }
    let path = std::env::var("XYNOOS_K_GATE_SOCKET").expect("K interruption gate socket");
    let mut stream = UnixStream::connect(path).expect("connect K interruption gate");
    stream
        .write_all(boundary.as_bytes())
        .expect("signal K interruption boundary");
    stream.flush().expect("flush K interruption boundary");
    let mut release = [0_u8; 1];
    stream
        .read_exact(&mut release)
        .expect("receive K interruption release");
    assert_eq!(release, [b'x']);
    std::process::exit(86);
}

#[cfg(not(test))]
fn k_pause_at(_: &str) {}

#[cfg(test)]
fn h2_interrupt_process_at(boundary: &str) {
    if std::env::var("XYNOOS_H2_INTERRUPT_AT").as_deref() == Ok(boundary) {
        // `process::exit` deliberately skips Rust stack destructors so the
        // subprocess control exercises OS lock release after abrupt exit.
        std::process::exit(86);
    }
}

#[cfg(test)]
fn h2_wait_after_resume_lock() {
    use std::{io::Read, os::unix::net::UnixStream};

    let Ok(path) = std::env::var("XYNOOS_H2_LOCK_GATE_SOCKET") else {
        return;
    };
    let mut stream = UnixStream::connect(path).expect("connect resume-lock synchronization socket");
    let mut release = [0_u8; 1];
    stream
        .read_exact(&mut release)
        .expect("receive explicit resume-lock release");
    assert_eq!(release, [1]);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Requested,
    AttemptRuntimeLimit,
    LineageRuntimeLimit,
    ConsumedTokenLimit,
    SupervisedTokenLimit,
    CumulativeWorkLimit,
    UpdateLimit,
    ScheduleComplete,
    InputExhausted,
    NumericalFailure,
    Failure,
}

impl StopReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::Requested => "requested",
            Self::AttemptRuntimeLimit => "attempt_runtime_limit",
            Self::LineageRuntimeLimit => "lineage_runtime_limit",
            Self::ConsumedTokenLimit => "consumed_token_limit",
            Self::SupervisedTokenLimit => "supervised_token_limit",
            Self::CumulativeWorkLimit => "cumulative_work_limit",
            Self::UpdateLimit => "update_limit",
            Self::ScheduleComplete => "schedule_complete",
            Self::InputExhausted => "input_exhausted",
            Self::NumericalFailure => "numerical_failure",
            Self::Failure => "failure",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeSummary {
    pub samples: u64,
    pub mean_ms: f64,
    pub sample_stddev_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

impl TimeSummary {
    fn json(self) -> Value {
        json!({
            "samples": self.samples,
            "mean_ms": self.mean_ms,
            "sample_stddev_ms": self.sample_stddev_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        })
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Samples {
    count: u64,
    mean_ns: f64,
    m2_ns: f64,
    min_ns: u64,
    max_ns: u64,
}

impl Samples {
    fn push(&mut self, value: Duration) {
        let ns = value.as_nanos().min(u64::MAX as u128) as u64;
        self.count += 1;
        self.min_ns = if self.count == 1 {
            ns
        } else {
            self.min_ns.min(ns)
        };
        self.max_ns = self.max_ns.max(ns);
        let delta = ns as f64 - self.mean_ns;
        self.mean_ns += delta / self.count as f64;
        self.m2_ns += delta * (ns as f64 - self.mean_ns);
    }

    fn summary(self) -> TimeSummary {
        TimeSummary {
            samples: self.count,
            mean_ms: self.mean_ns / 1_000_000.0,
            sample_stddev_ms: if self.count < 2 {
                0.0
            } else {
                (self.m2_ns / (self.count - 1) as f64).sqrt() / 1_000_000.0
            },
            min_ms: self.min_ns as f64 / 1_000_000.0,
            max_ms: self.max_ns as f64 / 1_000_000.0,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Timings {
    initialization: Samples,
    dataset_preparation: Samples,
    forward: Samples,
    backward: Samples,
    gradient_transfer: Samples,
    weighted_accumulation: Samples,
    normalize_clip: Samples,
    optimizer_commit: Samples,
    full_update: Samples,
    validation: Samples,
    checkpoint_write: Samples,
    checkpoint_load: Samples,
    shutdown: Samples,
}

impl Timings {
    fn json(self) -> Value {
        json!({
            "initialization": self.initialization.summary().json(),
            "dataset_preparation": self.dataset_preparation.summary().json(),
            "forward": self.forward.summary().json(),
            "backward": self.backward.summary().json(),
            "gradient_transfer": self.gradient_transfer.summary().json(),
            "weighted_accumulation": self.weighted_accumulation.summary().json(),
            "normalization_and_clipping": self.normalize_clip.summary().json(),
            "adamw_staging_and_commit": self.optimizer_commit.summary().json(),
            "full_optimizer_step": self.full_update.summary().json(),
            "validation": self.validation.summary().json(),
            "checkpoint_write": self.checkpoint_write.summary().json(),
            "checkpoint_load": self.checkpoint_load.summary().json(),
            "shutdown": self.shutdown.summary().json(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct TrainingReport {
    pub experiment_id: String,
    pub stop_reason: StopReason,
    pub counters: CheckpointCounters,
    pub attempt_runtime_ns: u64,
    pub process_attempts: u64,
    pub last_loss: Option<f64>,
    pub last_pre_clip_norm: Option<f64>,
    pub last_post_clip_norm: Option<f64>,
    pub last_update_norm: Option<f64>,
    pub supervised_tokens_per_second: f64,
    pub owned_memory_peak_bytes: usize,
    pub charged_owned_current_bytes: usize,
    pub autograd_ledger_peak_bytes: usize,
    pub autograd_ledger_current_bytes: usize,
    pub process_vm_hwm_bytes: Option<u64>,
    pub timings: Value,
}

impl TrainingReport {
    fn json(&self, repository_id: &str, source_sha: &str, config_digest: [u8; 32]) -> Value {
        json!({
            "schema_version": 1,
            "experiment_id": self.experiment_id,
            "repository_id": repository_id,
            "source_sha": source_sha,
            "config_sha256": hex(&config_digest),
            "model_id": crate::MODEL_ID,
            "stop_reason": self.stop_reason.as_str(),
            "attempt_runtime_ns": self.attempt_runtime_ns,
            "process_attempts": self.process_attempts,
            "counters": counter_json(self.counters),
            "last_loss": self.last_loss,
            "last_pre_clip_gradient_norm": self.last_pre_clip_norm,
            "last_post_clip_gradient_norm": self.last_post_clip_norm,
            "last_parameter_update_norm": self.last_update_norm,
            "supervised_tokens_per_second": self.supervised_tokens_per_second,
            "memory": {
                "charged_owned_peak_bytes": self.owned_memory_peak_bytes,
                "charged_owned_current_bytes": self.charged_owned_current_bytes,
                "autograd_ledger_peak_bytes": self.autograd_ledger_peak_bytes,
                "autograd_ledger_current_bytes": self.autograd_ledger_current_bytes,
                "process_vm_hwm_bytes": self.process_vm_hwm_bytes,
            },
            "timings": self.timings,
        })
    }
}

#[derive(Debug, Default)]
struct Window {
    microbatches: usize,
    loss_weighted_sum: f64,
    loss_supervised: u64,
}

pub struct Trainer<S: BatchSource> {
    root: PathBuf,
    identity: RunIdentity,
    config: TrainingConfig,
    source: S,
    tail_policy: xynoos_data::Tail,
    model: Transformer,
    optimizer: AdamW,
    accumulator: Option<WeightedGradientAccumulator>,
    policy: CandidateTrainingPolicy,
    journal: RunJournal,
    counters: CheckpointCounters,
    run_budget: TrainingRunBudget,
    ledger_persistent_baseline: usize,
    stop: StopToken,
    log: RunLogWriter<Box<dyn Write>>,
    final_validation: Option<Value>,
    checkpoint_sha256: [u8; 32],
    parameter_sha256: [u8; 32],
    checkpoint_optimizer_step: u64,
    final_validation_attempted: bool,
    timings: Timings,
    pending_consumed: u64,
    pending_supervised: u64,
    last_loss: Option<f64>,
    last_clip: Option<GradientClipMetrics>,
    last_update_norm: Option<f64>,
    attempt_started: Option<Instant>,
    attempt_base_runtime_ns: u64,
    experiment_id: String,
    finalized: bool,
}

impl<S: BatchSource> Trainer<S> {
    pub fn new(
        root: &Path,
        identity: RunIdentity,
        config: TrainingConfig,
        tokenizer: &Tokenizer,
        source: S,
        stop: StopToken,
    ) -> Result<Self> {
        Self::construct(root, identity, config, tokenizer, source, stop, None)
    }

    pub fn resume(
        root: &Path,
        identity: RunIdentity,
        config: TrainingConfig,
        tokenizer: &Tokenizer,
        source: S,
        stop: StopToken,
    ) -> Result<Self> {
        Self::construct(root, identity, config, tokenizer, source, stop, Some(()))
    }

    fn construct(
        root: &Path,
        identity: RunIdentity,
        config: TrainingConfig,
        tokenizer: &Tokenizer,
        mut source: S,
        stop: StopToken,
        resume: Option<()>,
    ) -> Result<Self> {
        let started = Instant::now();
        let tail_policy = source.tail_policy();
        validate_root(root)?;
        config.validate_static()?;
        if source.split() != xynoos_data::Split::Train
            || source.order_identity() != identity.data_order_identity()
        {
            return Err(TrainingError::InvalidIdentity);
        }
        validate_data_memory(&source, tokenizer, config)?;
        identity.validate(tokenizer)?;
        let checkpoint_path = root.join("checkpoint.xyckpt");
        let existing = fs::symlink_metadata(&checkpoint_path);
        match (resume.is_some(), existing) {
            (false, Ok(metadata)) if metadata.is_file() && !metadata.file_type().is_symlink() => {
                return Err(TrainingError::Checkpoint("checkpoint_exists_use_resume"));
            }
            (false, Ok(_)) => return Err(TrainingError::InvalidConfiguration),
            (true, Err(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(TrainingError::Checkpoint("resume_checkpoint_missing"));
            }
            (true, Ok(metadata)) if !metadata.is_file() || metadata.file_type().is_symlink() => {
                return Err(TrainingError::InvalidConfiguration);
            }
            (_, Err(error)) if error.kind() != std::io::ErrorKind::NotFound => {
                return Err(error.into());
            }
            _ => {}
        }

        let digest = config.digest(&identity);
        let mut journal = if resume.is_some() {
            RunJournal::open_existing(root, digest, CheckpointCounters::default(), config.limits())?
        } else {
            RunJournal::open(root, digest, CheckpointCounters::default(), config.limits())?
        };
        cleanup_temporary_artifacts(root)?;
        if resume.is_none() {
            let progress = journal.progress();
            if progress.attempted_consumed_tokens != 0
                || progress.attempted_supervised_tokens != 0
                || progress.cumulative_work != 0
                || progress.active_runtime_ns != 0
                || progress.attempted_updates != 0
                || progress.checkpoint_sequence != 0
                || progress.process_attempts != 0
            {
                return Err(TrainingError::Checkpoint("lineage_exists_use_resume"));
            }
        }
        let attempt_started = journal.begin_attempt()?;
        #[cfg(test)]
        if resume.is_some() {
            h2_wait_after_resume_lock();
        }
        #[cfg(test)]
        h2_interrupt_process_at("after-journal-initialization");
        k_pause_at("after-resume-lock");
        let attempt_base_runtime_ns = journal.progress().active_runtime_ns;
        let run_budget = TrainingRunBudget::new(config.memory())?;
        let mut timings = Timings::default();
        let (
            model,
            optimizer,
            counters,
            checkpoint_load_time,
            checkpoint_sha256,
            checkpoint_optimizer_step,
        ) = if let Some(()) = resume {
            let _reservation = run_budget.reserve_phase(MemoryPhase::Resume)?;
            let checkpoint_metadata = fs::symlink_metadata(&checkpoint_path)?;
            if !checkpoint_metadata.is_file()
                || checkpoint_metadata.file_type().is_symlink()
                || checkpoint_metadata.len() == 0
                || checkpoint_metadata.len() > CHECKPOINT_IO_WORK
            {
                return Err(TrainingError::Checkpoint("invalid_file_size_or_type"));
            }
            journal.precharge_auxiliary_work(
                checkpoint_metadata
                    .len()
                    .checked_mul(2)
                    .ok_or(TrainingError::ArithmeticOverflow)?,
            )?;
            let load_start = Instant::now();
            let checkpoint = CheckpointCodec::load(root, &identity, config, tokenizer)?;
            if source.order_identity() != checkpoint.identity.data_order_identity()
                || checkpoint.next_batch_identity
                    != next_batch_identity(&source.order_identity(), checkpoint.cursor)
            {
                return Err(TrainingError::Checkpoint("next_batch_identity_mismatch"));
            }
            if tail_policy != checkpoint.tail_policy {
                return Err(TrainingError::Checkpoint("tail_policy_mismatch"));
            }
            source.seek_to(checkpoint.cursor)?;
            journal.reconcile_checkpoint(checkpoint.counters)?;
            let mut model = Transformer::new(
                Config::RESEARCH_CANDIDATE,
                tokenizer,
                config.seed(),
                config.autograd_limits(),
            )?;
            model.restore_checkpoint_values(&checkpoint.parameters, checkpoint.optimizer_step)?;
            let optimizer = AdamW::restore(
                model.parameters(),
                config.optimizer(),
                checkpoint.optimizer_step,
                checkpoint.beta1_power,
                checkpoint.beta2_power,
                &checkpoint.first_moments,
                &checkpoint.second_moments,
            )?;
            (
                model,
                optimizer,
                checkpoint.counters,
                load_start.elapsed(),
                checkpoint.digest,
                checkpoint.optimizer_step,
            )
        } else {
            if source.cursor() != 0 {
                return Err(TrainingError::InvalidConfiguration);
            }
            let _reservation = run_budget.reserve_phase(MemoryPhase::Initialization)?;
            let model = Transformer::new(
                Config::RESEARCH_CANDIDATE,
                tokenizer,
                config.seed(),
                config.autograd_limits(),
            )?;
            let optimizer = AdamW::new(model.parameters(), config.optimizer())?;
            (
                model,
                optimizer,
                CheckpointCounters::default(),
                Duration::ZERO,
                [0_u8; 32],
                0,
            )
        };
        let parameter_sha256 = parameter_identity_sha256(&model)?;
        timings.initialization.push(started.elapsed());
        if checkpoint_load_time != Duration::ZERO {
            timings.checkpoint_load.push(checkpoint_load_time);
        }
        let progress = journal.progress();
        let policy_limits = config.limits().candidate_policy()?;
        let prior_runtime = Duration::from_nanos(
            progress.active_runtime_ns.min(
                config
                    .limits()
                    .max_runtime()
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
            ),
        );
        let mut policy = CandidateTrainingPolicy::restore(
            policy_limits,
            progress.attempted_consumed_tokens,
            progress.attempted_supervised_tokens,
            progress.cumulative_work,
            optimizer.step_count(),
            progress.attempted_updates,
            prior_runtime,
        )?;
        let accumulator = WeightedGradientAccumulator::new(
            model.parameters(),
            config.limits().microbatches_per_update(),
        )?;
        let ledger_persistent_baseline = model.parameters().accounted_bytes();
        let experiment_id = crate::config::experiment_id(&identity, config);
        let (final_validation, final_validation_bytes) = if resume.is_some() {
            read_final_validation_state(
                root,
                &identity,
                config,
                &experiment_id,
                checkpoint_sha256,
                parameter_sha256,
                checkpoint_optimizer_step,
                counters.checkpoint_sequence,
                journal.progress(),
            )?
        } else {
            match fs::symlink_metadata(final_validation_path(root)) {
                Ok(_) => return Err(TrainingError::Checkpoint("lineage_exists_use_resume")),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            (None, 0)
        };
        let metrics_path = root.join("metrics.jsonl");
        let (metric_records, metrics_bytes) = read_metrics_log(&metrics_path, &experiment_id)?;
        validate_final_validation_metrics(&metric_records, final_validation.as_ref())?;
        let recovery_read_work = u64::try_from(final_validation_bytes)
            .ok()
            .and_then(|bytes| bytes.checked_add(metrics_bytes as u64))
            .ok_or(TrainingError::ArithmeticOverflow)?;
        if recovery_read_work != 0 {
            journal.precharge_auxiliary_work(recovery_read_work)?;
            policy.charge_auxiliary_work(model.parameters(), recovery_read_work)?;
        }
        let mut counters = counters;
        let progress = journal.progress();
        counters.attempted_consumed_tokens = progress.attempted_consumed_tokens;
        counters.attempted_supervised_tokens = progress.attempted_supervised_tokens;
        counters.cumulative_work = progress.cumulative_work;
        counters.cumulative_runtime_ns = progress.active_runtime_ns;
        counters.attempted_updates = progress.attempted_updates;
        counters.checkpoint_sequence = progress.checkpoint_sequence;
        counters.completed_updates = optimizer.step_count();
        if let Some(state) = final_validation.as_ref() {
            let validation_total = state["validation_supervised_tokens_after"]
                .as_u64()
                .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
            if counters.validation_supervised_tokens > validation_total {
                return Err(TrainingError::Checkpoint(
                    "final_validation_counter_mismatch",
                ));
            }
            counters.validation_supervised_tokens = validation_total;
        }
        counters.discarded_consumed_tokens = progress
            .attempted_consumed_tokens
            .checked_sub(counters.committed_consumed_tokens)
            .ok_or(TrainingError::Checkpoint(
                "committed_tokens_exceed_attempts",
            ))?;
        if resume.is_none() {
            counters.committed_cursor = 0;
        }
        let metrics_file = open_append_file(&metrics_path)?;
        let writer: Box<dyn Write> = Box::new(BufWriter::new(metrics_file));
        let log = RunLogWriter::new(writer, &identity, config);
        RunHandoff::for_run(
            &identity,
            config,
            "checkpoint.xyckpt".into(),
            "metrics.jsonl".into(),
        )
        .write_atomic(root)?;
        let mut trainer = Self {
            root: root.to_path_buf(),
            identity,
            config,
            source,
            tail_policy,
            model,
            optimizer,
            accumulator: Some(accumulator),
            policy,
            journal,
            counters,
            run_budget,
            ledger_persistent_baseline,
            stop,
            log,
            final_validation,
            checkpoint_sha256,
            parameter_sha256,
            checkpoint_optimizer_step,
            final_validation_attempted: false,
            timings,
            pending_consumed: 0,
            pending_supervised: 0,
            last_loss: None,
            last_clip: None,
            last_update_norm: None,
            attempt_started: Some(attempt_started),
            attempt_base_runtime_ns,
            experiment_id,
            finalized: false,
        };
        trainer
            .log
            .write_event(
                if resume.is_some() { "resume" } else { "start" },
                json!({
                    "completed_updates": trainer.counters.completed_updates,
                    "committed_cursor": trainer.counters.committed_cursor,
                    "attempted_consumed_tokens": trainer.counters.attempted_consumed_tokens,
                    "cumulative_work": trainer.counters.cumulative_work,
                    "owned_memory_cap_bytes": trainer.config.limits().owned_memory_bytes(),
                }),
            )
            .map_err(|_| TrainingError::Logging("start_or_resume"))?;
        // Establish a durable step-zero recovery point before returning the
        // trainer to any caller that can perform an optimizer update. The
        // conservative maximum checkpoint I/O charge is journaled first, so
        // interruption during serialization never refunds that work.
        if resume.is_none() {
            trainer.charge_auxiliary_work(CHECKPOINT_IO_WORK)?;
            #[cfg(test)]
            h2_interrupt_process_at("after-step-zero-precharge");
            trainer.write_checkpoint_inner()?;
            #[cfg(test)]
            h2_interrupt_process_at("after-step-zero-publication");
        }
        Ok(trainer)
    }

    pub fn model(&self) -> &Transformer {
        &self.model
    }

    pub fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    pub fn counters(&self) -> CheckpointCounters {
        self.counters
    }

    pub fn run(&mut self, mut validation: Option<&mut dyn BatchSource>) -> Result<TrainingReport> {
        if self.finalized || self.attempt_started.is_none() {
            return Err(TrainingError::InvalidConfiguration);
        }
        let mut primary_error = None;
        let final_checkpoint_reserved = match self.charge_auxiliary_work(CHECKPOINT_IO_WORK) {
            Ok(()) => true,
            Err(error) => {
                primary_error = Some(error);
                false
            }
        };
        let mut reason = if final_checkpoint_reserved {
            match self.run_updates(&mut validation) {
                Ok(reason) => reason,
                Err(error) => {
                    let failed_reason = if is_numerical_failure(&error) {
                        StopReason::NumericalFailure
                    } else {
                        StopReason::Failure
                    };
                    primary_error = Some(error);
                    failed_reason
                }
            }
        } else {
            StopReason::Failure
        };
        if primary_error.is_none()
            && self.optimizer.step_count() >= self.config.schedule().total_updates()
            && !self.final_validation_attempted
            && !matches!(
                reason,
                StopReason::Requested
                    | StopReason::AttemptRuntimeLimit
                    | StopReason::LineageRuntimeLimit
                    | StopReason::NumericalFailure
                    | StopReason::Failure
            )
        {
            let finalization = if let Some(state) = self.final_validation.clone() {
                self.ensure_final_validation_event(&state)
            } else if let Some(source) = validation {
                self.validate_once(source, true)
            } else {
                Ok(())
            };
            match finalization {
                Ok(()) => {
                    self.final_validation_attempted = true;
                    if self.final_validation.is_some() {
                        reason = StopReason::ScheduleComplete;
                    }
                }
                Err(error) => {
                    if let Some(stop) = budget_stop_reason(&error) {
                        reason = stop;
                    } else if matches!(
                        &error,
                        TrainingError::Autograd(
                            xynoos_autograd::AutogradError::TrainingPolicyExhausted
                        )
                    ) {
                        reason = StopReason::CumulativeWorkLimit;
                    } else {
                        reason = if is_numerical_failure(&error) {
                            StopReason::NumericalFailure
                        } else {
                            StopReason::Failure
                        };
                        primary_error = Some(error);
                    }
                }
            }
        }
        let mut attempt_runtime_ns = 0_u64;

        if self.pending_consumed != 0
            && let Err(error) = self.discard_pending()
        {
            primary_error.get_or_insert(error);
        }
        let _ = self.source.seek_to(self.counters.committed_cursor);
        if let Some(attempt_started) = self.attempt_started.take() {
            if let Err(error) = self.write_checkpoint(final_checkpoint_reserved) {
                primary_error.get_or_insert(error);
            }
            match self.journal.finish_attempt() {
                Ok(active) => self.counters.cumulative_runtime_ns = active,
                Err(error) => {
                    primary_error.get_or_insert(error);
                }
            }
            attempt_runtime_ns = attempt_started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.counters.cumulative_runtime_ns = self.counters.cumulative_runtime_ns.max(
                (self.attempt_base_runtime_ns as u128 + attempt_runtime_ns as u128)
                    .min(u64::MAX as u128) as u64,
            );
            if reason == StopReason::ScheduleComplete
                && let Some(limit) = completion_runtime_stop_reason(
                    attempt_runtime_ns,
                    self.attempt_base_runtime_ns,
                    self.config.limits().max_attempt_runtime(),
                    self.config.limits().max_runtime(),
                )
            {
                reason = limit;
            }
        } else {
            self.counters.cumulative_runtime_ns = self.journal.progress().active_runtime_ns;
        }
        if self.final_validation.is_some() {
            k_pause_at("after-final-validation-before-report");
        }
        self.counters.attempted_consumed_tokens = self.journal.progress().attempted_consumed_tokens;
        self.counters.attempted_supervised_tokens =
            self.journal.progress().attempted_supervised_tokens;
        self.counters.cumulative_work = self.journal.progress().cumulative_work;
        self.counters.attempted_updates = self.journal.progress().attempted_updates;
        self.counters.checkpoint_sequence = self.journal.progress().checkpoint_sequence;
        if let Some(error) = primary_error.as_ref().map(|error| format!("{error:?}"))
            && let Err(logging_error) = self.log.write_event(
                "failure",
                json!({
                    "error": error,
                    "numerical_failure": primary_error.as_ref().is_some_and(is_numerical_failure),
                    "completed_updates": self.counters.completed_updates,
                }),
            )
        {
            primary_error.get_or_insert(logging_error);
        }
        if let Err(error) = self.log.write_event(
            "stop",
            json!({
                "reason": reason.as_str(),
                "completed_updates": self.counters.completed_updates,
                "attempted_consumed_tokens": self.counters.attempted_consumed_tokens,
                "committed_consumed_tokens": self.counters.committed_consumed_tokens,
            }),
        ) {
            primary_error.get_or_insert(error);
        }
        let report_path = self.root.join("final-report.json");
        if self.log.flush().is_err() {
            primary_error.get_or_insert(TrainingError::Logging("final_flush"));
        }
        let first_report = self.build_report(reason, attempt_runtime_ns);
        let mut report_json = first_report.json(
            self.identity.source_repository_id(),
            self.identity.source_revision(),
            self.config.digest(&self.identity),
        );
        report_json["final_validation"] = self.final_validation_report_binding();
        if let Some(error) = &primary_error {
            report_json["error"] = json!(format!("{error:?}"));
        }
        let shutdown_start = Instant::now();
        if let Err(_error) = write_json_atomic(&self.root, &report_path, &report_json) {
            primary_error.get_or_insert(TrainingError::RuntimeArtifact("final-report"));
        }
        self.timings.shutdown.push(shutdown_start.elapsed());
        let report = self.build_report(reason, attempt_runtime_ns);
        let mut final_json = report.json(
            self.identity.source_repository_id(),
            self.identity.source_revision(),
            self.config.digest(&self.identity),
        );
        final_json["final_validation"] = self.final_validation_report_binding();
        if let Some(error) = &primary_error {
            final_json["error"] = json!(format!("{error:?}"));
        }
        if let Err(_error) = write_json_atomic(&self.root, &report_path, &final_json) {
            primary_error.get_or_insert(TrainingError::RuntimeArtifact("final-report"));
        }
        if let Err(error) = cleanup_temporary_artifacts(&self.root) {
            primary_error.get_or_insert(error);
        }
        self.finalized = true;
        match primary_error {
            Some(error) => Err(error),
            None => Ok(report),
        }
    }

    fn run_updates(&mut self, validation: &mut Option<&mut dyn BatchSource>) -> Result<StopReason> {
        if let Some(source) = validation.as_deref() {
            if source.split() != xynoos_data::Split::Validation
                || source.order_identity() != self.identity.validation_order_identity()
            {
                return Err(TrainingError::InvalidIdentity);
            }
            validate_data_source_memory(source, self.config)?;
        }
        loop {
            if let Some(reason) = self.safe_stop()? {
                return Ok(reason);
            }
            let mut window = Window::default();
            let window_start = Instant::now();
            let max_microbatches = self.config.limits().microbatches_per_update();
            while window.microbatches < max_microbatches {
                if let Some(reason) = self.safe_stop()? {
                    return Ok(reason);
                }
                const BATCH_READER_WORK: u64 = 32;
                if let Err(error) = self.journal.precharge_auxiliary_work(BATCH_READER_WORK) {
                    if let Some(reason) = budget_stop_reason(&error) {
                        return Ok(reason);
                    }
                    return Err(error);
                }
                if let Err(error) = self
                    .policy
                    .charge_auxiliary_work(self.model.parameters(), BATCH_READER_WORK)
                {
                    if matches!(
                        error,
                        xynoos_autograd::AutogradError::TrainingPolicyExhausted
                    ) {
                        return Ok(StopReason::CumulativeWorkLimit);
                    }
                    return Err(error.into());
                }
                let data_start = Instant::now();
                let Some(batch) = self.source.next_batch()? else {
                    self.timings.dataset_preparation.push(data_start.elapsed());
                    return Ok(StopReason::InputExhausted);
                };
                self.timings.dataset_preparation.push(data_start.elapsed());
                let (consumed, supervised) = count_batch(&batch)?;
                let _backward_reservation = if supervised == 0 {
                    None
                } else {
                    Some(self.run_budget.reserve_phase(MemoryPhase::Backward)?)
                };
                let micro_work = if supervised == 0 {
                    0
                } else {
                    (ResourceLimits::MAX_WORK as u64)
                        .checked_add(160_000_000)
                        .and_then(|work| work.checked_add(74 * 4))
                        .ok_or(TrainingError::ArithmeticOverflow)?
                };
                if let Err(error) = self
                    .journal
                    .precharge_microbatch(consumed, supervised, micro_work)
                {
                    if let Some(reason) = budget_stop_reason(&error) {
                        return Ok(reason);
                    }
                    return Err(error);
                }
                self.pending_consumed = self
                    .pending_consumed
                    .checked_add(consumed)
                    .ok_or(TrainingError::ArithmeticOverflow)?;
                self.pending_supervised = self
                    .pending_supervised
                    .checked_add(supervised)
                    .ok_or(TrainingError::ArithmeticOverflow)?;
                window.microbatches += 1;
                let forward_start = Instant::now();
                let evaluated = self
                    .model
                    .evaluate_candidate_training(&batch, &mut self.policy);
                self.timings.forward.push(forward_start.elapsed());
                let evaluated = match evaluated {
                    Ok(value) => value,
                    Err(error) => {
                        if matches!(
                            error,
                            xynoos_transformer::Error::Autograd(
                                xynoos_autograd::AutogradError::TrainingPolicyExhausted
                            )
                        ) {
                            if let Some(reason) = self.safe_stop()? {
                                return Ok(reason);
                            }
                            return Ok(StopReason::CumulativeWorkLimit);
                        }
                        return Err(error.into());
                    }
                };
                match evaluated {
                    CandidateTrainingBatch::Skipped { .. } => {
                        let accumulation_start = Instant::now();
                        self.accumulator
                            .as_mut()
                            .ok_or(TrainingError::InvalidConfiguration)?
                            .add_empty(self.model.parameters())?;
                        self.timings
                            .weighted_accumulation
                            .push(accumulation_start.elapsed());
                    }
                    CandidateTrainingBatch::Evaluated {
                        evaluation,
                        supervised_tokens,
                        ..
                    } => {
                        let loss = f64::from(evaluation.loss());
                        let forward_metrics = evaluation.metrics()?;
                        let backward_start = Instant::now();
                        let reverse = evaluation.backward()?;
                        self.timings.backward.push(backward_start.elapsed());
                        let transfer_start = Instant::now();
                        let (gradients, tape_metrics) = reverse.into_gradients()?;
                        self.timings
                            .gradient_transfer
                            .push(transfer_start.elapsed());
                        let accumulation_start = Instant::now();
                        self.accumulator
                            .as_mut()
                            .ok_or(TrainingError::InvalidConfiguration)?
                            .add(self.model.parameters(), gradients, supervised_tokens)?;
                        self.timings
                            .weighted_accumulation
                            .push(accumulation_start.elapsed());
                        window.loss_weighted_sum += loss * supervised_tokens as f64;
                        window.loss_supervised = window
                            .loss_supervised
                            .checked_add(supervised_tokens)
                            .ok_or(TrainingError::ArithmeticOverflow)?;
                        self.log.write_event(
                            "microbatch",
                            json!({
                                "loss": loss,
                                "consumed_tokens": consumed,
                                "supervised_tokens": supervised_tokens,
                            "attempted_consumed_tokens": self.journal.progress().attempted_consumed_tokens,
                            "committed_consumed_tokens": self.counters.committed_consumed_tokens,
                                "forward_work": forward_metrics.forward_work,
                                "backward_work": tape_metrics.backward_work,
                                "gradient_transfer_work": tape_metrics.gradient_transfer_work,
                            }),
                        ).map_err(|_| TrainingError::Logging("microbatch"))?;
                    }
                }
                drop(_backward_reservation);
            }

            if self
                .accumulator
                .as_ref()
                .ok_or(TrainingError::InvalidConfiguration)?
                .total_supervised_tokens()
                == 0
            {
                self.policy.discard_window();
                self.accumulator = Some(WeightedGradientAccumulator::new(
                    self.model.parameters(),
                    max_microbatches,
                )?);
                if self.model.parameters().accounted_bytes() != self.ledger_persistent_baseline {
                    return Err(TrainingError::InvalidConfiguration);
                }
                self.log
                    .write_event(
                        "empty_window",
                        json!({
                            "consumed_tokens": self.pending_consumed,
                            "committed_cursor": self.counters.committed_cursor,
                        }),
                    )
                    .map_err(|_| TrainingError::Logging("empty_window"))?;
                continue;
            }

            let update_work = (914_400_u64 + 74)
                .checked_mul(30)
                .ok_or(TrainingError::ArithmeticOverflow)?;
            if let Err(error) = self.journal.precharge_update(update_work) {
                if let Some(reason) = budget_stop_reason(&error) {
                    return Ok(reason);
                }
                return Err(error);
            }
            if let Err(error) = self.policy.authorize_update(self.model.parameters()) {
                if matches!(
                    error,
                    xynoos_autograd::AutogradError::TrainingPolicyExhausted
                ) {
                    if let Some(reason) = self.safe_stop()? {
                        return Ok(reason);
                    }
                    return Ok(StopReason::CumulativeWorkLimit);
                }
                return Err(error.into());
            }
            let next_committed_consumed = self
                .counters
                .committed_consumed_tokens
                .checked_add(self.pending_consumed)
                .ok_or(TrainingError::ArithmeticOverflow)?;
            let next_committed_supervised = self
                .counters
                .committed_supervised_tokens
                .checked_add(self.pending_supervised)
                .ok_or(TrainingError::ArithmeticOverflow)?;
            let next_metric_sequence = self
                .counters
                .last_metric_sequence
                .checked_add(1)
                .ok_or(TrainingError::ArithmeticOverflow)?;
            let _update_reservation = self.run_budget.reserve_phase(MemoryPhase::Update)?;
            let full_update_start = window_start;
            let normalization_start = Instant::now();
            let accumulator = self
                .accumulator
                .take()
                .ok_or(TrainingError::InvalidConfiguration)?;
            let (gradient_batch, clip_metrics) =
                accumulator.finish(self.model.parameters(), self.config.gradient_clip())?;
            self.timings
                .normalize_clip
                .push(normalization_start.elapsed());
            self.model.accumulate_gradients_with_work(gradient_batch)?;
            let learning_rate = self
                .config
                .schedule()
                .next_rate(self.optimizer.step_count())?;
            let optimizer_start = Instant::now();
            let update_metrics = match self
                .model
                .optimizer_step(&mut self.optimizer, learning_rate)
            {
                Ok(metrics) => metrics,
                Err(error) => {
                    self.model.clear_gradients()?;
                    self.policy.discard_window();
                    return Err(error.into());
                }
            };
            drop(_update_reservation);
            if self.run_budget.charged_bytes() != self.run_budget.persistent_baseline_bytes() {
                return Err(TrainingError::InvalidConfiguration);
            }
            self.timings
                .optimizer_commit
                .push(optimizer_start.elapsed());
            self.timings.full_update.push(full_update_start.elapsed());
            self.counters.completed_updates = self.optimizer.step_count();
            self.counters.committed_cursor = self.source.cursor();
            self.counters.committed_consumed_tokens = next_committed_consumed;
            self.counters.committed_supervised_tokens = next_committed_supervised;
            self.pending_consumed = 0;
            self.pending_supervised = 0;
            self.counters.last_metric_sequence = next_metric_sequence;
            if let Err(error) = self.policy.commit_update() {
                return Err(error.into());
            }
            self.last_loss = if window.loss_supervised == 0 {
                None
            } else {
                Some(window.loss_weighted_sum / window.loss_supervised as f64)
            };
            self.last_clip = Some(clip_metrics);
            self.last_update_norm = Some(update_metrics.parameter_update_norm);
            self.accumulator = Some(WeightedGradientAccumulator::new(
                self.model.parameters(),
                max_microbatches,
            )?);
            if self.model.parameters().accounted_bytes() != self.ledger_persistent_baseline {
                return Err(TrainingError::InvalidConfiguration);
            }
            self.log.write_event(
                "optimizer_update",
                json!({
                    "completed_updates": self.counters.completed_updates,
                    "attempted_consumed_tokens": self.journal.progress().attempted_consumed_tokens,
                    "attempted_supervised_tokens": self.journal.progress().attempted_supervised_tokens,
                    "cumulative_work": self.journal.progress().cumulative_work,
                    "learning_rate": learning_rate,
                    "loss": self.last_loss,
                    "supervised_tokens": self.counters.committed_supervised_tokens,
                    "gradient_norm_before_clip": clip_metrics.pre_clip_norm,
                    "gradient_norm_after_clip": clip_metrics.post_clip_norm,
                    "gradient_clipped": clip_metrics.clipped,
                    "parameter_update_norm": update_metrics.parameter_update_norm,
                    "window_microbatches": window.microbatches,
                }),
            )
            .map_err(|_| TrainingError::Logging("optimizer_update"))?;

            if self
                .counters
                .completed_updates
                .is_multiple_of(self.config.limits().checkpoint_every_updates())
                && let Err(error) = self.write_checkpoint(false)
            {
                if let Some(reason) = budget_stop_reason(&error) {
                    return Ok(reason);
                }
                return Err(error);
            }
            if let Some(source) = validation.as_deref_mut()
                && self
                    .counters
                    .completed_updates
                    .is_multiple_of(self.config.limits().validation_every_updates())
                && let Err(error) = self.validate_once(
                    source,
                    self.counters.completed_updates >= self.config.schedule().total_updates(),
                )
            {
                if let Some(reason) = budget_stop_reason(&error) {
                    return Ok(reason);
                }
                if matches!(
                    error,
                    TrainingError::Autograd(
                        xynoos_autograd::AutogradError::TrainingPolicyExhausted
                    )
                ) {
                    return Ok(StopReason::CumulativeWorkLimit);
                }
                return Err(error);
            }
            if self.counters.completed_updates >= self.config.schedule().total_updates() {
                return Ok(StopReason::ScheduleComplete);
            }
        }
    }

    fn safe_stop(&self) -> Result<Option<StopReason>> {
        if let Some(reason) = runtime_stop_reason(
            &self.stop,
            self.attempt_started,
            self.attempt_base_runtime_ns,
            self.config.limits().max_attempt_runtime(),
            self.config.limits().max_runtime(),
            self.journal.progress().active_runtime_ns,
        )? {
            return Ok(Some(reason));
        }
        let progress = self.journal.progress();
        if progress.attempted_consumed_tokens >= self.config.limits().consumed_tokens() {
            return Ok(Some(StopReason::ConsumedTokenLimit));
        }
        if progress.attempted_supervised_tokens >= self.config.limits().supervised_tokens() {
            return Ok(Some(StopReason::SupervisedTokenLimit));
        }
        if progress.cumulative_work >= self.config.limits().cumulative_work() {
            return Ok(Some(StopReason::CumulativeWorkLimit));
        }
        if progress.attempted_updates >= self.config.limits().max_updates() {
            return Ok(Some(StopReason::UpdateLimit));
        }
        if self.optimizer.step_count() >= self.config.schedule().total_updates() {
            return Ok(Some(StopReason::ScheduleComplete));
        }
        Ok(None)
    }

    fn validate_once(
        &mut self,
        validation: &mut dyn BatchSource,
        final_validation: bool,
    ) -> Result<()> {
        if final_validation {
            self.final_validation_attempted = true;
            if self.checkpoint_optimizer_step != self.optimizer.step_count() {
                self.write_checkpoint(false)?;
            }
            k_pause_at("after-final-checkpoint-before-validation");
        }
        if validation.split() != xynoos_data::Split::Validation
            || validation.order_identity() != self.identity.validation_order_identity()
        {
            return Err(TrainingError::InvalidIdentity);
        }
        validate_data_source_memory(validation, self.config)?;
        if let Some(reason) = runtime_stop_reason(
            &self.stop,
            self.attempt_started,
            self.attempt_base_runtime_ns,
            self.config.limits().max_attempt_runtime(),
            self.config.limits().max_runtime(),
            self.journal.progress().active_runtime_ns,
        )? {
            return Err(runtime_stop_error(reason));
        }
        validation.seek_to(0)?;
        let _reservation = self.run_budget.reserve_phase(MemoryPhase::Validation)?;
        let start = Instant::now();
        let model = &self.model;
        let parameters = model.parameters();
        let identity = &self.identity;
        let limits = self.config.validation_limits();
        let mut interrupted_during_validation = false;
        let report = crate::evaluation::evaluate_batches_with_charge(
            model,
            identity,
            crate::EvaluationStage::PeriodicValidation,
            validation,
            limits,
            |charge| {
                if let Some(reason) = runtime_stop_reason(
                    &self.stop,
                    self.attempt_started,
                    self.attempt_base_runtime_ns,
                    self.config.limits().max_attempt_runtime(),
                    self.config.limits().max_runtime(),
                    self.journal.progress().active_runtime_ns,
                )? {
                    return Err(runtime_stop_error(reason));
                }
                let work = match charge {
                    crate::evaluation::EvaluationCharge::BatchRead => 32,
                    crate::evaluation::EvaluationCharge::ForwardPass => {
                        ResourceLimits::MAX_WORK as u64
                    }
                };
                self.journal.precharge_auxiliary_work(work)?;
                self.policy.charge_auxiliary_work(parameters, work)?;
                if final_validation
                    && !interrupted_during_validation
                    && matches!(charge, crate::evaluation::EvaluationCharge::ForwardPass)
                {
                    interrupted_during_validation = true;
                    k_pause_at("during-final-validation");
                }
                // Durable reservation may itself cross a runtime deadline.
                // Leave the work charged, but do not start the associated
                // read or forward operation after that deadline.
                if let Some(reason) = runtime_stop_reason(
                    &self.stop,
                    self.attempt_started,
                    self.attempt_base_runtime_ns,
                    self.config.limits().max_attempt_runtime(),
                    self.config.limits().max_runtime(),
                    self.journal.progress().active_runtime_ns,
                )? {
                    return Err(runtime_stop_error(reason));
                }
                Ok(())
            },
        )?;
        if let Some(reason) = runtime_stop_reason(
            &self.stop,
            self.attempt_started,
            self.attempt_base_runtime_ns,
            self.config.limits().max_attempt_runtime(),
            self.config.limits().max_runtime(),
            self.journal.progress().active_runtime_ns,
        )? {
            return Err(runtime_stop_error(reason));
        }
        self.timings.validation.push(start.elapsed());
        let validation_supervised_tokens_after = self
            .counters
            .validation_supervised_tokens
            .checked_add(report.supervised_tokens)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        let mut event = json!({
            "loss": report.mean_loss,
            "perplexity": report.perplexity,
            "perplexity_overflow": report.perplexity_overflow,
            "batch_count": report.batch_count,
            "coverage_complete": report.coverage_complete,
            "consumed_tokens": report.consumed_tokens,
            "supervised_tokens": report.supervised_tokens,
            "validation_supervised_tokens": validation_supervised_tokens_after,
            "forward_work": report.total_forward_work,
            "evaluation_config_sha256": report.evaluation_config_sha256,
            "test_access": report.test_access,
        });
        if final_validation {
            event["final_validation"] = json!(true);
            event["optimizer_step"] = json!(self.optimizer.step_count());
            event["checkpoint_sequence"] = json!(self.counters.checkpoint_sequence);
            event["checkpoint_sha256"] = json!(hex(&self.checkpoint_sha256));
            event["parameter_sha256"] = json!(hex(&self.parameter_sha256));
            self.charge_auxiliary_work(FINAL_VALIDATION_STATE_IO_WORK)?;
            let state = build_final_validation_state(
                &self.identity,
                self.config,
                &self.experiment_id,
                &event,
                self.counters.validation_supervised_tokens,
                validation_supervised_tokens_after,
                self.optimizer.step_count(),
                self.counters.checkpoint_sequence,
                self.checkpoint_sha256,
                self.parameter_sha256,
                self.journal.progress(),
            )?;
            write_json_atomic(&self.root, &self.root.join(FINAL_VALIDATION_FILE), &state)?;
            self.final_validation = Some(state);
            self.counters.validation_supervised_tokens = validation_supervised_tokens_after;
            k_pause_at("after-final-validation-state-before-event");
        } else {
            self.counters.validation_supervised_tokens = validation_supervised_tokens_after;
        }
        self.log
            .write_event("validation", event)
            .map_err(|_| TrainingError::Logging("validation"))?;
        Ok(())
    }

    fn ensure_final_validation_event(&mut self, state: &Value) -> Result<()> {
        self.log.flush()?;
        let (records, bytes) =
            read_metrics_log(&self.root.join("metrics.jsonl"), &self.experiment_id)?;
        if bytes != 0 {
            self.charge_auxiliary_work(
                u64::try_from(bytes).map_err(|_| TrainingError::ArithmeticOverflow)?,
            )?;
        }
        let matching = matching_final_validation_events(&records, state)?;
        match matching {
            0 => {
                let event = state
                    .get("event")
                    .cloned()
                    .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
                self.charge_auxiliary_work(FINAL_VALIDATION_STATE_IO_WORK)?;
                self.log
                    .write_event("validation", event)
                    .map_err(|_| TrainingError::Logging("validation_recovery"))?;
            }
            1 => {}
            _ => {
                return Err(TrainingError::Checkpoint(
                    "duplicate_final_validation_event",
                ));
            }
        }
        Ok(())
    }

    fn final_validation_report_binding(&self) -> Value {
        let Some(state) = self.final_validation.as_ref() else {
            return Value::Null;
        };
        json!({
            "state_sha256": state["state_sha256"],
            "checkpoint_sha256": state["checkpoint_sha256"],
            "parameter_sha256": state["parameter_sha256"],
            "optimizer_step": state["optimizer_step"],
            "checkpoint_sequence": state["checkpoint_sequence"],
            "validation_supervised_tokens": state["validation_supervised_tokens_after"],
        })
    }

    fn discard_pending(&mut self) -> Result<()> {
        let discarded = self
            .journal
            .progress()
            .attempted_consumed_tokens
            .checked_sub(self.counters.committed_consumed_tokens)
            .ok_or(TrainingError::Checkpoint(
                "committed_tokens_exceed_attempts",
            ))?;
        self.counters.discarded_consumed_tokens = discarded;
        self.model.clear_gradients()?;
        self.policy.discard_window();
        self.accumulator = None;
        self.pending_consumed = 0;
        self.pending_supervised = 0;
        self.source.seek_to(self.counters.committed_cursor)?;
        Ok(())
    }

    fn write_checkpoint(&mut self, final_checkpoint_reserved: bool) -> Result<()> {
        if !final_checkpoint_reserved {
            self.charge_auxiliary_work(CHECKPOINT_IO_WORK)?;
        }
        self.write_checkpoint_inner()
    }

    fn write_checkpoint_inner(&mut self) -> Result<()> {
        let active = self.journal.sync_runtime()?;
        let progress = self.journal.progress();
        self.counters.attempted_consumed_tokens = progress.attempted_consumed_tokens;
        self.counters.attempted_supervised_tokens = progress.attempted_supervised_tokens;
        self.counters.cumulative_work = progress.cumulative_work;
        self.counters.cumulative_runtime_ns = active;
        self.counters.attempted_updates = progress.attempted_updates;
        self.counters.checkpoint_sequence = self.journal.next_checkpoint_sequence()?;
        let snapshot = CheckpointSnapshot::new(
            &self.identity,
            self.config,
            &self.model,
            &self.optimizer,
            self.counters,
            self.tail_policy,
        )?;
        let _reservation = self
            .run_budget
            .reserve_phase(MemoryPhase::CheckpointWrite)?;
        let start = Instant::now();
        let publication = CheckpointCodec::write_atomic(&self.root, &snapshot)?;
        self.checkpoint_sha256 = publication.sha256;
        self.parameter_sha256 = parameter_identity_sha256(&self.model)?;
        self.checkpoint_optimizer_step = self.optimizer.step_count();
        self.timings.checkpoint_write.push(start.elapsed());
        self.log
            .write_event(
                "checkpoint",
                json!({
                    "path": publication.path,
                    "bytes": publication.bytes,
                    "sha256": hex(&publication.sha256),
                    "durable": publication.durable,
                    "sequence": self.counters.checkpoint_sequence,
                }),
            )
            .map_err(|_| TrainingError::Logging("checkpoint"))?;
        Ok(())
    }

    fn charge_auxiliary_work(&mut self, work: u64) -> Result<()> {
        self.journal.precharge_auxiliary_work(work)?;
        self.policy
            .charge_auxiliary_work(self.model.parameters(), work)?;
        Ok(())
    }

    fn build_report(&self, reason: StopReason, attempt_runtime_ns: u64) -> TrainingReport {
        let active = self.counters.cumulative_runtime_ns as f64 / 1_000_000_000.0;
        TrainingReport {
            experiment_id: self.experiment_id.clone(),
            stop_reason: reason,
            counters: self.counters,
            attempt_runtime_ns,
            process_attempts: self.journal.progress().process_attempts,
            last_loss: self.last_loss,
            last_pre_clip_norm: self.last_clip.map(|m| m.pre_clip_norm),
            last_post_clip_norm: self.last_clip.map(|m| m.post_clip_norm),
            last_update_norm: self.last_update_norm,
            supervised_tokens_per_second: if active == 0.0 {
                0.0
            } else {
                self.counters.committed_supervised_tokens as f64 / active
            },
            owned_memory_peak_bytes: self.run_budget.peak_charged_bytes(),
            charged_owned_current_bytes: self.run_budget.charged_bytes(),
            autograd_ledger_peak_bytes: self.model.parameters().peak_accounted_bytes(),
            autograd_ledger_current_bytes: self.model.parameters().accounted_bytes(),
            process_vm_hwm_bytes: process_vm_hwm_bytes(),
            timings: self.timings.json(),
        }
    }
}

fn runtime_stop_reason(
    stop: &StopToken,
    attempt_started: Option<Instant>,
    attempt_base_runtime_ns: u64,
    max_attempt_runtime: Duration,
    max_runtime: Duration,
    journal_active_runtime_ns: u64,
) -> Result<Option<StopReason>> {
    if stop.is_requested()? {
        return Ok(Some(StopReason::Requested));
    }
    let elapsed = attempt_started.map_or(Duration::ZERO, |started| started.elapsed());
    if elapsed >= max_attempt_runtime {
        return Ok(Some(StopReason::AttemptRuntimeLimit));
    }
    let active = (attempt_base_runtime_ns as u128 + elapsed.as_nanos())
        .max(journal_active_runtime_ns as u128);
    if active >= max_runtime.as_nanos() {
        return Ok(Some(StopReason::LineageRuntimeLimit));
    }
    Ok(None)
}

fn completion_runtime_stop_reason(
    attempt_runtime_ns: u64,
    attempt_base_runtime_ns: u64,
    max_attempt_runtime: Duration,
    max_runtime: Duration,
) -> Option<StopReason> {
    if attempt_runtime_ns as u128 >= max_attempt_runtime.as_nanos() {
        return Some(StopReason::AttemptRuntimeLimit);
    }
    if attempt_base_runtime_ns as u128 + attempt_runtime_ns as u128 >= max_runtime.as_nanos() {
        return Some(StopReason::LineageRuntimeLimit);
    }
    None
}

fn runtime_stop_error(reason: StopReason) -> TrainingError {
    match reason {
        StopReason::Requested => TrainingError::BudgetExhausted("stop_requested"),
        StopReason::AttemptRuntimeLimit => TrainingError::BudgetExhausted("attempt_runtime"),
        StopReason::LineageRuntimeLimit => TrainingError::BudgetExhausted("lineage_runtime"),
        _ => TrainingError::InvalidConfiguration,
    }
}

fn count_batch(batch: &Batch) -> Result<(u64, u64)> {
    if batch.shape() != [1, 32] {
        return Err(TrainingError::InvalidConfiguration);
    }
    let positions = batch.input().len();
    if batch.target().len() != positions
        || batch
            .valid_mask()
            .is_some_and(|mask| mask.len() != positions)
        || batch
            .loss_mask()
            .is_some_and(|mask| mask.len() != positions)
    {
        return Err(TrainingError::InvalidConfiguration);
    }
    let mut consumed = 0_u64;
    let mut supervised = 0_u64;
    for index in 0..positions {
        let valid = batch.valid_mask().is_none_or(|mask| mask[index] == 1);
        let loss = batch.loss_mask().is_none_or(|mask| mask[index] == 1);
        if batch.valid_mask().is_some_and(|mask| mask[index] > 1)
            || batch.loss_mask().is_some_and(|mask| mask[index] > 1)
            || loss && !valid
        {
            return Err(TrainingError::InvalidConfiguration);
        }
        consumed += u64::from(valid);
        supervised += u64::from(loss);
    }
    Ok((consumed, supervised))
}

fn validate_data_memory(
    source: &dyn BatchSource,
    tokenizer: &Tokenizer,
    config: TrainingConfig,
) -> Result<()> {
    let tokenizer_bytes = tokenizer
        .retained_bytes()
        .map_err(|_| TrainingError::InvalidIdentity)?;
    if tokenizer_bytes > config.memory().tokenizer_buffer_bytes() {
        return Err(TrainingError::ResourceLimit {
            requested: tokenizer_bytes,
            limit: config.memory().tokenizer_buffer_bytes(),
        });
    }
    validate_data_source_memory(source, config)
}

fn validate_data_source_memory(source: &dyn BatchSource, config: TrainingConfig) -> Result<()> {
    let plan = config.memory();
    let limit = plan
        .dataset_metadata_bytes()
        .checked_add(plan.dataset_buffer_bytes())
        .and_then(|bytes| bytes.checked_add(plan.reader_buffer_bytes()))
        .ok_or(TrainingError::ArithmeticOverflow)?;
    let requested = source.reserved_memory_bytes()?;
    if requested > limit {
        return Err(TrainingError::ResourceLimit { requested, limit });
    }
    Ok(())
}

fn counter_json(c: CheckpointCounters) -> Value {
    json!({
        "committed_cursor": c.committed_cursor,
        "committed_consumed_tokens": c.committed_consumed_tokens,
        "committed_supervised_tokens": c.committed_supervised_tokens,
        "validation_supervised_tokens": c.validation_supervised_tokens,
        "attempted_consumed_tokens": c.attempted_consumed_tokens,
        "attempted_supervised_tokens": c.attempted_supervised_tokens,
        "discarded_consumed_tokens": c.discarded_consumed_tokens,
        "cumulative_work": c.cumulative_work,
        "cumulative_runtime_ns": c.cumulative_runtime_ns,
        "completed_updates": c.completed_updates,
        "attempted_updates": c.attempted_updates,
        "last_metric_sequence": c.last_metric_sequence,
        "checkpoint_sequence": c.checkpoint_sequence,
    })
}

fn budget_stop_reason(error: &TrainingError) -> Option<StopReason> {
    match error {
        TrainingError::BudgetExhausted("stop_requested") => Some(StopReason::Requested),
        TrainingError::BudgetExhausted("attempt_runtime") => Some(StopReason::AttemptRuntimeLimit),
        TrainingError::BudgetExhausted("lineage_runtime") => Some(StopReason::LineageRuntimeLimit),
        TrainingError::BudgetExhausted("consumed_tokens") => Some(StopReason::ConsumedTokenLimit),
        TrainingError::BudgetExhausted("supervised_tokens") => {
            Some(StopReason::SupervisedTokenLimit)
        }
        TrainingError::BudgetExhausted("cumulative_work") => Some(StopReason::CumulativeWorkLimit),
        TrainingError::BudgetExhausted("optimizer_updates") => Some(StopReason::UpdateLimit),
        _ => None,
    }
}

fn is_numerical_failure(error: &TrainingError) -> bool {
    use xynoos_autograd::AutogradError as A;
    let numerical = |error: &A| {
        matches!(
            error,
            A::NonFinite { .. }
                | A::InvalidOptimizerState
                | A::InvalidBiasPower
                | A::InvalidSecondMoment { .. }
        )
    };
    match error {
        TrainingError::Autograd(error) => numerical(error),
        TrainingError::Transformer(xynoos_transformer::Error::Autograd(error)) => numerical(error),
        _ => false,
    }
}

fn open_append_file(path: &Path) -> Result<File> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
        Ok(_) => return Err(TrainingError::InvalidConfiguration),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
        .map_err(Into::into)
}

fn cleanup_temporary_artifacts(root: &Path) -> Result<()> {
    let mut scanned = 0_usize;
    for entry in fs::read_dir(root)? {
        scanned = scanned
            .checked_add(1)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        if scanned > 4096 {
            return Err(TrainingError::ResourceLimit {
                requested: scanned,
                limit: 4096,
            });
        }
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if ![
            ".xyckpt-",
            ".run-journal-",
            ".handoff-",
            ".final-report.json-",
            ".final-validation.json-",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        {
            continue;
        }
        let metadata = fs::symlink_metadata(entry.path())?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(TrainingError::InvalidConfiguration);
        }
        fs::remove_file(entry.path())?;
    }
    Ok(())
}

fn parameter_identity_sha256(model: &Transformer) -> Result<[u8; 32]> {
    let mut digest = Sha256::new();
    for (_, id) in model.inventory() {
        for value in model.parameters().value(id)?.data() {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    Ok(digest.finalize().into())
}

fn final_validation_path(root: &Path) -> PathBuf {
    root.join(FINAL_VALIDATION_FILE)
}

#[allow(clippy::too_many_arguments)]
fn build_final_validation_state(
    identity: &RunIdentity,
    config: TrainingConfig,
    experiment_id: &str,
    event: &Value,
    validation_supervised_tokens_before: u64,
    validation_supervised_tokens_after: u64,
    optimizer_step: u64,
    checkpoint_sequence: u64,
    checkpoint_sha256: [u8; 32],
    parameter_sha256: [u8; 32],
    progress: crate::JournalProgress,
) -> Result<Value> {
    let mut state = json!({
        "schema_version": 1,
        "status": "complete",
        "experiment_id": experiment_id,
        "repository_id": identity.source_repository_id(),
        "source_sha": identity.source_revision(),
        "config_sha256": hex(&config.digest(identity)),
        "dataset_id": identity.dataset_id(),
        "dataset_sha256": hex(&identity.dataset_manifest_sha256()),
        "tokenizer_sha256": hex(&identity.tokenizer_sha256()),
        "optimizer_step": optimizer_step,
        "checkpoint_sequence": checkpoint_sequence,
        "checkpoint_sha256": hex(&checkpoint_sha256),
        "parameter_sha256": hex(&parameter_sha256),
        "validation_supervised_tokens_before": validation_supervised_tokens_before,
        "validation_supervised_tokens_after": validation_supervised_tokens_after,
        "cumulative_work": progress.cumulative_work,
        "active_runtime_ns": progress.active_runtime_ns,
        "event": event,
    });
    let payload = serde_json::to_vec(&state).map_err(|_| TrainingError::AllocationFailed)?;
    let state_digest: [u8; 32] = Sha256::digest(&payload).into();
    state["state_sha256"] = json!(hex(&state_digest));
    Ok(state)
}

#[allow(clippy::too_many_arguments)]
fn read_final_validation_state(
    root: &Path,
    identity: &RunIdentity,
    config: TrainingConfig,
    experiment_id: &str,
    current_checkpoint_sha256: [u8; 32],
    current_parameter_sha256: [u8; 32],
    current_optimizer_step: u64,
    current_checkpoint_sequence: u64,
    progress: crate::JournalProgress,
) -> Result<(Option<Value>, usize)> {
    let path = final_validation_path(root);
    let bytes = match read_bounded_regular_file(&path, 64 * 1024)? {
        Some(bytes) => bytes,
        None => return Ok((None, 0)),
    };
    let state: Value = serde_json::from_slice(&bytes)
        .map_err(|_| TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let stored_digest = state["state_sha256"]
        .as_str()
        .map(str::to_owned)
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let serialized = bytes
        .strip_suffix(b"\n")
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let digest_field = format!("\"state_sha256\":\"{stored_digest}\",");
    let digest_field = digest_field.as_bytes();
    let digest_positions = serialized
        .windows(digest_field.len())
        .enumerate()
        .filter_map(|(index, part)| (part == digest_field).then_some(index))
        .collect::<Vec<_>>();
    if digest_positions.len() != 1 {
        return Err(TrainingError::Checkpoint("invalid_final_validation_state"));
    }
    let digest_position = digest_positions[0];
    let mut canonical = Vec::new();
    canonical
        .try_reserve_exact(serialized.len() - digest_field.len())
        .map_err(|_| TrainingError::AllocationFailed)?;
    canonical.extend_from_slice(&serialized[..digest_position]);
    canonical.extend_from_slice(&serialized[digest_position + digest_field.len()..]);
    if stored_digest != hex(&Sha256::digest(&canonical)) {
        return Err(TrainingError::Checkpoint("final_validation_state_checksum"));
    }

    let config_digest = hex(&config.digest(identity));
    let dataset_digest = hex(&identity.dataset_manifest_sha256());
    let tokenizer_digest = hex(&identity.tokenizer_sha256());
    let state_step = state["optimizer_step"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let state_sequence = state["checkpoint_sequence"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let state_checkpoint_digest = state["checkpoint_sha256"]
        .as_str()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let state_parameter_digest = state["parameter_sha256"]
        .as_str()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let event = state["event"]
        .as_object()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let before = state["validation_supervised_tokens_before"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let after = state["validation_supervised_tokens_after"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let event_supervised = state["event"]["supervised_tokens"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let state_work = state["cumulative_work"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let state_runtime = state["active_runtime_ns"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let loss = state["event"]["loss"]
        .as_f64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let batch_count = state["event"]["batch_count"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let forward_work = state["event"]["forward_work"]
        .as_u64()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let evaluation_digest = state["event"]["evaluation_config_sha256"]
        .as_str()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let checkpoint_hex = hex(&current_checkpoint_sha256);
    let parameter_hex = hex(&current_parameter_sha256);
    if state["schema_version"].as_u64() != Some(1)
        || state["status"].as_str() != Some("complete")
        || state["experiment_id"].as_str() != Some(experiment_id)
        || state["repository_id"].as_str() != Some(identity.source_repository_id())
        || state["source_sha"].as_str() != Some(identity.source_revision())
        || state["config_sha256"].as_str() != Some(config_digest.as_str())
        || state["dataset_id"].as_str() != Some(identity.dataset_id())
        || state["dataset_sha256"].as_str() != Some(dataset_digest.as_str())
        || state["tokenizer_sha256"].as_str() != Some(tokenizer_digest.as_str())
        || state_step != current_optimizer_step
        || state_sequence == 0
        || state_sequence > current_checkpoint_sequence
        || !is_sha256_hex(state_checkpoint_digest)
        || !is_sha256_hex(state_parameter_digest)
        || state_parameter_digest != parameter_hex
        || (state_checkpoint_digest == checkpoint_hex
            && state_sequence != current_checkpoint_sequence)
        || (state_checkpoint_digest != checkpoint_hex
            && state_sequence >= current_checkpoint_sequence)
        || after < before
        || after.checked_sub(before) != Some(event_supervised)
        || after == 0
        || state_work > progress.cumulative_work
        || state_runtime
            > progress
                .active_runtime_ns
                .saturating_add(progress.reserved_runtime_ns)
        || !loss.is_finite()
        || batch_count == 0
        || forward_work == 0
        || !is_sha256_hex(evaluation_digest)
        || !event
            .get("final_validation")
            .is_some_and(|value| value == true)
        || event.get("optimizer_step").and_then(Value::as_u64) != Some(state_step)
        || event.get("checkpoint_sequence").and_then(Value::as_u64) != Some(state_sequence)
        || event.get("checkpoint_sha256").and_then(Value::as_str) != Some(state_checkpoint_digest)
        || event.get("parameter_sha256").and_then(Value::as_str) != Some(state_parameter_digest)
        || event
            .get("validation_supervised_tokens")
            .and_then(Value::as_u64)
            != Some(after)
        || event.get("coverage_complete").and_then(Value::as_bool) != Some(true)
        || event.get("test_access").and_then(Value::as_bool) != Some(false)
    {
        return Err(TrainingError::Checkpoint("final_validation_state_identity"));
    }
    Ok((Some(state), bytes.len()))
}

fn read_metrics_log(path: &Path, experiment_id: &str) -> Result<(Vec<Value>, usize)> {
    let Some(bytes) = read_bounded_regular_file(path, METRICS_LOG_BYTES_LIMIT)? else {
        return Ok((Vec::new(), 0));
    };
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        return Err(TrainingError::Checkpoint("truncated_metrics_log"));
    }
    let mut records = Vec::new();
    for line in bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let record: Value = serde_json::from_slice(line)
            .map_err(|_| TrainingError::Checkpoint("invalid_metrics_log"))?;
        if record["schema_version"].as_u64() != Some(1)
            || record["experiment_id"].as_str() != Some(experiment_id)
            || !record.is_object()
        {
            return Err(TrainingError::Checkpoint("metrics_log_identity"));
        }
        records.push(record);
    }
    Ok((records, bytes.len()))
}

fn validate_final_validation_metrics(records: &[Value], state: Option<&Value>) -> Result<()> {
    let Some(state) = state else {
        if records.iter().any(|record| {
            record["final_validation"] == true
                || (record["type"] == "validation"
                    && record
                        .get("optimizer_step")
                        .and_then(Value::as_u64)
                        .is_some()
                    && record
                        .get("checkpoint_sha256")
                        .and_then(Value::as_str)
                        .is_some())
        }) {
            return Err(TrainingError::Checkpoint("final_validation_state_missing"));
        }
        return Ok(());
    };
    let _ = matching_final_validation_events(records, state)?;
    Ok(())
}

fn matching_final_validation_events(records: &[Value], state: &Value) -> Result<usize> {
    let event = state["event"]
        .as_object()
        .ok_or(TrainingError::Checkpoint("invalid_final_validation_state"))?;
    let mut matching = 0;
    for record in records
        .iter()
        .filter(|record| record["type"] == "validation")
    {
        if record["final_validation"] == true {
            matching += 1;
            if record["experiment_id"] != state["experiment_id"]
                || record["source_sha"] != state["source_sha"]
                || record["config_sha256"] != state["config_sha256"]
                || record["dataset_id"] != state["dataset_id"]
                || record["dataset_sha256"] != state["dataset_sha256"]
                || record["tokenizer_sha256"] != state["tokenizer_sha256"]
                || event
                    .iter()
                    .any(|(key, value)| record.get(key) != Some(value))
            {
                return Err(TrainingError::Checkpoint("final_validation_event_identity"));
            }
        } else if record.get("optimizer_step").and_then(Value::as_u64)
            == state["optimizer_step"].as_u64()
        {
            return Err(TrainingError::Checkpoint("final_validation_event_identity"));
        }
    }
    if matching > 1 {
        return Err(TrainingError::Checkpoint(
            "duplicate_final_validation_event",
        ));
    }
    Ok(matching)
}

fn read_bounded_regular_file(path: &Path, maximum: usize) -> Result<Option<Vec<u8>>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > maximum as u64 {
        return Err(TrainingError::Checkpoint("invalid_finalization_file"));
    }
    let bytes = fs::read(path)?;
    if bytes.len() > maximum || bytes.len() as u64 != metadata.len() {
        return Err(TrainingError::Checkpoint("invalid_finalization_file"));
    }
    Ok(Some(bytes))
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn write_json_atomic(root: &Path, path: &Path, value: &Value) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
        Ok(_) => return Err(TrainingError::InvalidConfiguration),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = path
        .file_name()
        .ok_or(TrainingError::InvalidConfiguration)?;
    let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp = root.join(format!(
        ".{}-{}-{serial}.tmp",
        name.to_string_lossy(),
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    let result = (|| {
        serde_json::to_writer(&mut file, value).map_err(|_| TrainingError::AllocationFailed)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::rename(&temp, path)?;
        File::open(root)?
            .sync_all()
            .map_err(|_| TrainingError::PublicationDurabilityUncertain)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinearWarmupDecay, RunLimits, TrainingMemoryPlan, VecBatchSource};
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::PermissionsExt;
    use std::{
        io,
        os::unix::net::{UnixListener, UnixStream},
        process::{Child, Command, ExitStatus, Stdio},
    };
    use xynoos_autograd::{AdamWConfig, ResourceLimits};
    use xynoos_data::{
        Batch, BatchConfig, Dataset, DatasetLimits, ManifestValidator, Split, StreamConfig, Tail,
    };
    use xynoos_tokenizer::{Boundaries, SpecialToken, TokenizerArtifact, TokenizerLimits};

    const DESIGN_HEAD: &str = "26777fa95383600c003ff094216d3d1c310b051c";
    const FIXTURE: &str = include_str!("../tests/fixtures/objective_a.json");

    fn root(label: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "xytrainer-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    fn wait_child_bounded(child: &mut Child, label: &str) -> ExitStatus {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                return status;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("bounded subprocess timed out: {label}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn k_gate_child(
        exe: &Path,
        test_name: &str,
        root: &Path,
        child_mode: &str,
        boundary: &str,
    ) -> (Child, UnixStream) {
        let socket_path = root.join("k-gate.sock");
        match fs::symlink_metadata(&socket_path) {
            Ok(_) => fs::remove_file(&socket_path).unwrap(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => panic!("cannot inspect K boundary socket: {error}"),
        }
        let listener = UnixListener::bind(&socket_path).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut child = Command::new(exe)
            .arg("--exact")
            .arg(test_name)
            .env("XYNOOS_K_CHILD_MODE", child_mode)
            .env("XYNOOS_K_CHILD_ROOT", root)
            .env("XYNOOS_K_INTERRUPT_AT", boundary)
            .env("XYNOOS_K_GATE_SOCKET", &socket_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let (mut stream, _) = loop {
            match listener.accept() {
                Ok(connection) => break connection,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if let Some(status) = child.try_wait().unwrap() {
                        panic!("K child exited before {boundary}: {status}");
                    }
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        panic!("K child did not reach synchronized boundary {boundary}");
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("K boundary listener failed: {error}"),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reached = vec![0_u8; boundary.len()];
        std::io::Read::read_exact(&mut stream, &mut reached).unwrap();
        assert_eq!(reached, boundary.as_bytes());
        (child, stream)
    }

    fn k_release_child(child: &mut Child, gate: &mut UnixStream, boundary: &str) -> ExitStatus {
        std::io::Write::write_all(gate, b"x").unwrap();
        std::io::Write::flush(gate).unwrap();
        let status = wait_child_bounded(child, boundary);
        assert_eq!(status.code(), Some(86), "child did not exit at {boundary}");
        status
    }

    fn digest(value: &str) -> [u8; 32] {
        value
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }

    fn fixture() -> Value {
        serde_json::from_str(FIXTURE).unwrap()
    }

    fn tokenizer() -> Tokenizer {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../xynoos-data/tests/fixtures/task004.json"
        ))
        .unwrap();
        TokenizerArtifact::read(
            fixture["artifact"].as_str().unwrap().as_bytes(),
            TokenizerLimits::MAX,
        )
        .unwrap()
    }

    fn identity(tokenizer: &Tokenizer, fixture: &Value) -> RunIdentity {
        let manifest: [u8; 32] = Sha256::digest(FIXTURE.as_bytes()).into();
        let splits = &fixture["split_sha256"];
        RunIdentity::new(
            DESIGN_HEAD.to_owned(),
            true,
            fixture["fixture_id"].as_str().unwrap().to_owned(),
            manifest,
            digest(splits["train"].as_str().unwrap()),
            digest(splits["validation"].as_str().unwrap()),
            digest(splits["test"].as_str().unwrap()),
            "task006-objective-a-v1".to_owned(),
            tokenizer.algorithm().to_owned(),
            digest(fixture["tokenizer_artifact_sha256"].as_str().unwrap()),
            292,
            digest(fixture["data_order_identity_sha256"].as_str().unwrap()),
            digest(
                fixture["validation_order_identity_sha256"]
                    .as_str()
                    .unwrap(),
            ),
        )
    }

    fn config(fixture: &Value, microbatches: usize, total_updates: u64) -> TrainingConfig {
        let limits = RunLimits::new(
            microbatches,
            total_updates,
            4096,
            4096,
            2_000_000_000,
            ResourceLimits::MAX_BYTES,
            Duration::from_secs(600),
            Duration::from_secs(300),
            1,
            1,
        )
        .unwrap();
        TrainingConfig::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.01).unwrap(),
            LinearWarmupDecay::new(
                total_updates,
                0,
                fixture["fixed_integration_peak_rate"].as_f64().unwrap() as f32,
                fixture["fixed_integration_final_rate"].as_f64().unwrap() as f32,
            )
            .unwrap(),
            limits,
            TrainingMemoryPlan::candidate(4 * 1024 * 1024, ResourceLimits::MAX_BYTES).unwrap(),
            ResourceLimits::default(),
            Some(1.0),
            fixture["model_seed"].as_u64().unwrap(),
        )
        .unwrap()
    }

    fn k_config(fixture: &Value, total_updates: u64, cumulative_work: u64) -> TrainingConfig {
        // TASK 006-K deliberately starts a lock-holder recovery process and
        // then a separate completing recovery process. The Objective A v4
        // pilot remains explicitly bounded to two processes in its config.
        let limits = RunLimits::new(
            1,
            total_updates,
            4096,
            4096,
            cumulative_work,
            ResourceLimits::MAX_BYTES,
            Duration::from_secs(3600),
            Duration::from_secs(120),
            1,
            1,
        )
        .unwrap()
        .with_max_process_attempts(4)
        .unwrap();
        TrainingConfig::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.01).unwrap(),
            LinearWarmupDecay::new(
                total_updates,
                0,
                fixture["fixed_integration_peak_rate"].as_f64().unwrap() as f32,
                fixture["fixed_integration_final_rate"].as_f64().unwrap() as f32,
            )
            .unwrap(),
            limits,
            TrainingMemoryPlan::candidate(4 * 1024 * 1024, ResourceLimits::MAX_BYTES).unwrap(),
            ResourceLimits::default(),
            Some(1.0),
            fixture["model_seed"].as_u64().unwrap(),
        )
        .unwrap()
        .with_validation_limits(
            crate::EvaluationLimits::new(2, 4096, 250_000_000, 4 << 20, 32).unwrap(),
        )
        .unwrap()
    }

    struct OverBudgetSource {
        order: [u8; 32],
        bytes: usize,
    }

    impl BatchSource for OverBudgetSource {
        fn next_batch(&mut self) -> Result<Option<Batch>> {
            Ok(None)
        }
        fn cursor(&self) -> u64 {
            0
        }
        fn seek_to(&mut self, cursor: u64) -> Result<()> {
            if cursor == 0 {
                Ok(())
            } else {
                Err(TrainingError::InvalidConfiguration)
            }
        }
        fn split(&self) -> xynoos_data::Split {
            xynoos_data::Split::Train
        }
        fn order_identity(&self) -> [u8; 32] {
            self.order
        }
        fn reserved_memory_bytes(&self) -> Result<usize> {
            Ok(self.bytes)
        }
    }

    fn batch(tokenizer: &Tokenizer, text: &str) -> Batch {
        let mut sequence = tokenizer.encode_text(text, TokenizerLimits::MAX).unwrap();
        assert!(!sequence.is_empty());
        sequence.push(xynoos_tokenizer::SpecialToken::Eos.id());
        let source = sequence.clone();
        while sequence.len() < 33 {
            sequence.extend_from_slice(&source);
        }
        sequence.truncate(33);
        assert!(sequence.iter().all(|token| *token < 292));
        let input = &sequence[..32];
        let target = &sequence[1..33];
        Batch::from_parts(1, 32, input, target, Some(&[1; 32]), Some(&[1; 32])).unwrap()
    }

    fn batches(fixture: &Value, split: &str, tokenizer: &Tokenizer) -> Vec<Batch> {
        fixture["split_rows"][split]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| batch(tokenizer, row["text"].as_str().unwrap()))
            .collect()
    }

    fn mean_loss(model: &Transformer, batches: &[Batch]) -> f64 {
        let mut sum = 0.0_f64;
        for batch in batches {
            sum += f64::from(model.evaluate_batch(batch).unwrap().loss());
        }
        sum / batches.len() as f64
    }

    fn copy_batches(batches: &[Batch]) -> Vec<Batch> {
        batches
            .iter()
            .map(|batch| {
                Batch::from_parts(
                    batch.shape()[0],
                    batch.shape()[1],
                    batch.input(),
                    batch.target(),
                    batch.valid_mask(),
                    batch.loss_mask(),
                )
                .unwrap()
            })
            .collect()
    }

    fn objective_a_v2_answer_bearing_batches(
        dataset: &Dataset,
        tokenizer: &Tokenizer,
        split: Split,
        audit: &Value,
    ) -> Vec<Batch> {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/task006-objective-a-v2");
        let task_index: Value =
            serde_json::from_slice(&fs::read(root.join("task-index.json")).unwrap()).unwrap();
        let mut reader = dataset.reader(split);
        let mut batches = Vec::new();
        while let Some(document) = reader.next_document().unwrap() {
            let document_id = document.record.document_id.as_str();
            let task = task_index["examples"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["document_id"].as_str() == Some(document_id))
                .unwrap_or_else(|| panic!("missing task index row for {document_id}"));
            let answer_start =
                usize::try_from(task["answer_start_byte_offset"].as_u64().unwrap()).unwrap();
            let answer_end =
                usize::try_from(task["target_end_byte_offset"].as_u64().unwrap()).unwrap();
            let tokens = tokenizer
                .encode_with_specials(
                    &document.bytes,
                    Boundaries {
                        bos: true,
                        eos: true,
                    },
                    TokenizerLimits::MAX,
                )
                .unwrap();
            assert!(tokens.len() >= 33, "short token sequence for {document_id}");
            let payload_token_count = tokens.len() - 2;
            let mut answer_bearing_positions = Vec::new();
            let mut byte_offset = 0usize;
            let mut mask = [0_u8; 32];
            for target_position in 0..payload_token_count {
                let token_bytes = tokenizer
                    .decode_bytes(
                        &tokens[target_position + 1..target_position + 2],
                        TokenizerLimits::MAX,
                    )
                    .unwrap();
                let token_end = byte_offset.checked_add(token_bytes.len()).unwrap();
                if byte_offset < answer_end && token_end > answer_start {
                    assert!(target_position < mask.len());
                    mask[target_position] = 1;
                    answer_bearing_positions.push(target_position);
                }
                byte_offset = token_end;
            }
            assert_eq!(
                byte_offset,
                document.bytes.len(),
                "token span for {document_id}"
            );
            let expected: Vec<usize> = audit["answer_bearing_target_positions"][document_id]
                .as_array()
                .unwrap()
                .iter()
                .map(|position| usize::try_from(position.as_u64().unwrap()).unwrap())
                .collect();
            assert_eq!(
                answer_bearing_positions, expected,
                "independent token-span oracle for {document_id}"
            );
            batches.push(
                Batch::from_parts(
                    1,
                    32,
                    &tokens[..32],
                    &tokens[1..33],
                    Some(&[1_u8; 32]),
                    Some(&mask),
                )
                .unwrap(),
            );
        }
        batches
    }

    fn objective_a_v3_answer_bearing_batches(
        dataset: &Dataset,
        tokenizer: &Tokenizer,
        split: Split,
        audit: &Value,
    ) -> Vec<Batch> {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/task006-objective-a-v3");
        let task_index: Value =
            serde_json::from_slice(&fs::read(root.join("task-index.json")).unwrap()).unwrap();
        let mut reader = dataset.reader(split);
        let mut batches = Vec::new();
        while let Some(document) = reader.next_document().unwrap() {
            let document_id = document.record.document_id.as_str();
            let task = task_index["examples"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["document_id"].as_str() == Some(document_id))
                .unwrap_or_else(|| panic!("missing task index row for {document_id}"));
            let answer_start =
                usize::try_from(task["answer_start_byte_offset"].as_u64().unwrap()).unwrap();
            let answer_end =
                usize::try_from(task["target_end_byte_offset"].as_u64().unwrap()).unwrap();
            let tokens = tokenizer
                .encode_with_specials(
                    &document.bytes,
                    Boundaries {
                        bos: true,
                        eos: true,
                    },
                    TokenizerLimits::MAX,
                )
                .unwrap();
            let payload_token_count = tokens.len() - 2;
            let pair_count = payload_token_count + 1;
            assert!(
                pair_count <= 16,
                "task row exceeds one window: {document_id}"
            );
            let mut inputs = [SpecialToken::Pad.id(); 16];
            let mut targets = [SpecialToken::Pad.id(); 16];
            let mut valid = [0_u8; 16];
            let mut mask = [0_u8; 16];
            inputs[..pair_count].copy_from_slice(&tokens[..pair_count]);
            targets[..pair_count].copy_from_slice(&tokens[1..pair_count + 1]);
            valid[..pair_count].fill(1);
            let mut answer_bearing_positions = Vec::new();
            let mut byte_offset = 0usize;
            for target_position in 0..payload_token_count {
                let token_bytes = tokenizer
                    .decode_bytes(
                        &tokens[target_position + 1..target_position + 2],
                        TokenizerLimits::MAX,
                    )
                    .unwrap();
                let token_end = byte_offset.checked_add(token_bytes.len()).unwrap();
                if byte_offset < answer_end && token_end > answer_start {
                    mask[target_position] = 1;
                    answer_bearing_positions.push(target_position);
                }
                byte_offset = token_end;
            }
            assert_eq!(
                byte_offset,
                document.bytes.len(),
                "token span for {document_id}"
            );
            let expected: Vec<usize> = audit["answer_bearing_target_positions"][document_id]
                .as_array()
                .unwrap()
                .iter()
                .map(|position| usize::try_from(position.as_u64().unwrap()).unwrap())
                .collect();
            assert_eq!(
                answer_bearing_positions, expected,
                "independent token-span oracle for {document_id}"
            );
            batches.push(
                Batch::from_parts(1, 16, &inputs, &targets, Some(&valid), Some(&mask)).unwrap(),
            );
        }
        assert_eq!(batches.len() % 2, 0, "Objective A split must pair evenly");
        batches
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let mut inputs = [SpecialToken::Pad.id(); 32];
                let mut targets = [SpecialToken::Pad.id(); 32];
                let mut valid = [0_u8; 32];
                let mut mask = [0_u8; 32];
                for (row, batch) in pair.iter().enumerate() {
                    let offset = row * 16;
                    inputs[offset..offset + 16].copy_from_slice(batch.input());
                    targets[offset..offset + 16].copy_from_slice(batch.target());
                    valid[offset..offset + 16].copy_from_slice(batch.valid_mask().unwrap());
                    mask[offset..offset + 16].copy_from_slice(batch.loss_mask().unwrap());
                }
                Batch::from_parts(2, 16, &inputs, &targets, Some(&valid), Some(&mask)).unwrap()
            })
            .collect()
    }

    struct FailWriter {
        marker: &'static [u8],
        fail_write: bool,
        failed: bool,
        pending: Vec<u8>,
    }

    impl Write for FailWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.pending.extend_from_slice(bytes);
            if self.fail_write
                && !self.failed
                && self
                    .pending
                    .windows(self.marker.len())
                    .any(|part| part == self.marker)
            {
                self.failed = true;
                return Err(io::Error::other("injected event write failure"));
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if !self.fail_write
                && !self.failed
                && self
                    .pending
                    .windows(self.marker.len())
                    .any(|part| part == self.marker)
            {
                self.failed = true;
                return Err(io::Error::other("injected event flush failure"));
            }
            self.pending.clear();
            Ok(())
        }
    }

    fn with_failure_writer(
        label: &str,
        marker: &'static [u8],
        fail_write: bool,
        stop: StopToken,
    ) -> (Trainer<VecBatchSource>, PathBuf) {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let source = VecBatchSource::new(
            batches(&fixture, "train", &tokenizer),
            identity.data_order_identity(),
        );
        let root = root(label);
        let mut trainer =
            Trainer::new(&root, identity.clone(), config, &tokenizer, source, stop).unwrap();
        trainer.log = RunLogWriter::new(
            Box::new(FailWriter {
                marker,
                fail_write,
                failed: false,
                pending: Vec::new(),
            }),
            &identity,
            config,
        );
        (trainer, root)
    }

    fn state_bits(
        trainer: &Trainer<VecBatchSource>,
    ) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, u64, u64, u64) {
        let parameters = trainer
            .model()
            .inventory()
            .map(|(_, id)| {
                trainer
                    .model()
                    .parameters()
                    .value(id)
                    .unwrap()
                    .data()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect()
            })
            .collect();
        let first: Vec<Vec<u32>> = (0..74)
            .map(|index| {
                trainer
                    .optimizer()
                    .first_moment(index)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect();
        let second: Vec<Vec<u32>> = (0..74)
            .map(|index| {
                trainer
                    .optimizer()
                    .second_moment(index)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect();
        let step = trainer.optimizer().step_count();
        let q1 = trainer.optimizer().beta1_power().to_bits();
        let q2 = trainer.optimizer().beta2_power().to_bits();
        let mut joined = first;
        joined.extend(second);
        (parameters, joined, step, q1, q2)
    }

    fn model_parameter_bits(model: &Transformer) -> Vec<Vec<u32>> {
        model
            .inventory()
            .map(|(_, id)| {
                model
                    .parameters()
                    .value(id)
                    .unwrap()
                    .data()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect()
            })
            .collect()
    }

    fn final_validation_events(root: &Path) -> Vec<Value> {
        fs::read_to_string(root.join("metrics.jsonl"))
            .unwrap()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|event| event["type"] == "validation" && event["final_validation"] == true)
            .collect()
    }

    #[test]
    fn step_zero_process_interruption_and_resume_lock_controls() {
        const TEST_NAME: &str =
            "trainer::tests::step_zero_process_interruption_and_resume_lock_controls";

        if let Ok(mode) = std::env::var("XYNOOS_H2_CHILD_MODE") {
            let root = PathBuf::from(std::env::var("XYNOOS_H2_CHILD_ROOT").unwrap());
            let fixture = fixture();
            let tokenizer = tokenizer();
            let identity = identity(&tokenizer, &fixture);
            let config = config(&fixture, 1, 2);
            let order = identity.data_order_identity();
            let source = || VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
            match mode.as_str() {
                "after-journal" | "after-precharge" | "after-step-zero" => {
                    let result = Trainer::new(
                        &root,
                        identity,
                        config,
                        &tokenizer,
                        source(),
                        StopToken::new(),
                    );
                    match result {
                        Ok(_) => panic!("expected process boundary hook to terminate child"),
                        Err(error) => panic!("process boundary hook was not reached: {error:?}"),
                    }
                }
                "resume-holder" => {
                    let trainer = Trainer::resume(
                        &root,
                        identity,
                        config,
                        &tokenizer,
                        source(),
                        StopToken::new(),
                    )
                    .unwrap();
                    assert_eq!(trainer.counters().completed_updates, 0);
                    drop(trainer);
                }
                "resume-and-run" => {
                    let mut trainer = Trainer::resume(
                        &root,
                        identity,
                        config,
                        &tokenizer,
                        source(),
                        StopToken::new(),
                    )
                    .unwrap();
                    let report = trainer.run(None).unwrap();
                    assert_eq!(report.stop_reason, StopReason::ScheduleComplete);
                    assert_eq!(report.counters.completed_updates, 2);
                }
                "checkpoint-failure" => {
                    let failure = std::env::var("XYNOOS_H2_CHECKPOINT_FAILURE").unwrap();
                    let expected = match failure.as_str() {
                        "Serialize" => TrainingError::AllocationFailed,
                        "Write" | "Flush" | "FileSync" | "Rename" => {
                            TrainingError::Io(io::ErrorKind::Other)
                        }
                        "DirectorySync" => TrainingError::PublicationDurabilityUncertain,
                        other => panic!("unsupported H2 checkpoint failure {other}"),
                    };
                    match Trainer::new(
                        &root,
                        identity,
                        config,
                        &tokenizer,
                        source(),
                        StopToken::new(),
                    ) {
                        Err(error) => assert_eq!(error, expected),
                        Ok(_) => panic!("initial checkpoint fault was not propagated"),
                    }
                }
                "resume-contender" => {
                    assert!(matches!(
                        Trainer::resume(
                            &root,
                            identity,
                            config,
                            &tokenizer,
                            source(),
                            StopToken::new(),
                        ),
                        Err(TrainingError::RunLockContended)
                    ));
                }
                other => panic!("unsupported H2 child mode {other}"),
            }
            return;
        }

        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let order = identity.data_order_identity();
        let exe = std::env::current_exe().unwrap();

        let before_publication = root("h2-interrupt-before-step-zero");
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "after-journal")
            .env("XYNOOS_H2_CHILD_ROOT", &before_publication)
            .env("XYNOOS_H2_INTERRUPT_AT", "after-journal-initialization")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let status = wait_child_bounded(&mut child, "interrupt after journal initialization");
        assert_eq!(status.code(), Some(86));
        assert!(before_publication.join("run.journal").is_file());
        assert!(before_publication.join(".run.lock").is_file());
        assert!(!before_publication.join("checkpoint.xyckpt").exists());
        assert!(!crate::AdvisoryLock::is_held(&before_publication.join(".run.lock")).unwrap());
        let initial_journal = RunJournal::inspect(
            &before_publication,
            config.digest(&identity),
            config.limits(),
        )
        .unwrap();
        assert_eq!(initial_journal.cumulative_work, 0);
        assert_eq!(initial_journal.checkpoint_sequence, 0);
        assert!(initial_journal.reserved_runtime_ns > 0);
        assert!(matches!(
            Trainer::resume(
                &before_publication,
                identity.clone(),
                config,
                &tokenizer,
                VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                StopToken::new(),
            ),
            Err(TrainingError::Checkpoint("resume_checkpoint_missing"))
        ));
        assert!(matches!(
            Trainer::new(
                &before_publication,
                identity.clone(),
                config,
                &tokenizer,
                VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                StopToken::new(),
            ),
            Err(TrainingError::Checkpoint("lineage_exists_use_resume"))
        ));
        let abandoned_journal = RunJournal::inspect(
            &before_publication,
            config.digest(&identity),
            config.limits(),
        )
        .unwrap();
        assert_eq!(
            abandoned_journal.cumulative_work,
            initial_journal.cumulative_work
        );
        assert_eq!(abandoned_journal.reserved_runtime_ns, 0);
        assert!(abandoned_journal.active_runtime_ns >= initial_journal.reserved_runtime_ns);
        assert!(before_publication.join(".run.lock").is_file());
        fs::remove_dir_all(before_publication).unwrap();

        let after_precharge = root("h2-interrupt-after-work-precharge");
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "after-precharge")
            .env("XYNOOS_H2_CHILD_ROOT", &after_precharge)
            .env("XYNOOS_H2_INTERRUPT_AT", "after-step-zero-precharge")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let status = wait_child_bounded(&mut child, "interrupt after step-zero work precharge");
        assert_eq!(status.code(), Some(86));
        assert!(!after_precharge.join("checkpoint.xyckpt").exists());
        assert!(after_precharge.join(".run.lock").is_file());
        assert!(!crate::AdvisoryLock::is_held(&after_precharge.join(".run.lock")).unwrap());
        let precharged_journal =
            RunJournal::inspect(&after_precharge, config.digest(&identity), config.limits())
                .unwrap();
        assert_eq!(precharged_journal.cumulative_work, CHECKPOINT_IO_WORK);
        assert_eq!(precharged_journal.checkpoint_sequence, 0);
        assert!(precharged_journal.reserved_runtime_ns > 0);
        assert!(matches!(
            Trainer::resume(
                &after_precharge,
                identity.clone(),
                config,
                &tokenizer,
                VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                StopToken::new(),
            ),
            Err(TrainingError::Checkpoint("resume_checkpoint_missing"))
        ));
        assert!(matches!(
            Trainer::new(
                &after_precharge,
                identity.clone(),
                config,
                &tokenizer,
                VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                StopToken::new(),
            ),
            Err(TrainingError::Checkpoint("lineage_exists_use_resume"))
        ));
        let after_failed_reuse =
            RunJournal::inspect(&after_precharge, config.digest(&identity), config.limits())
                .unwrap();
        assert_eq!(after_failed_reuse.cumulative_work, CHECKPOINT_IO_WORK);
        assert_eq!(after_failed_reuse.reserved_runtime_ns, 0);
        assert!(after_failed_reuse.active_runtime_ns >= precharged_journal.reserved_runtime_ns);
        assert!(after_precharge.join(".run.lock").is_file());
        fs::remove_dir_all(after_precharge).unwrap();

        for (failure, published) in [
            ("Serialize", false),
            ("Write", false),
            ("Flush", false),
            ("FileSync", false),
            ("Rename", false),
            ("DirectorySync", true),
        ] {
            let failure_root = root("h2-initial-publication-failure");
            let mut child = Command::new(&exe)
                .arg("--exact")
                .arg(TEST_NAME)
                .env("XYNOOS_H2_CHILD_MODE", "checkpoint-failure")
                .env("XYNOOS_H2_CHILD_ROOT", &failure_root)
                .env("XYNOOS_H2_CHECKPOINT_FAILURE", failure)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            assert!(
                wait_child_bounded(&mut child, "initial checkpoint failure propagation").success(),
                "typed constructor error was not preserved for {failure}"
            );
            assert!(failure_root.join(".run.lock").is_file());
            assert!(!crate::AdvisoryLock::is_held(&failure_root.join(".run.lock")).unwrap());
            let journal =
                RunJournal::inspect(&failure_root, config.digest(&identity), config.limits())
                    .unwrap();
            assert_eq!(journal.cumulative_work, CHECKPOINT_IO_WORK, "{failure}");
            assert_eq!(journal.checkpoint_sequence, 1, "{failure}");
            assert_eq!(journal.attempted_updates, 0, "{failure}");
            assert!(journal.reserved_runtime_ns > 0, "{failure}");
            let checkpoint_path = failure_root.join("checkpoint.xyckpt");
            assert_eq!(checkpoint_path.is_file(), published, "{failure}");
            assert!(
                fs::read_dir(&failure_root)
                    .unwrap()
                    .map(|entry| entry.unwrap().file_name())
                    .all(|name| !name.to_string_lossy().starts_with(".xyckpt-")),
                "staging checkpoint remained after {failure}"
            );

            if published {
                let step_zero =
                    CheckpointCodec::load(&failure_root, &identity, config, &tokenizer).unwrap();
                assert_eq!(step_zero.counters.completed_updates, 0);
                assert_eq!(step_zero.counters.checkpoint_sequence, 1);
                let resumed = Trainer::resume(
                    &failure_root,
                    identity.clone(),
                    config,
                    &tokenizer,
                    VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                    StopToken::new(),
                )
                .unwrap();
                assert_eq!(resumed.counters().completed_updates, 0);
                assert!(resumed.counters().cumulative_work >= journal.cumulative_work);
                drop(resumed);
            } else {
                assert!(matches!(
                    Trainer::resume(
                        &failure_root,
                        identity.clone(),
                        config,
                        &tokenizer,
                        VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                        StopToken::new(),
                    ),
                    Err(TrainingError::Checkpoint("resume_checkpoint_missing"))
                ));
                assert!(matches!(
                    Trainer::new(
                        &failure_root,
                        identity.clone(),
                        config,
                        &tokenizer,
                        VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                        StopToken::new(),
                    ),
                    Err(TrainingError::Checkpoint("lineage_exists_use_resume"))
                ));
            }
            let after_recovery =
                RunJournal::inspect(&failure_root, config.digest(&identity), config.limits())
                    .unwrap();
            assert!(after_recovery.cumulative_work >= journal.cumulative_work);
            assert_eq!(
                after_recovery.checkpoint_sequence,
                journal.checkpoint_sequence
            );
            assert!(
                after_recovery.active_runtime_ns + after_recovery.reserved_runtime_ns
                    >= journal.active_runtime_ns + journal.reserved_runtime_ns
            );
            fs::remove_dir_all(failure_root).unwrap();
        }

        let after_publication = root("h2-interrupt-after-step-zero");
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "after-step-zero")
            .env("XYNOOS_H2_CHILD_ROOT", &after_publication)
            .env("XYNOOS_H2_INTERRUPT_AT", "after-step-zero-publication")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let status = wait_child_bounded(&mut child, "interrupt after step-zero publication");
        assert_eq!(status.code(), Some(86));
        assert!(!crate::AdvisoryLock::is_held(&after_publication.join(".run.lock")).unwrap());

        let checkpoint_path = after_publication.join("checkpoint.xyckpt");
        let checkpoint_bytes = fs::read(&checkpoint_path).unwrap();
        assert!(checkpoint_bytes.len() <= 16 * 1024 * 1024);
        let data =
            CheckpointCodec::load(&after_publication, &identity, config, &tokenizer).unwrap();
        let reference_model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            &tokenizer,
            config.seed(),
            config.autograd_limits(),
        )
        .unwrap();
        let reference_optimizer =
            AdamW::new(reference_model.parameters(), config.optimizer()).unwrap();
        let checkpoint_body_sha: [u8; 32] =
            Sha256::digest(&checkpoint_bytes[..checkpoint_bytes.len() - 58]).into();
        assert_eq!(data.identity, identity);
        assert_eq!(data.identity.source_revision(), identity.source_revision());
        assert_eq!(data.identity.dataset_id(), identity.dataset_id());
        assert_eq!(
            data.identity.dataset_manifest_sha256(),
            identity.dataset_manifest_sha256()
        );
        assert_eq!(
            data.identity.train_split_sha256(),
            identity.train_split_sha256()
        );
        assert_eq!(
            data.identity.validation_split_sha256(),
            identity.validation_split_sha256()
        );
        assert_eq!(
            data.identity.test_split_sha256(),
            identity.test_split_sha256()
        );
        assert_eq!(
            data.identity.tokenizer_sha256(),
            identity.tokenizer_sha256()
        );
        assert_eq!(data.identity.vocabulary_size(), identity.vocabulary_size());
        assert_eq!(data.config, config);
        assert_eq!(data.configuration_digest, config.digest(&identity));
        assert_eq!(data.digest, checkpoint_body_sha);
        assert_eq!(
            &checkpoint_bytes[checkpoint_bytes.len() - 32..],
            data.digest
        );
        assert_eq!(
            data.parameters
                .iter()
                .map(|values| values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            model_parameter_bits(&reference_model)
        );
        for parameter in 0..74 {
            assert!(
                data.first_moments[parameter]
                    .iter()
                    .all(|value| value.to_bits() == 0)
            );
            assert!(
                data.second_moments[parameter]
                    .iter()
                    .all(|value| value.to_bits() == 0)
            );
            assert_eq!(
                data.first_moments[parameter].len(),
                reference_optimizer.first_moment(parameter).unwrap().len()
            );
            assert_eq!(
                data.second_moments[parameter].len(),
                reference_optimizer.second_moment(parameter).unwrap().len()
            );
        }
        assert_eq!(data.optimizer_step, 0);
        assert_eq!(
            data.beta1_power.to_bits(),
            reference_optimizer.beta1_power().to_bits()
        );
        assert_eq!(
            data.beta2_power.to_bits(),
            reference_optimizer.beta2_power().to_bits()
        );
        assert_eq!(
            config.schedule().next_rate(0).unwrap().to_bits(),
            config
                .schedule()
                .next_rate(data.optimizer_step)
                .unwrap()
                .to_bits()
        );
        assert_eq!(data.cursor, 0);
        assert_eq!(data.next_batch_identity, next_batch_identity(&order, 0));
        assert_eq!(data.order_state, config.seed());
        assert_eq!(data.order_draw_count, 0);
        assert_eq!(data.counters.committed_cursor, 0);
        assert_eq!(data.counters.committed_consumed_tokens, 0);
        assert_eq!(data.counters.committed_supervised_tokens, 0);
        assert_eq!(data.counters.validation_supervised_tokens, 0);
        assert_eq!(data.counters.attempted_consumed_tokens, 0);
        assert_eq!(data.counters.attempted_supervised_tokens, 0);
        assert_eq!(data.counters.discarded_consumed_tokens, 0);
        assert_eq!(data.counters.completed_updates, 0);
        assert_eq!(data.counters.attempted_updates, 0);
        assert_eq!(data.counters.last_metric_sequence, 0);
        assert_eq!(data.counters.checkpoint_sequence, 1);
        assert_eq!(data.counters.cumulative_work, CHECKPOINT_IO_WORK);

        let before_resume = RunJournal::inspect(
            &after_publication,
            config.digest(&identity),
            config.limits(),
        )
        .unwrap();
        assert_eq!(before_resume.checkpoint_sequence, 1);
        assert_eq!(before_resume.cumulative_work, data.counters.cumulative_work);
        assert!(before_resume.reserved_runtime_ns > 0);

        let socket_path = std::env::temp_dir().join(format!(
            "xyh2-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let listener = UnixListener::bind(&socket_path).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut holder = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "resume-holder")
            .env("XYNOOS_H2_CHILD_ROOT", &after_publication)
            .env("XYNOOS_H2_LOCK_GATE_SOCKET", &socket_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut holder_socket = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        let _ = holder.kill();
                        panic!("resume holder did not reach synchronization gate");
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("resume lock gate accept failed: {error}"),
            }
        };
        let mut contender = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "resume-contender")
            .env("XYNOOS_H2_CHILD_ROOT", &after_publication)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let contender_status = wait_child_bounded(&mut contender, "concurrent resume contender");
        assert!(
            contender_status.success(),
            "concurrent resume did not fail closed"
        );
        holder_socket.write_all(&[1]).unwrap();
        holder_socket.flush().unwrap();
        let holder_status = wait_child_bounded(&mut holder, "step-zero resume holder");
        assert!(holder_status.success(), "resume lock holder failed");
        fs::remove_file(socket_path).unwrap();

        let after_resume = RunJournal::inspect(
            &after_publication,
            config.digest(&identity),
            config.limits(),
        )
        .unwrap();
        assert_eq!(
            after_resume.checkpoint_sequence,
            before_resume.checkpoint_sequence
        );
        assert!(after_resume.cumulative_work >= before_resume.cumulative_work);
        assert!(
            after_resume.active_runtime_ns + after_resume.reserved_runtime_ns
                >= before_resume.active_runtime_ns + before_resume.reserved_runtime_ns
        );
        assert!(after_publication.join(".run.lock").is_file());
        fs::remove_dir_all(after_publication).unwrap();

        let interrupted_trajectory = root("h2-process-resumed-trajectory");
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "after-step-zero")
            .env("XYNOOS_H2_CHILD_ROOT", &interrupted_trajectory)
            .env("XYNOOS_H2_INTERRUPT_AT", "after-step-zero-publication")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let status = wait_child_bounded(&mut child, "create interrupted trajectory checkpoint");
        assert_eq!(status.code(), Some(86));
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_H2_CHILD_MODE", "resume-and-run")
            .env("XYNOOS_H2_CHILD_ROOT", &interrupted_trajectory)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        assert!(
            wait_child_bounded(&mut child, "resume and complete interrupted trajectory").success(),
            "process-resumed trajectory failed"
        );
        let resumed =
            CheckpointCodec::load(&interrupted_trajectory, &identity, config, &tokenizer).unwrap();
        let resumed_report: Value = serde_json::from_slice(
            &fs::read(interrupted_trajectory.join("final-report.json")).unwrap(),
        )
        .unwrap();

        let uninterrupted_trajectory = root("h2-uninterrupted-trajectory");
        let mut control = Trainer::new(
            &uninterrupted_trajectory,
            identity.clone(),
            config,
            &tokenizer,
            VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
            StopToken::new(),
        )
        .unwrap();
        let control_report = control.run(None).unwrap();
        assert_eq!(control_report.stop_reason, StopReason::ScheduleComplete);
        let control_state = state_bits(&control);
        let control_data =
            CheckpointCodec::load(&uninterrupted_trajectory, &identity, config, &tokenizer)
                .unwrap();

        let resumed_parameters: Vec<Vec<u32>> = resumed
            .parameters
            .iter()
            .map(|values| values.iter().map(|value| value.to_bits()).collect())
            .collect();
        assert_eq!(resumed_parameters, control_state.0);
        let resumed_moments: Vec<Vec<u32>> = resumed
            .first_moments
            .iter()
            .chain(&resumed.second_moments)
            .map(|values| values.iter().map(|value| value.to_bits()).collect())
            .collect();
        assert_eq!(resumed_moments, control_state.1);
        assert_eq!(resumed.optimizer_step, control_state.2);
        assert_eq!(resumed.beta1_power.to_bits(), control_state.3);
        assert_eq!(resumed.beta2_power.to_bits(), control_state.4);
        assert_eq!(resumed.cursor, control_data.cursor);
        assert_eq!(
            resumed.next_batch_identity,
            control_data.next_batch_identity
        );
        assert_eq!(
            resumed.counters.committed_cursor,
            control_data.counters.committed_cursor
        );
        assert_eq!(
            resumed.counters.committed_consumed_tokens,
            control_data.counters.committed_consumed_tokens
        );
        assert_eq!(
            resumed.counters.committed_supervised_tokens,
            control_data.counters.committed_supervised_tokens
        );
        assert_eq!(
            resumed.counters.completed_updates,
            control_data.counters.completed_updates
        );
        assert_eq!(
            resumed.counters.attempted_updates,
            control_data.counters.attempted_updates
        );
        assert_eq!(
            resumed_report["last_loss"].as_f64().unwrap().to_bits(),
            control_report.last_loss.unwrap().to_bits()
        );
        assert_eq!(
            resumed_report["last_parameter_update_norm"]
                .as_f64()
                .unwrap()
                .to_bits(),
            control_report.last_update_norm.unwrap().to_bits()
        );
        assert_eq!(
            resumed_report["stop_reason"],
            control_report.stop_reason.as_str()
        );
        assert!(
            resumed.counters.cumulative_work > control_data.counters.cumulative_work,
            "resume I/O must remain charged separately from trajectory identity"
        );
        assert!(
            resumed.counters.cumulative_runtime_ns > control_data.counters.cumulative_runtime_ns,
            "recovered runtime reservation must remain charged separately from trajectory identity"
        );
        fs::remove_dir_all(interrupted_trajectory).unwrap();
        fs::remove_dir_all(uninterrupted_trajectory).unwrap();
    }

    #[test]
    fn masks_exclude_padding_from_consumed_and_supervised_token_counts() {
        let input = [258_u32; 32];
        let target = [258_u32; 32];
        let mut valid = [0_u8; 32];
        let mut loss = [0_u8; 32];
        valid[..4].fill(1);
        loss[..2].fill(1);
        let batch = Batch::from_parts(1, 32, &input, &target, Some(&valid), Some(&loss)).unwrap();
        assert_eq!(count_batch(&batch).unwrap(), (4, 2));

        let empty = [0_u8; 32];
        let padded = Batch::from_parts(1, 32, &input, &target, Some(&empty), Some(&empty)).unwrap();
        assert_eq!(count_batch(&padded).unwrap(), (0, 0));

        let mut invalid_loss = [0_u8; 32];
        invalid_loss[4] = 1;
        let invalid =
            Batch::from_parts(1, 32, &input, &target, Some(&valid), Some(&invalid_loss)).unwrap();
        assert_eq!(
            count_batch(&invalid),
            Err(TrainingError::InvalidConfiguration)
        );
    }

    #[test]
    fn incompatible_source_budget_rejects_before_model_allocation() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let limit = config
            .memory()
            .dataset_metadata_bytes()
            .checked_add(config.memory().dataset_buffer_bytes())
            .and_then(|value| value.checked_add(config.memory().reader_buffer_bytes()))
            .unwrap();
        let source = OverBudgetSource {
            order: identity.data_order_identity(),
            bytes: limit + 1,
        };
        let root = root("source-budget");
        assert!(matches!(
            Trainer::new(&root, identity, config, &tokenizer, source, StopToken::new()),
            Err(TrainingError::ResourceLimit {
                requested,
                limit: expected
            }) if requested == limit + 1 && expected == limit
        ));
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn all_empty_supervision_windows_never_commit_an_optimizer_update() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let input = [0_u32; 32];
        let target = [0_u32; 32];
        let empty = [0_u8; 32];
        let empty_batch =
            || Batch::from_parts(1, 32, &input, &target, Some(&empty), Some(&empty)).unwrap();
        let source = VecBatchSource::new(
            vec![empty_batch(), empty_batch()],
            identity.data_order_identity(),
        );
        let root = root("empty-supervision");
        let mut trainer = Trainer::new(
            &root,
            identity,
            config,
            &tokenizer,
            source,
            StopToken::new(),
        )
        .unwrap();
        let report = trainer.run(None).unwrap();
        assert_eq!(report.stop_reason, StopReason::InputExhausted);
        assert_eq!(report.counters.completed_updates, 0);
        assert_eq!(report.counters.committed_cursor, 0);
        assert_eq!(report.counters.committed_consumed_tokens, 0);
        assert_eq!(report.counters.committed_supervised_tokens, 0);
        assert_eq!(trainer.optimizer().step_count(), 0);
        assert!(
            trainer.model().inventory().all(|(_, id)| trainer
                .model()
                .parameters()
                .gradient(id)
                .unwrap()
                .is_none())
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn microbatch_log_write_failure_discards_partial_window_and_preserves_precharge() {
        let (mut trainer, root) = with_failure_writer(
            "micro-log-write",
            b"\"type\":\"microbatch\"",
            true,
            StopToken::new(),
        );
        assert_eq!(
            trainer.run(None).unwrap_err(),
            TrainingError::Logging("microbatch")
        );
        assert_eq!(trainer.counters().completed_updates, 0);
        assert_eq!(trainer.counters().committed_consumed_tokens, 0);
        assert_eq!(trainer.counters().committed_cursor, 0);
        assert_eq!(trainer.counters().attempted_consumed_tokens, 32);
        assert!(root.join("checkpoint.xyckpt").is_file());
        let report: Value =
            serde_json::from_slice(&fs::read(root.join("final-report.json")).unwrap()).unwrap();
        assert_eq!(report["error"], "Logging(\"microbatch\")");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn microbatch_log_flush_failure_stops_before_optimizer_commit() {
        let (mut trainer, root) = with_failure_writer(
            "micro-log-flush",
            b"\"type\":\"microbatch\"",
            false,
            StopToken::new(),
        );
        assert_eq!(
            trainer.run(None).unwrap_err(),
            TrainingError::Logging("microbatch")
        );
        assert_eq!(trainer.optimizer().step_count(), 0);
        assert_eq!(trainer.counters().attempted_consumed_tokens, 32);
        assert_eq!(trainer.counters().committed_consumed_tokens, 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn postcommit_metric_log_failure_keeps_committed_update_and_checkpoint() {
        let (mut trainer, root) = with_failure_writer(
            "postcommit-log",
            b"\"type\":\"optimizer_update\"",
            false,
            StopToken::new(),
        );
        assert_eq!(
            trainer.run(None).unwrap_err(),
            TrainingError::Logging("optimizer_update")
        );
        assert_eq!(trainer.optimizer().step_count(), 1);
        assert_eq!(trainer.counters().completed_updates, 1);
        assert_eq!(trainer.counters().committed_consumed_tokens, 32);
        assert_eq!(trainer.counters().committed_cursor, 1);
        assert!(root.join("checkpoint.xyckpt").is_file());
        let report: Value =
            serde_json::from_slice(&fs::read(root.join("final-report.json")).unwrap()).unwrap();
        assert_eq!(report["counters"]["completed_updates"], 1);
        assert_eq!(report["error"], "Logging(\"optimizer_update\")");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn final_report_publication_failure_returns_nonzero_runtime_error() {
        let stop = StopToken::new();
        stop.request();
        let (mut trainer, root) =
            with_failure_writer("final-report-fail", b"no match", false, stop);
        fs::create_dir(root.join("final-report.json")).unwrap();
        assert_eq!(
            trainer.run(None).unwrap_err(),
            TrainingError::RuntimeArtifact("final-report")
        );
        assert!(root.join("checkpoint.xyckpt").is_file());
        assert!(root.join("final-report.json").is_dir());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn k_final_validation_recovery_is_idempotent_and_process_synchronized() {
        const TEST_NAME: &str =
            "trainer::tests::k_final_validation_recovery_is_idempotent_and_process_synchronized";

        if let Ok(mode) = std::env::var("XYNOOS_K_CHILD_MODE") {
            let root = PathBuf::from(std::env::var("XYNOOS_K_CHILD_ROOT").unwrap());
            let fixture = fixture();
            let tokenizer = tokenizer();
            let identity = identity(&tokenizer, &fixture);
            let config = k_config(&fixture, 2, 2_000_000_000);
            let order = identity.data_order_identity();
            let train = || VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
            match mode.as_str() {
                "interrupt" => {
                    let mut trainer = Trainer::new(
                        &root,
                        identity.clone(),
                        config,
                        &tokenizer,
                        train(),
                        StopToken::new(),
                    )
                    .unwrap();
                    let mut validation = VecBatchSource::for_split(
                        batches(&fixture, "validation", &tokenizer),
                        identity.validation_order_identity(),
                        xynoos_data::Split::Validation,
                    );
                    let _ = trainer.run(Some(&mut validation));
                    panic!("K process interruption boundary was not reached");
                }
                "resume-holder" => {
                    let _trainer = Trainer::resume(
                        &root,
                        identity,
                        config,
                        &tokenizer,
                        train(),
                        StopToken::new(),
                    )
                    .unwrap();
                    panic!("K resume lock boundary was not reached");
                }
                "resume-contender" => {
                    assert!(matches!(
                        Trainer::resume(
                            &root,
                            identity,
                            config,
                            &tokenizer,
                            train(),
                            StopToken::new(),
                        ),
                        Err(TrainingError::RunLockContended)
                    ));
                }
                other => panic!("unsupported K child mode {other}"),
            }
            return;
        }

        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = k_config(&fixture, 2, 2_000_000_000);
        let order = identity.data_order_identity();
        let validation_order = identity.validation_order_identity();
        let train_batches = || VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
        let validation_batches = || {
            VecBatchSource::for_split(
                batches(&fixture, "validation", &tokenizer),
                validation_order,
                xynoos_data::Split::Validation,
            )
        };
        let exe = std::env::current_exe().unwrap();

        let control_root = root("k-finalization-control");
        let mut control = Trainer::new(
            &control_root,
            identity.clone(),
            config,
            &tokenizer,
            train_batches(),
            StopToken::new(),
        )
        .unwrap();
        let mut control_validation = validation_batches();
        let control_report = control.run(Some(&mut control_validation)).unwrap();
        let expected_state = state_bits(&control);
        let expected_validation_tokens = control_report.counters.validation_supervised_tokens;
        let expected_parameter_sha256 = hex(&parameter_identity_sha256(control.model()).unwrap());
        let expected_parameter_digest = parameter_identity_sha256(control.model()).unwrap();
        let expected_loss = control.final_validation.as_ref().unwrap()["event"]["loss"]
            .as_f64()
            .unwrap()
            .to_bits();
        assert_eq!(control_report.stop_reason, StopReason::ScheduleComplete);
        assert_eq!(expected_state.2, 2);
        assert_eq!(
            final_validation_events(&control_root).len(),
            1,
            "the successful control must publish one final validation event"
        );
        drop(control);

        let interrupted_root = root("k-after-final-checkpoint");
        let (mut interrupted, mut gate) = k_gate_child(
            &exe,
            TEST_NAME,
            &interrupted_root,
            "interrupt",
            "after-final-checkpoint-before-validation",
        );
        k_release_child(
            &mut interrupted,
            &mut gate,
            "after-final-checkpoint-before-validation",
        );
        let interrupted_checkpoint =
            CheckpointCodec::load(&interrupted_root, &identity, config, &tokenizer).unwrap();
        assert_eq!(interrupted_checkpoint.optimizer_step, 2);
        assert_eq!(interrupted_checkpoint.counters.completed_updates, 2);
        assert_eq!(
            interrupted_checkpoint.counters.validation_supervised_tokens,
            expected_validation_tokens / 2
        );
        assert!(final_validation_events(&interrupted_root).is_empty());
        let work_before_lock_control =
            RunJournal::inspect(&interrupted_root, config.digest(&identity), config.limits())
                .unwrap()
                .cumulative_work;

        let (mut holder, mut holder_gate) = k_gate_child(
            &exe,
            TEST_NAME,
            &interrupted_root,
            "resume-holder",
            "after-resume-lock",
        );
        let mut contender = Command::new(&exe)
            .arg("--exact")
            .arg(TEST_NAME)
            .env("XYNOOS_K_CHILD_MODE", "resume-contender")
            .env("XYNOOS_K_CHILD_ROOT", &interrupted_root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        assert!(wait_child_bounded(&mut contender, "concurrent finalization resume").success());
        k_release_child(&mut holder, &mut holder_gate, "after-resume-lock");

        let mut recovered = Trainer::resume(
            &interrupted_root,
            identity.clone(),
            config,
            &tokenizer,
            train_batches(),
            StopToken::new(),
        )
        .unwrap();
        let mut recovered_validation = validation_batches();
        let recovered_report = recovered.run(Some(&mut recovered_validation)).unwrap();
        assert_eq!(recovered_report.stop_reason, StopReason::ScheduleComplete);
        assert_eq!(recovered_report.counters.completed_updates, 2);
        assert_eq!(
            recovered_report.counters.validation_supervised_tokens,
            expected_validation_tokens
        );
        assert_eq!(state_bits(&recovered), expected_state);
        assert_eq!(
            recovered.final_validation.as_ref().unwrap()["parameter_sha256"],
            expected_parameter_sha256
        );
        assert_eq!(
            recovered.final_validation.as_ref().unwrap()["event"]["loss"]
                .as_f64()
                .unwrap()
                .to_bits(),
            expected_loss,
            "recovery must evaluate the same committed model parameters deterministically"
        );
        assert_eq!(final_validation_events(&interrupted_root).len(), 1);
        let work_after_recovery =
            RunJournal::inspect(&interrupted_root, config.digest(&identity), config.limits())
                .unwrap()
                .cumulative_work;
        assert!(work_after_recovery > work_before_lock_control);

        drop(recovered);
        let mut duplicate = Trainer::resume(
            &interrupted_root,
            identity.clone(),
            config,
            &tokenizer,
            train_batches(),
            StopToken::new(),
        )
        .unwrap();
        let mut duplicate_validation = validation_batches();
        let duplicate_report = duplicate.run(Some(&mut duplicate_validation)).unwrap();
        assert_eq!(duplicate_report.stop_reason, StopReason::ScheduleComplete);
        assert_eq!(duplicate_report.counters.completed_updates, 2);
        assert_eq!(
            duplicate_report.counters.validation_supervised_tokens,
            expected_validation_tokens
        );
        assert_eq!(state_bits(&duplicate), expected_state);
        assert_eq!(final_validation_events(&interrupted_root).len(), 1);
        let final_checkpoint =
            CheckpointCodec::load(&interrupted_root, &identity, config, &tokenizer).unwrap();
        assert_eq!(final_checkpoint.optimizer_step, 2);
        assert_eq!(
            parameter_identity_sha256(duplicate.model()).unwrap(),
            expected_parameter_digest
        );
        let recovered_parameter_sha256 = parameter_identity_sha256(duplicate.model()).unwrap();
        drop(duplicate);

        for (label, boundary, expect_state, expect_event) in [
            (
                "k-during-final-validation",
                "during-final-validation",
                false,
                false,
            ),
            (
                "k-after-validation-state",
                "after-final-validation-state-before-event",
                true,
                false,
            ),
            (
                "k-after-validation-before-report",
                "after-final-validation-before-report",
                true,
                true,
            ),
        ] {
            let interrupted_root = root(label);
            let (mut child, mut gate) =
                k_gate_child(&exe, TEST_NAME, &interrupted_root, "interrupt", boundary);
            k_release_child(&mut child, &mut gate, boundary);
            assert_eq!(
                final_validation_path(&interrupted_root).is_file(),
                expect_state,
                "unexpected final-validation state at {boundary}"
            );
            assert_eq!(
                final_validation_events(&interrupted_root).len(),
                usize::from(expect_event),
                "unexpected final-validation event at {boundary}"
            );
            if boundary == "after-final-validation-before-report" {
                assert!(!interrupted_root.join("final-report.json").exists());
            }
            let work_before_resume =
                RunJournal::inspect(&interrupted_root, config.digest(&identity), config.limits())
                    .unwrap()
                    .cumulative_work;
            let mut recovered = Trainer::resume(
                &interrupted_root,
                identity.clone(),
                config,
                &tokenizer,
                train_batches(),
                StopToken::new(),
            )
            .unwrap();
            let mut validation = validation_batches();
            let report = recovered.run(Some(&mut validation)).unwrap();
            assert_eq!(report.stop_reason, StopReason::ScheduleComplete);
            assert_eq!(report.counters.completed_updates, 2);
            assert_eq!(
                report.counters.validation_supervised_tokens,
                expected_validation_tokens
            );
            assert_eq!(state_bits(&recovered), expected_state);
            assert_eq!(final_validation_events(&interrupted_root).len(), 1);
            let work_after_resume =
                RunJournal::inspect(&interrupted_root, config.digest(&identity), config.limits())
                    .unwrap()
                    .cumulative_work;
            assert!(work_after_resume > work_before_resume);
            if boundary == "after-final-validation-state-before-event" {
                assert!(work_after_resume - work_before_resume < ResourceLimits::MAX_WORK as u64);
            }
            assert_eq!(
                recovered.final_validation.as_ref().unwrap()["event"]["loss"]
                    .as_f64()
                    .unwrap()
                    .to_bits(),
                expected_loss
            );
            drop(recovered);
            fs::remove_dir_all(interrupted_root).unwrap();
        }

        let marker_path = final_validation_path(&interrupted_root);
        let valid_marker = fs::read(&marker_path).unwrap();
        let checkpoint =
            CheckpointCodec::load(&interrupted_root, &identity, config, &tokenizer).unwrap();
        let progress =
            RunJournal::inspect(&interrupted_root, config.digest(&identity), config.limits())
                .unwrap();
        fs::write(&marker_path, b"{\"schema_version\":1}").unwrap();
        assert_eq!(
            read_final_validation_state(
                &interrupted_root,
                &identity,
                config,
                &crate::config::experiment_id(&identity, config),
                checkpoint.digest,
                recovered_parameter_sha256,
                checkpoint.optimizer_step,
                checkpoint.counters.checkpoint_sequence,
                progress,
            )
            .unwrap_err(),
            TrainingError::Checkpoint("invalid_final_validation_state")
        );
        fs::remove_file(&marker_path).unwrap();
        let (records, _) = read_metrics_log(
            &interrupted_root.join("metrics.jsonl"),
            &crate::config::experiment_id(&identity, config),
        )
        .unwrap();
        assert_eq!(
            validate_final_validation_metrics(&records, None),
            Err(TrainingError::Checkpoint("final_validation_state_missing"))
        );
        fs::write(&marker_path, valid_marker).unwrap();
        let mut duplicate_records = records.clone();
        let final_event = duplicate_records
            .iter()
            .find(|record| record["final_validation"] == true)
            .unwrap()
            .clone();
        duplicate_records.push(final_event);
        let restored_state: Value =
            serde_json::from_slice(&fs::read(&marker_path).unwrap()).unwrap();
        assert_eq!(
            validate_final_validation_metrics(&duplicate_records, Some(&restored_state)),
            Err(TrainingError::Checkpoint(
                "duplicate_final_validation_event"
            ))
        );
        fs::remove_dir_all(interrupted_root).unwrap();
        fs::remove_dir_all(control_root).unwrap();
    }

    #[test]
    fn k_final_validation_work_exhaustion_never_publishes_success() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let high_config = k_config(&fixture, 2, 2_000_000_000);
        let order = identity.data_order_identity();
        let validation_order = identity.validation_order_identity();
        let train_batches = || VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
        let validation_batches = || {
            VecBatchSource::for_split(
                batches(&fixture, "validation", &tokenizer),
                validation_order,
                xynoos_data::Split::Validation,
            )
        };

        let baseline_root = root("k-finalization-work-baseline");
        let mut baseline = Trainer::new(
            &baseline_root,
            identity.clone(),
            high_config,
            &tokenizer,
            train_batches(),
            StopToken::new(),
        )
        .unwrap();
        let baseline_report = baseline.run(None).unwrap();
        assert_eq!(baseline_report.stop_reason, StopReason::ScheduleComplete);
        let baseline_work = RunJournal::inspect(
            &baseline_root,
            high_config.digest(&identity),
            high_config.limits(),
        )
        .unwrap()
        .cumulative_work;
        drop(baseline);
        fs::remove_dir_all(baseline_root).unwrap();

        let full_root = root("k-finalization-work-full");
        let mut full = Trainer::new(
            &full_root,
            identity.clone(),
            high_config,
            &tokenizer,
            train_batches(),
            StopToken::new(),
        )
        .unwrap();
        let mut full_validation = validation_batches();
        let full_report = full.run(Some(&mut full_validation)).unwrap();
        assert_eq!(full_report.stop_reason, StopReason::ScheduleComplete);
        let full_work = RunJournal::inspect(
            &full_root,
            high_config.digest(&identity),
            high_config.limits(),
        )
        .unwrap()
        .cumulative_work;
        assert!(full_work > baseline_work + FINAL_VALIDATION_STATE_IO_WORK);
        drop(full);
        fs::remove_dir_all(full_root).unwrap();

        let validation_work = full_work
            .checked_sub(baseline_work)
            .and_then(|work| work.checked_sub(FINAL_VALIDATION_STATE_IO_WORK))
            .expect("complete validation work includes its state-publication allowance");
        let work_limit = baseline_work
            .checked_add(validation_work)
            .expect("bounded finalization work limit");
        let limited_config = k_config(&fixture, 2, work_limit);
        let limited_root = root("k-finalization-work-exhausted");
        let mut limited = Trainer::new(
            &limited_root,
            identity.clone(),
            limited_config,
            &tokenizer,
            train_batches(),
            StopToken::new(),
        )
        .unwrap();
        let mut limited_validation = validation_batches();
        let report = limited.run(Some(&mut limited_validation)).unwrap();
        assert_eq!(report.stop_reason, StopReason::CumulativeWorkLimit);
        assert_eq!(report.counters.completed_updates, 2);
        assert!(limited.final_validation.is_none());
        assert!(!final_validation_path(&limited_root).exists());
        assert!(final_validation_events(&limited_root).is_empty());
        let progress = RunJournal::inspect(
            &limited_root,
            limited_config.digest(&identity),
            limited_config.limits(),
        )
        .unwrap();
        assert_eq!(progress.cumulative_work, work_limit);
        assert_eq!(progress.attempted_updates, 2);
        assert_eq!(
            progress.checkpoint_sequence,
            report.counters.checkpoint_sequence
        );
        let final_report: Value =
            serde_json::from_slice(&fs::read(limited_root.join("final-report.json")).unwrap())
                .unwrap();
        assert_eq!(final_report["stop_reason"], "cumulative_work_limit");
        assert_eq!(final_report["final_validation"], Value::Null);
        fs::remove_dir_all(limited_root).unwrap();
    }

    #[test]
    fn objective_a_runs_bounded_updates_and_reports_heldout_learning_metrics() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2)
            .with_validation_limits(
                crate::EvaluationLimits::new(2, 4_096, 250_000_000, 4 << 20, 32).unwrap(),
            )
            .unwrap();
        let train_order = identity.data_order_identity();
        let validation_order = identity.validation_order_identity();
        let preparation_start = Instant::now();
        let train_batches = batches(&fixture, "train", &tokenizer);
        let heldout = batches(&fixture, "validation", &tokenizer);
        let fixture_preparation = preparation_start.elapsed();
        let train_source = VecBatchSource::new(train_batches, train_order);
        let mut validation_source = VecBatchSource::for_split(
            copy_batches(&heldout),
            validation_order,
            xynoos_data::Split::Validation,
        );
        let root = root("objective-a");
        let orphan = root.join(".xyckpt-orphan.tmp");
        fs::write(&orphan, b"interrupted checkpoint").unwrap();
        let mut trainer = Trainer::new(
            &root,
            identity.clone(),
            config,
            &tokenizer,
            train_source,
            StopToken::new(),
        )
        .unwrap();
        assert!(!orphan.exists());
        let ledger_baseline = trainer.model().parameters().accounted_bytes();
        let before = mean_loss(trainer.model(), &heldout);
        let parameter_id = trainer.model().inventory().next().unwrap().1;
        let before_parameter: Vec<u32> = trainer
            .model()
            .parameters()
            .value(parameter_id)
            .unwrap()
            .data()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let report = trainer.run(Some(&mut validation_source)).unwrap();
        let after = mean_loss(trainer.model(), &heldout);
        let after_parameter: Vec<u32> = trainer
            .model()
            .parameters()
            .value(parameter_id)
            .unwrap()
            .data()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(report.stop_reason, StopReason::ScheduleComplete);
        assert_eq!(report.counters.completed_updates, 2);
        assert_eq!(report.counters.committed_cursor, 2);
        assert_eq!(report.counters.committed_consumed_tokens, 64);
        assert_eq!(report.counters.committed_supervised_tokens, 64);
        assert_eq!(report.counters.validation_supervised_tokens, 128);
        assert_ne!(
            before_parameter, after_parameter,
            "the tied embedding Transformer parameter must update"
        );
        assert!(
            trainer
                .optimizer()
                .first_moment(0)
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(
            trainer
                .optimizer()
                .second_moment(0)
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(before.is_finite() && after.is_finite());
        assert!(report.owned_memory_peak_bytes <= config.limits().owned_memory_bytes());
        assert!(report.autograd_ledger_peak_bytes <= config.autograd_limits().max_bytes());
        assert_eq!(
            report.charged_owned_current_bytes,
            config.memory().persistent_bytes()
        );
        assert_eq!(report.autograd_ledger_current_bytes, ledger_baseline);
        println!(
            "TASK006 ObjectiveA fixture={} sha256={} train_rows=2 validation_rows=2 fixture_preparation_ms={:.6} fixture_preparation_samples=4 updates={} heldout_mean_loss_before={before:.9} after={after:.9} delta={:.9} supervised_tokens={} tokens_per_second={:.3} memory_owned_peak={} memory_owned_current={} autograd_ledger_peak={} autograd_ledger_current={} process_vm_hwm={:?} timings={}",
            fixture["fixture_id"],
            hex(&Sha256::digest(FIXTURE.as_bytes())),
            fixture_preparation.as_secs_f64() * 1000.0,
            report.counters.completed_updates,
            after - before,
            report.counters.committed_supervised_tokens,
            report.supervised_tokens_per_second,
            report.owned_memory_peak_bytes,
            report.charged_owned_current_bytes,
            report.autograd_ledger_peak_bytes,
            report.autograd_ledger_current_bytes,
            report.process_vm_hwm_bytes,
            report.timings,
        );
        let final_report: Value =
            serde_json::from_slice(&fs::read(root.join("final-report.json")).unwrap()).unwrap();
        assert_eq!(final_report["stop_reason"], "schedule_complete");
        assert_eq!(final_report["counters"]["completed_updates"], 2);
        let handoff: Value =
            serde_json::from_slice(&fs::read(root.join("handoff.json")).unwrap()).unwrap();
        assert_eq!(handoff["budget"]["max_updates"], 2);
        assert_eq!(
            handoff["budget"]["active_runtime_cap_ns"],
            config.limits().max_runtime().as_nanos() as u64
        );
        let logs = fs::read_to_string(root.join("metrics.jsonl")).unwrap();
        assert!(logs.lines().any(|line| {
            serde_json::from_str::<Value>(line)
                .is_ok_and(|record| record["type"] == "optimizer_update")
        }));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn objective_a_initial_baseline_covers_train_validation_and_locked_test() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let source_identity = crate::attest_source_checkout(
            Path::new(env!("CARGO_MANIFEST_DIR")),
            crate::SOURCE_REPOSITORY_ID,
            env!("XYNOOS_BUILD_SOURCE_REVISION"),
        )
        .unwrap();
        let splits = &fixture["split_sha256"];
        let identity = RunIdentity::new(
            source_identity.revision().to_owned(),
            true,
            fixture["fixture_id"].as_str().unwrap().to_owned(),
            Sha256::digest(FIXTURE.as_bytes()).into(),
            digest(splits["train"].as_str().unwrap()),
            digest(splits["validation"].as_str().unwrap()),
            digest(splits["test"].as_str().unwrap()),
            "task006-objective-a-v1".to_owned(),
            tokenizer.algorithm().to_owned(),
            digest(fixture["tokenizer_artifact_sha256"].as_str().unwrap()),
            292,
            digest(fixture["data_order_identity_sha256"].as_str().unwrap()),
            digest(
                fixture["validation_order_identity_sha256"]
                    .as_str()
                    .unwrap(),
            ),
        );
        let model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            &tokenizer,
            fixture["model_seed"].as_u64().unwrap(),
            ResourceLimits::default(),
        )
        .unwrap();
        let limits = |batches| {
            crate::EvaluationLimits::new(batches, batches * 32, 250_000_000, 4 << 20, 32).unwrap()
        };
        let train = crate::evaluate_batches(
            &model,
            &tokenizer,
            &identity,
            crate::EvaluationStage::InitialBaseline,
            VecBatchSource::for_split(
                batches(&fixture, "train", &tokenizer),
                identity.data_order_identity(),
                xynoos_data::Split::Train,
            ),
            limits(2),
        )
        .unwrap();
        let validation = crate::evaluate_batches(
            &model,
            &tokenizer,
            &identity,
            crate::EvaluationStage::InitialBaseline,
            VecBatchSource::for_split(
                batches(&fixture, "validation", &tokenizer),
                identity.validation_order_identity(),
                xynoos_data::Split::Validation,
            ),
            limits(2),
        )
        .unwrap();
        let mut test_order = Sha256::new();
        test_order.update(b"XYNOOS-TASK006-OBJECTIVE-A-TEST-ORDER-V1\0");
        for row in fixture["sample_order"]["test"].as_array().unwrap() {
            test_order.update(row.as_str().unwrap().as_bytes());
        }
        let test = crate::evaluate_batches(
            &model,
            &tokenizer,
            &identity,
            crate::EvaluationStage::InitialBaseline,
            VecBatchSource::for_split(
                batches(&fixture, "test", &tokenizer),
                test_order.finalize().into(),
                xynoos_data::Split::Test,
            ),
            limits(2),
        )
        .unwrap();

        assert_eq!(train.batch_count, 2);
        assert_eq!(validation.batch_count, 2);
        assert_eq!(test.batch_count, 2);
        assert_eq!(train.supervised_tokens, 64);
        assert_eq!(validation.supervised_tokens, 64);
        assert_eq!(test.supervised_tokens, 64);
        assert!(train.mean_loss.unwrap().is_finite());
        assert!(validation.mean_loss.unwrap().is_finite());
        assert!(test.mean_loss.unwrap().is_finite());
        assert!(!train.test_access && !validation.test_access && test.test_access);
        assert_eq!(train.model_state_sha256, validation.model_state_sha256);
        assert_eq!(validation.model_state_sha256, test.model_state_sha256);
        println!("TASK006_D1_BASELINE train={}", train.to_json());
        println!("TASK006_D1_BASELINE validation={}", validation.to_json());
        println!("TASK006_D1_BASELINE test_access={}", test.to_json());
    }

    #[test]
    fn objective_a_v2_manifest_baseline_covers_all_task_rows() {
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dataset_root = repository.join("../../datasets/task006-objective-a-v2");
        let dataset = ManifestValidator::open(&dataset_root, DatasetLimits::MAX).unwrap();
        let fitted = dataset
            .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
            .unwrap();
        let stream = StreamConfig {
            batch: BatchConfig::per_document(32, 1),
            boundaries: Boundaries {
                bos: true,
                eos: true,
            },
            tokenizer_limits: TokenizerLimits::MAX,
        };
        let train_order = dataset
            .fitted_batches(Split::Train, &fitted, stream)
            .unwrap()
            .order_identity();
        let validation_order = dataset
            .fitted_batches(Split::Validation, &fitted, stream)
            .unwrap()
            .order_identity();
        let source_identity = crate::attest_source_checkout(
            &repository,
            crate::SOURCE_REPOSITORY_ID,
            env!("XYNOOS_BUILD_SOURCE_REVISION"),
        )
        .unwrap();
        let identity = RunIdentity::from_standard_dataset(
            source_identity,
            &dataset,
            fitted.model(),
            train_order,
            validation_order,
        )
        .unwrap();
        let model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            fitted.model(),
            107,
            ResourceLimits::default(),
        )
        .unwrap();
        let limits =
            crate::EvaluationLimits::new(64, 2048, 8_000_000_000, 64 * 1024 * 1024, 32).unwrap();
        let reports = [
            crate::evaluate_standard_dataset_split(
                &model,
                &dataset,
                &fitted,
                &identity,
                crate::EvaluationStage::InitialBaseline,
                Split::Train,
                stream,
                limits,
            )
            .unwrap(),
            crate::evaluate_standard_dataset_split(
                &model,
                &dataset,
                &fitted,
                &identity,
                crate::EvaluationStage::InitialBaseline,
                Split::Validation,
                stream,
                limits,
            )
            .unwrap(),
            crate::evaluate_standard_dataset_split(
                &model,
                &dataset,
                &fitted,
                &identity,
                crate::EvaluationStage::InitialBaseline,
                Split::Test,
                stream,
                limits,
            )
            .unwrap(),
        ];
        for (report, split, batches, targets, mean_loss) in [
            (&reports[0], Split::Train, 24, 768, 5.696532328923543),
            (&reports[1], Split::Validation, 12, 384, 5.704625407854716),
            (&reports[2], Split::Test, 12, 384, 5.697565952936809),
        ] {
            assert_eq!(report.split, split);
            assert_eq!(report.batch_count, batches);
            assert_eq!(report.supervised_tokens, targets);
            assert_eq!(report.mean_loss, Some(mean_loss));
            assert!(report.coverage_complete);
            assert!(report.all_evaluated_losses_finite);
            assert!(report.mean_loss.unwrap().is_finite());
        }
        assert!(!reports[0].test_access && !reports[1].test_access);
        assert!(reports[2].test_access);
        assert_eq!(reports[0].model_parameter_count, 914_400);
        assert_eq!(
            reports[0].dataset_manifest_sha256,
            "b3574cbcd769359ae4fc7ec4ff3f4df4f8fc5351cb004944826f87f9c38cfac1"
        );
        assert_eq!(
            reports[0].tokenizer_artifact_sha256,
            "a5a6e350d0863af2a41aeae9a73a6e07d304513f243d293c79e91eb61f39bd09"
        );
        assert_eq!(reports[0].model_state_sha256, reports[1].model_state_sha256);
        assert_eq!(reports[1].model_state_sha256, reports[2].model_state_sha256);
        assert_eq!(
            reports[0].model_state_sha256,
            "470fb79f5ec91c7e805115c19b90cb198586ff760b03ed7fafe4742f19f57a44"
        );
        for (label, report) in [
            ("train", &reports[0]),
            ("validation", &reports[1]),
            ("locked_test_accessed", &reports[2]),
        ] {
            println!(
                "TASK006_D1_OBJECTIVE_A_V2_BASELINE {label}={}",
                report.to_json()
            );
        }
    }

    #[test]
    fn objective_a_v2_answer_bearing_baseline_matches_audit_position_fixture() {
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dataset_root = repository.join("../../datasets/task006-objective-a-v2");
        let dataset = ManifestValidator::open(&dataset_root, DatasetLimits::MAX).unwrap();
        let audit: Value = serde_json::from_slice(
            &fs::read(repository.join("../../tools/fixtures/task006-objective-a-v2-audit.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(audit["dataset_id"], dataset.manifest().dataset_id);
        assert_eq!(audit["manifest_sha256"], hex(&dataset.manifest_sha256()));
        assert_eq!(
            audit["answer_start_bpe_boundary_unaligned_document_ids"]
                .as_array()
                .unwrap()
                .len(),
            8,
            "the answer-bearing metric must preserve the known partial-token limitation"
        );

        let fitted = dataset
            .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
            .unwrap();
        let stream = StreamConfig {
            batch: BatchConfig::per_document(32, 1),
            boundaries: Boundaries {
                bos: true,
                eos: true,
            },
            tokenizer_limits: TokenizerLimits::MAX,
        };
        let orders = [Split::Train, Split::Validation, Split::Test].map(|split| {
            dataset
                .fitted_batches(split, &fitted, stream)
                .unwrap()
                .order_identity()
        });
        let source_identity = crate::attest_source_checkout(
            &repository,
            crate::SOURCE_REPOSITORY_ID,
            env!("XYNOOS_BUILD_SOURCE_REVISION"),
        )
        .unwrap();
        let identity = RunIdentity::from_standard_dataset(
            source_identity,
            &dataset,
            fitted.model(),
            orders[0],
            orders[1],
        )
        .unwrap();
        let model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            fitted.model(),
            107,
            ResourceLimits::default(),
        )
        .unwrap();
        let limits =
            crate::EvaluationLimits::new(64, 2048, 8_000_000_000, 64 * 1024 * 1024, 32).unwrap();
        let reports = [Split::Train, Split::Validation, Split::Test].map(|split| {
            let batches =
                objective_a_v2_answer_bearing_batches(&dataset, fitted.model(), split, &audit);
            crate::evaluate_batches(
                &model,
                fitted.model(),
                &identity,
                crate::EvaluationStage::InitialBaseline,
                VecBatchSource::for_split(
                    batches,
                    orders[match split {
                        Split::Train => 0,
                        Split::Validation => 1,
                        Split::Test => 2,
                    }],
                    split,
                ),
                limits,
            )
            .unwrap()
        });

        for (report, split, batches, consumed) in [
            (&reports[0], Split::Train, 24, 768),
            (&reports[1], Split::Validation, 12, 384),
            (&reports[2], Split::Test, 12, 384),
        ] {
            let split_name = match split {
                Split::Train => "train",
                Split::Validation => "validation",
                Split::Test => "test",
            };
            let expected_supervised = audit["answer_bearing_supervised_targets_by_split"]
                [split_name]
                .as_u64()
                .unwrap();
            assert_eq!(report.split, split);
            assert_eq!(report.batch_count, batches);
            assert_eq!(report.consumed_tokens, consumed);
            assert_eq!(report.supervised_tokens, expected_supervised);
            assert!(report.supervised_tokens > 0);
            assert!(report.supervised_tokens < report.consumed_tokens);
            assert!(report.coverage_complete);
            assert!(report.all_evaluated_losses_finite);
            assert!(report.mean_loss.unwrap().is_finite());
        }
        assert!(!reports[0].test_access && !reports[1].test_access);
        assert!(reports[2].test_access);
        assert_eq!(reports[0].model_state_sha256, reports[1].model_state_sha256);
        assert_eq!(reports[1].model_state_sha256, reports[2].model_state_sha256);
        for (split, report) in [
            ("train", &reports[0]),
            ("validation", &reports[1]),
            ("locked_test_accessed", &reports[2]),
        ] {
            println!(
                "TASK006_D1_ANSWER_BEARING_BASELINE {split}={}",
                report.to_json()
            );
        }
    }

    #[test]
    fn objective_a_v3_manifest_unchanged_weight_baseline() {
        // Deterministic unchanged-weight Objective A evaluation only. This is
        // a software baseline, not a TASK 006-D training run.
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dataset_root = repository.join("../../datasets/task006-objective-a-v3");
        let audit: Value = serde_json::from_slice(
            &fs::read(repository.join("../../tools/fixtures/task006-objective-a-v3-audit.json"))
                .unwrap(),
        )
        .unwrap();
        let memory =
            TrainingMemoryPlan::candidate(4 * 1024 * 1024, ResourceLimits::MAX_BYTES).unwrap();
        let per_stream_dataset_bytes = memory.dataset_buffer_bytes() / 2;
        let document_bytes = (per_stream_dataset_bytes / 2).max(1);
        let stream_buffer = per_stream_dataset_bytes - document_bytes;
        let mut data_limits = DatasetLimits::MAX;
        data_limits.metadata_bytes = memory.dataset_metadata_bytes();
        data_limits.document_bytes = document_bytes;
        data_limits.reader_bytes = memory.reader_buffer_bytes() / 2;
        data_limits.token_buffer_bytes = stream_buffer;
        data_limits.sequence_length = 16;
        data_limits.batch_size = 2;
        data_limits.batch_positions = 32;
        let dataset = ManifestValidator::open(&dataset_root, data_limits).unwrap();
        assert_eq!(dataset.records().len(), 60);
        assert_eq!(audit["dataset_id"], dataset.manifest().dataset_id);
        assert_eq!(audit["manifest_sha256"], hex(&dataset.manifest_sha256()));
        assert_eq!(audit["cross_split_near_duplicate_pair_count"], 0);
        assert!(
            audit["template_overlap_between_splits"]
                .as_object()
                .unwrap()
                .values()
                .all(|value| value.as_array().unwrap().is_empty())
        );
        assert!(
            audit["heldout_input_combination_overlap"]
                .as_object()
                .unwrap()
                .values()
                .all(|value| value.as_array().unwrap().is_empty())
        );

        let fitted = dataset
            .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
            .unwrap();
        let stream = StreamConfig {
            batch: BatchConfig {
                sequence_length: 16,
                stride: 16,
                batch_size: 2,
                tail: Tail::Pad,
                pad_final_batch: false,
            },
            boundaries: Boundaries {
                bos: true,
                eos: true,
            },
            tokenizer_limits: TokenizerLimits::MAX,
        };
        let orders = [Split::Train, Split::Validation, Split::Test].map(|split| {
            dataset
                .fitted_batches(split, &fitted, stream)
                .unwrap()
                .order_identity()
        });
        let source_identity = crate::attest_source_checkout(
            &repository,
            crate::SOURCE_REPOSITORY_ID,
            env!("XYNOOS_BUILD_SOURCE_REVISION"),
        )
        .unwrap();
        let identity = RunIdentity::from_standard_dataset(
            source_identity,
            &dataset,
            fitted.model(),
            orders[0],
            orders[1],
        )
        .unwrap();
        let initial_model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            fitted.model(),
            107,
            ResourceLimits::default(),
        )
        .unwrap();
        assert_eq!(initial_model.parameter_count(), 914_400);
        let full_limits =
            crate::EvaluationLimits::new(32, 512, 8_000_000_000, 4 * 1024 * 1024, 32).unwrap();
        let full_train = crate::evaluate_standard_dataset_split(
            &initial_model,
            &dataset,
            &fitted,
            &identity,
            crate::EvaluationStage::InitialBaseline,
            Split::Train,
            stream,
            full_limits,
        )
        .unwrap();
        let full_validation = crate::evaluate_standard_dataset_split(
            &initial_model,
            &dataset,
            &fitted,
            &identity,
            crate::EvaluationStage::InitialBaseline,
            Split::Validation,
            stream,
            full_limits,
        )
        .unwrap();
        assert_eq!(full_train.batch_count, 12);
        assert_eq!(full_validation.batch_count, 9);
        assert_eq!(full_train.supervised_tokens, 197);
        assert_eq!(full_validation.supervised_tokens, 199);
        assert!(!full_train.test_access && !full_validation.test_access);
        assert_eq!(
            full_train.model_state_sha256,
            full_validation.model_state_sha256
        );
        let full_test = crate::evaluate_standard_dataset_split(
            &initial_model,
            &dataset,
            &fitted,
            &identity,
            crate::EvaluationStage::InitialBaseline,
            Split::Test,
            stream,
            full_limits,
        )
        .unwrap();
        assert_eq!(full_test.batch_count, 9);
        assert_eq!(full_test.supervised_tokens, 172);
        assert!(full_test.test_access && full_test.coverage_complete);
        assert_eq!(full_train.model_state_sha256, full_test.model_state_sha256);

        let answer_limits =
            crate::EvaluationLimits::new(32, 512, 8_000_000_000, 4 * 1024 * 1024, 32).unwrap();
        let answer_validation = crate::evaluate_batches(
            &initial_model,
            fitted.model(),
            &identity,
            crate::EvaluationStage::InitialBaseline,
            VecBatchSource::for_split(
                objective_a_v3_answer_bearing_batches(
                    &dataset,
                    fitted.model(),
                    Split::Validation,
                    &audit,
                ),
                orders[1],
                Split::Validation,
            ),
            answer_limits,
        )
        .unwrap();
        let answer_test_baseline = crate::evaluate_batches(
            &initial_model,
            fitted.model(),
            &identity,
            crate::EvaluationStage::InitialBaseline,
            VecBatchSource::for_split(
                objective_a_v3_answer_bearing_batches(
                    &dataset,
                    fitted.model(),
                    Split::Test,
                    &audit,
                ),
                orders[2],
                Split::Test,
            ),
            answer_limits,
        )
        .unwrap();
        assert_eq!(answer_validation.batch_count, 9);
        assert_eq!(answer_validation.supervised_tokens, 28);
        assert!(answer_validation.coverage_complete && !answer_validation.test_access);
        assert_eq!(answer_test_baseline.batch_count, 9);
        assert_eq!(answer_test_baseline.supervised_tokens, 27);
        assert!(answer_test_baseline.coverage_complete && answer_test_baseline.test_access);
        assert_eq!(
            full_train.model_state_sha256,
            answer_test_baseline.model_state_sha256
        );
        println!(
            "TASK006_D1_OBJECTIVE_A_V3_BASELINE train={}",
            full_train.to_json()
        );
        println!(
            "TASK006_D1_OBJECTIVE_A_V3_BASELINE validation={}",
            full_validation.to_json()
        );
        println!(
            "TASK006_D1_OBJECTIVE_A_V3_BASELINE locked_test={}",
            full_test.to_json()
        );
        println!(
            "TASK006_D1_OBJECTIVE_A_V3_ANSWER_BASELINE validation={}",
            answer_validation.to_json()
        );
        println!(
            "TASK006_D1_OBJECTIVE_A_V3_ANSWER_BASELINE locked_test={}",
            answer_test_baseline.to_json()
        );

        let baseline_work = u128::from(full_train.total_forward_work)
            + u128::from(full_validation.total_forward_work)
            + u128::from(full_test.total_forward_work)
            + u128::from(answer_validation.total_forward_work)
            + u128::from(answer_test_baseline.total_forward_work);
        assert!(baseline_work <= 8_000_000_000);
        println!("TASK006_D1_OBJECTIVE_A_V3_BASELINE total_evaluation_work={baseline_work}");
    }

    #[test]
    fn objective_a_v3_manifest_runs_two_bounded_trainer_updates() {
        // This checks native data-to-update plumbing only; two updates do
        // not establish scientific sufficiency or a TASK 006-D experiment.
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dataset_root = repository.join("../../datasets/task006-objective-a-v3");
        let memory =
            TrainingMemoryPlan::candidate(4 * 1024 * 1024, ResourceLimits::MAX_BYTES).unwrap();
        let per_stream_dataset_bytes = memory.dataset_buffer_bytes() / 2;
        let document_bytes = (per_stream_dataset_bytes / 2).max(1);
        let stream_buffer = per_stream_dataset_bytes - document_bytes;
        let mut data_limits = DatasetLimits::MAX;
        data_limits.metadata_bytes = memory.dataset_metadata_bytes();
        data_limits.document_bytes = document_bytes;
        data_limits.reader_bytes = memory.reader_buffer_bytes() / 2;
        data_limits.token_buffer_bytes = stream_buffer;
        data_limits.sequence_length = 32;
        data_limits.batch_size = 1;
        data_limits.batch_positions = 32;
        let dataset = ManifestValidator::open(&dataset_root, data_limits).unwrap();
        let fitted = dataset
            .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
            .unwrap();
        let stream = StreamConfig {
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
        let train_order = dataset
            .fitted_batches(Split::Train, &fitted, stream)
            .unwrap()
            .order_identity();
        let validation_order = dataset
            .fitted_batches(Split::Validation, &fitted, stream)
            .unwrap()
            .order_identity();
        let source_identity = crate::attest_source_checkout(
            &repository,
            crate::SOURCE_REPOSITORY_ID,
            env!("XYNOOS_BUILD_SOURCE_REVISION"),
        )
        .unwrap();
        let identity = RunIdentity::from_standard_dataset(
            source_identity,
            &dataset,
            fitted.model(),
            train_order,
            validation_order,
        )
        .unwrap();
        let limits = RunLimits::new(
            1,
            2,
            64,
            64,
            8_000_000_000,
            ResourceLimits::MAX_BYTES,
            Duration::from_secs(120),
            Duration::from_secs(90),
            1,
            1,
        )
        .unwrap();
        let config = TrainingConfig::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.01).unwrap(),
            LinearWarmupDecay::new(2, 0, 1e-3, 1e-4).unwrap(),
            limits,
            memory,
            ResourceLimits::default(),
            Some(1.0),
            107,
        )
        .unwrap()
        .with_validation_limits(
            crate::EvaluationLimits::new(1, 1024, 250_000_000, 4 * 1024 * 1024, 32).unwrap(),
        )
        .unwrap();

        let mut expected_source = dataset
            .fitted_batches(Split::Train, &fitted, stream)
            .unwrap();
        let mut expected_consumed = 0_u64;
        let mut expected_supervised = 0_u64;
        for _ in 0..2 {
            let batch = expected_source.next_batch().unwrap().unwrap();
            assert_eq!(batch.shape(), [1, 32]);
            let (consumed, supervised) = count_batch(&batch).unwrap();
            expected_consumed += consumed;
            expected_supervised += supervised;
        }
        let train = dataset
            .fitted_batches(Split::Train, &fitted, stream)
            .unwrap();
        let mut validation = dataset
            .fitted_batches(Split::Validation, &fitted, stream)
            .unwrap();
        let root = root("objective-a-v3-smoke");
        let mut trainer = Trainer::new(
            &root,
            identity,
            config,
            fitted.model(),
            train,
            StopToken::new(),
        )
        .unwrap();
        let parameter_id = trainer.model().inventory().next().unwrap().1;
        let before: Vec<u32> = trainer
            .model()
            .parameters()
            .value(parameter_id)
            .unwrap()
            .data()
            .iter()
            .map(|value| value.to_bits())
            .collect();

        let report = trainer.run(Some(&mut validation)).unwrap();

        let after: Vec<u32> = trainer
            .model()
            .parameters()
            .value(parameter_id)
            .unwrap()
            .data()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(report.stop_reason, StopReason::ScheduleComplete);
        assert_eq!(report.counters.completed_updates, 2);
        assert_eq!(report.counters.committed_cursor, 2);
        assert_eq!(report.counters.committed_consumed_tokens, expected_consumed);
        assert_eq!(
            report.counters.committed_supervised_tokens,
            expected_supervised
        );
        assert!(report.counters.committed_consumed_tokens <= 64);
        assert!(report.counters.committed_supervised_tokens > 0);
        assert!(report.counters.validation_supervised_tokens > 0);
        assert_eq!(trainer.optimizer().step_count(), 2);
        assert!(report.last_loss.is_some_and(f64::is_finite));
        assert_ne!(
            before, after,
            "manifest-backed updates must change parameters"
        );
        let metrics = fs::read_to_string(root.join("metrics.jsonl")).unwrap();
        assert_eq!(
            metrics
                .lines()
                .filter(|line| line.contains("\"type\":\"validation\""))
                .count(),
            2
        );
        assert!(metrics.contains("\"test_access\":false"));
        assert!(!metrics.contains("\"test_access\":true"));
        assert!(root.join("checkpoint.xyckpt").is_file());
        assert!(report.counters.cumulative_work <= 8_000_000_000);
        println!(
            "TASK006_D1_V3_TRAINER_SMOKE updates={} consumed_tokens={} supervised_tokens={} validation_tokens={} cumulative_work={} cumulative_runtime_ns={} owned_peak_bytes={} autograd_peak_bytes={} process_vm_hwm_bytes={:?}",
            report.counters.completed_updates,
            report.counters.committed_consumed_tokens,
            report.counters.committed_supervised_tokens,
            report.counters.validation_supervised_tokens,
            report.counters.cumulative_work,
            report.counters.cumulative_runtime_ns,
            report.owned_memory_peak_bytes,
            report.autograd_ledger_peak_bytes,
            report.process_vm_hwm_bytes,
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn objective_a_v2_manifest_runs_two_bounded_trainer_updates() {
        // This is an integration check for the native manifest-backed path,
        // not evidence that two updates are scientifically sufficient.
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dataset_root = repository.join("../../datasets/task006-objective-a-v2");
        let memory =
            TrainingMemoryPlan::candidate(4 * 1024 * 1024, ResourceLimits::MAX_BYTES).unwrap();
        let mut data_limits = DatasetLimits::MAX;
        let per_stream_dataset_bytes = memory.dataset_buffer_bytes() / 2;
        let document_bytes = (per_stream_dataset_bytes / 2).max(1);
        let stream_buffer = per_stream_dataset_bytes - document_bytes;
        data_limits.metadata_bytes = memory.dataset_metadata_bytes();
        data_limits.document_bytes = document_bytes;
        data_limits.reader_bytes = memory.reader_buffer_bytes() / 2;
        data_limits.token_buffer_bytes = stream_buffer;
        data_limits.sequence_length = 32;
        data_limits.batch_size = 1;
        data_limits.batch_positions = 32;
        let dataset = ManifestValidator::open(&dataset_root, data_limits).unwrap();
        let fitted = dataset
            .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
            .unwrap();
        let stream = StreamConfig {
            batch: BatchConfig::per_document(32, 1),
            boundaries: Boundaries {
                bos: true,
                eos: true,
            },
            tokenizer_limits: TokenizerLimits::MAX,
        };
        let train_order = dataset
            .fitted_batches(Split::Train, &fitted, stream)
            .unwrap()
            .order_identity();
        let validation_order = dataset
            .fitted_batches(Split::Validation, &fitted, stream)
            .unwrap()
            .order_identity();
        let source_identity = crate::attest_source_checkout(
            &repository,
            crate::SOURCE_REPOSITORY_ID,
            env!("XYNOOS_BUILD_SOURCE_REVISION"),
        )
        .unwrap();
        let identity = RunIdentity::from_standard_dataset(
            source_identity,
            &dataset,
            fitted.model(),
            train_order,
            validation_order,
        )
        .unwrap();
        let limits = RunLimits::new(
            1,
            2,
            64,
            64,
            8_000_000_000,
            ResourceLimits::MAX_BYTES,
            Duration::from_secs(120),
            Duration::from_secs(90),
            1,
            1,
        )
        .unwrap();
        let config = TrainingConfig::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.01).unwrap(),
            LinearWarmupDecay::new(2, 0, 1e-3, 1e-4).unwrap(),
            limits,
            memory,
            ResourceLimits::default(),
            Some(1.0),
            107,
        )
        .unwrap()
        .with_validation_limits(
            crate::EvaluationLimits::new(1, 1024, 250_000_000, 4 * 1024 * 1024, 32).unwrap(),
        )
        .unwrap();
        let train = dataset
            .fitted_batches(Split::Train, &fitted, stream)
            .unwrap();
        let mut validation = dataset
            .fitted_batches(Split::Validation, &fitted, stream)
            .unwrap();
        let root = root("objective-a-v2-smoke");
        let mut trainer = Trainer::new(
            &root,
            identity,
            config,
            fitted.model(),
            train,
            StopToken::new(),
        )
        .unwrap();
        let parameter_id = trainer.model().inventory().next().unwrap().1;
        let before: Vec<u32> = trainer
            .model()
            .parameters()
            .value(parameter_id)
            .unwrap()
            .data()
            .iter()
            .map(|value| value.to_bits())
            .collect();

        let report = trainer.run(Some(&mut validation)).unwrap();

        let after: Vec<u32> = trainer
            .model()
            .parameters()
            .value(parameter_id)
            .unwrap()
            .data()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(report.stop_reason, StopReason::ScheduleComplete);
        assert_eq!(report.counters.completed_updates, 2);
        assert_eq!(report.counters.committed_cursor, 2);
        assert_eq!(report.counters.committed_consumed_tokens, 64);
        assert_eq!(report.counters.committed_supervised_tokens, 64);
        assert_eq!(report.counters.validation_supervised_tokens, 64);
        assert_eq!(trainer.optimizer().step_count(), 2);
        assert!(report.last_loss.is_some_and(f64::is_finite));
        assert_ne!(
            before, after,
            "the manifest-backed update must change parameters"
        );
        let metrics = fs::read_to_string(root.join("metrics.jsonl")).unwrap();
        assert_eq!(
            metrics
                .lines()
                .filter(|line| line.contains("\"type\":\"validation\""))
                .count(),
            2
        );
        assert!(metrics.contains("\"test_access\":false"));
        assert!(!metrics.contains("\"test_access\":true"));
        assert!(root.join("checkpoint.xyckpt").is_file());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn trainer_rejects_test_split_before_model_allocation() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let source = VecBatchSource::for_split(
            batches(&fixture, "test", &tokenizer),
            identity.data_order_identity(),
            xynoos_data::Split::Test,
        );
        let root = root("test-split-training-rejection");
        assert_eq!(
            Trainer::new(
                &root,
                identity,
                config(&fixture, 1, 2),
                &tokenizer,
                source,
                StopToken::new(),
            )
            .err(),
            Some(TrainingError::InvalidIdentity)
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn validation_stops_before_reading_when_attempt_runtime_is_exhausted() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let order = identity.data_order_identity();
        let validation_order = identity.validation_order_identity();
        let config = config(&fixture, 1, 2);
        let root = root("validation-attempt-runtime-limit");
        let mut trainer = Trainer::new(
            &root,
            identity.clone(),
            config,
            &tokenizer,
            VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
            StopToken::new(),
        )
        .unwrap();
        let mut validation = VecBatchSource::for_split(
            batches(&fixture, "validation", &tokenizer),
            validation_order,
            Split::Validation,
        );
        validation.seek_to(1).unwrap();
        trainer.attempt_started = Some(
            Instant::now()
                .checked_sub(trainer.config.limits().max_attempt_runtime() + Duration::from_secs(1))
                .unwrap(),
        );

        let error = trainer.validate_once(&mut validation, false).unwrap_err();

        assert_eq!(error, TrainingError::BudgetExhausted("attempt_runtime"));
        assert_eq!(
            budget_stop_reason(&error),
            Some(StopReason::AttemptRuntimeLimit)
        );
        assert_eq!(validation.cursor(), 1);
        assert_eq!(trainer.counters.validation_supervised_tokens, 0);
        drop(trainer);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn completed_schedule_reports_attempt_or_lineage_runtime_overrun() {
        assert_eq!(
            completion_runtime_stop_reason(
                Duration::from_secs(10).as_nanos() as u64,
                0,
                Duration::from_secs(10),
                Duration::from_secs(20),
            ),
            Some(StopReason::AttemptRuntimeLimit)
        );
        assert_eq!(
            completion_runtime_stop_reason(
                Duration::from_secs(2).as_nanos() as u64,
                Duration::from_secs(18).as_nanos() as u64,
                Duration::from_secs(10),
                Duration::from_secs(20),
            ),
            Some(StopReason::LineageRuntimeLimit)
        );
        assert_eq!(
            completion_runtime_stop_reason(
                Duration::from_secs(9).as_nanos() as u64,
                Duration::from_secs(10).as_nanos() as u64,
                Duration::from_secs(10),
                Duration::from_secs(20),
            ),
            None
        );
    }

    #[test]
    fn resume_rejects_valid_checkpoint_tail_mismatch_before_source_seek() {
        use std::{cell::Cell, rc::Rc};

        struct SeekTrackingSource {
            inner: VecBatchSource,
            seek_calls: Rc<Cell<usize>>,
        }

        impl BatchSource for SeekTrackingSource {
            fn next_batch(&mut self) -> Result<Option<Batch>> {
                self.inner.next_batch()
            }

            fn cursor(&self) -> u64 {
                self.inner.cursor()
            }

            fn seek_to(&mut self, cursor: u64) -> Result<()> {
                self.seek_calls.set(self.seek_calls.get() + 1);
                self.inner.seek_to(cursor)
            }

            fn split(&self) -> Split {
                self.inner.split()
            }

            fn order_identity(&self) -> [u8; 32] {
                self.inner.order_identity()
            }

            fn tail_policy(&self) -> Tail {
                self.inner.tail_policy()
            }

            fn reserved_memory_bytes(&self) -> Result<usize> {
                self.inner.reserved_memory_bytes()
            }
        }

        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let order = identity.data_order_identity();
        let root = root("resume-tail-policy-mismatch");
        let trainer = Trainer::new(
            &root,
            identity.clone(),
            config,
            &tokenizer,
            VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
            StopToken::new(),
        )
        .unwrap();
        let step_zero = CheckpointCodec::load(&root, &identity, config, &tokenizer).unwrap();
        assert_eq!(step_zero.optimizer_step, 0);
        assert_eq!(step_zero.tail_policy, Tail::Drop);
        let mismatched_snapshot = CheckpointSnapshot::new(
            &identity,
            config,
            trainer.model(),
            trainer.optimizer(),
            step_zero.counters,
            Tail::Pad,
        )
        .unwrap();
        CheckpointCodec::write_atomic(&root, &mismatched_snapshot).unwrap();
        drop(trainer);

        let seek_calls = Rc::new(Cell::new(0));
        let mut source = VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
        source.seek_to(1).unwrap();
        let source = SeekTrackingSource {
            inner: source,
            seek_calls: Rc::clone(&seek_calls),
        };
        let error = Trainer::resume(
            &root,
            identity,
            config,
            &tokenizer,
            source,
            StopToken::new(),
        )
        .err()
        .unwrap();

        assert_eq!(error, TrainingError::Checkpoint("tail_policy_mismatch"));
        assert_eq!(seek_calls.get(), 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn uninterrupted_and_checkpoint_resumed_updates_are_bitwise_equivalent() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let order = identity.data_order_identity();

        let full_root = root("resume-full");
        let full_source = VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
        let initialization_start = Instant::now();
        let mut full = Trainer::new(
            &full_root,
            identity.clone(),
            config,
            &tokenizer,
            full_source,
            StopToken::new(),
        )
        .unwrap();
        let initialization_and_publication = initialization_start.elapsed();
        let initial_checkpoint_bytes = fs::metadata(full_root.join("checkpoint.xyckpt"))
            .unwrap()
            .len();
        let step_zero_owned_peak = full.run_budget.peak_charged_bytes();
        let step_zero_owned_current = full.run_budget.charged_bytes();
        let step_zero_autograd_peak = full.model().parameters().peak_accounted_bytes();
        let step_zero_process_hwm = process_vm_hwm_bytes();
        let checkpoint_publication_ms = full.timings.checkpoint_write.summary().mean_ms;
        let restore_start = Instant::now();
        let initial = CheckpointCodec::load(&full_root, &identity, config, &tokenizer).unwrap();
        let step_zero_restore = restore_start.elapsed();
        assert_eq!(initial.optimizer_step, 0);
        assert_eq!(initial.cursor, 0);
        assert_eq!(initial.counters.completed_updates, 0);
        assert_eq!(initial.counters.committed_consumed_tokens, 0);
        assert_eq!(initial.counters.checkpoint_sequence, 1);
        assert!(initial.counters.cumulative_work >= CHECKPOINT_IO_WORK);
        let initial_parameters: Vec<Vec<u32>> = initial
            .parameters
            .iter()
            .map(|values| values.iter().map(|value| value.to_bits()).collect())
            .collect();
        assert_eq!(initial_parameters, state_bits(&full).0);
        println!(
            "TASK006 StepZero checkpoint_bytes={initial_checkpoint_bytes} initialization_and_publication_ms={} publication_ms={checkpoint_publication_ms} restore_ms={} cumulative_work={} updates={} owned_peak_bytes={step_zero_owned_peak} owned_current_bytes={step_zero_owned_current} autograd_peak_bytes={step_zero_autograd_peak} process_vm_hwm_bytes={step_zero_process_hwm:?}",
            initialization_and_publication.as_secs_f64() * 1000.0,
            step_zero_restore.as_secs_f64() * 1000.0,
            initial.counters.cumulative_work,
            initial.counters.completed_updates,
        );
        let full_report = full.run(None).unwrap();
        let full_state = state_bits(&full);
        drop(full);

        let resumed_root = root("resume-split");
        let partial_source = VecBatchSource::new(
            batches(&fixture, "train", &tokenizer)
                .into_iter()
                .take(1)
                .collect(),
            order,
        );
        let mut partial = Trainer::new(
            &resumed_root,
            identity.clone(),
            config,
            &tokenizer,
            partial_source,
            StopToken::new(),
        )
        .unwrap();
        let partial_report = partial.run(None).unwrap();
        assert_eq!(partial_report.stop_reason, StopReason::InputExhausted);
        assert_eq!(partial_report.counters.completed_updates, 1);
        let mut codec_load_samples = Samples::default();
        let codec_load_start = Instant::now();
        let mid_checkpoint =
            CheckpointCodec::load(&resumed_root, &identity, config, &tokenizer).unwrap();
        codec_load_samples.push(codec_load_start.elapsed());
        for _ in 1..3 {
            let codec_load_start = Instant::now();
            let repeated =
                CheckpointCodec::load(&resumed_root, &identity, config, &tokenizer).unwrap();
            codec_load_samples.push(codec_load_start.elapsed());
            assert_eq!(repeated.cursor, mid_checkpoint.cursor);
            assert_eq!(repeated.digest, mid_checkpoint.digest);
        }
        println!(
            "TASK006 CheckpointCodecLoad samples={}",
            codec_load_samples.summary().json()
        );
        assert_eq!(mid_checkpoint.cursor, 1);
        assert_eq!(
            config
                .schedule()
                .next_rate(mid_checkpoint.optimizer_step)
                .unwrap()
                .to_bits(),
            config.schedule().next_rate(1).unwrap().to_bits()
        );
        assert_eq!(
            mid_checkpoint.next_batch_identity,
            next_batch_identity(&order, 1)
        );
        drop(partial);

        let resumed_source = VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
        let mut resumed = Trainer::resume(
            &resumed_root,
            identity.clone(),
            config,
            &tokenizer,
            resumed_source,
            StopToken::new(),
        )
        .unwrap();
        let resumed_report = resumed.run(None).unwrap();
        let resumed_state = state_bits(&resumed);
        assert_eq!(
            next_batch_identity(&order, resumed_report.counters.committed_cursor),
            next_batch_identity(&order, full_report.counters.committed_cursor)
        );
        println!(
            "TASK006 ResumeLoad checkpoint_load={} shutdown={} memory_owned_current={} autograd_ledger_current={} process_vm_hwm={:?}",
            resumed_report.timings["checkpoint_load"],
            resumed_report.timings["shutdown"],
            resumed_report.charged_owned_current_bytes,
            resumed_report.autograd_ledger_current_bytes,
            resumed_report.process_vm_hwm_bytes,
        );
        assert_eq!(resumed_state, full_state);
        assert_eq!(
            resumed_report.counters.completed_updates,
            full_report.counters.completed_updates
        );
        assert_eq!(
            resumed_report.counters.committed_cursor,
            full_report.counters.committed_cursor
        );
        assert_eq!(
            resumed_report.counters.committed_consumed_tokens,
            full_report.counters.committed_consumed_tokens
        );
        assert_eq!(
            resumed_report.counters.committed_supervised_tokens,
            full_report.counters.committed_supervised_tokens
        );
        assert_eq!(
            resumed_report.counters.attempted_consumed_tokens,
            full_report.counters.attempted_consumed_tokens
        );
        assert_eq!(
            resumed_report.counters.attempted_supervised_tokens,
            full_report.counters.attempted_supervised_tokens
        );
        assert_eq!(
            resumed_report.counters.attempted_updates,
            full_report.counters.attempted_updates
        );
        assert_eq!(
            resumed_report.counters.last_metric_sequence,
            full_report.counters.last_metric_sequence
        );
        assert_eq!(
            resumed_report.last_loss.unwrap().to_bits(),
            full_report.last_loss.unwrap().to_bits()
        );
        assert_eq!(
            resumed_report.last_pre_clip_norm.unwrap().to_bits(),
            full_report.last_pre_clip_norm.unwrap().to_bits()
        );
        assert_eq!(
            resumed_report.last_post_clip_norm.unwrap().to_bits(),
            full_report.last_post_clip_norm.unwrap().to_bits()
        );
        assert_eq!(
            resumed_report.last_update_norm.unwrap().to_bits(),
            full_report.last_update_norm.unwrap().to_bits()
        );
        assert!(
            resumed_report.counters.cumulative_work > full_report.counters.cumulative_work + 32,
            "resume read and checkpoint I/O are conservatively charged in addition to replay work"
        );
        fs::remove_dir_all(full_root).unwrap();
        fs::remove_dir_all(resumed_root).unwrap();
    }

    #[test]
    fn partial_window_is_discarded_and_recomputed_without_scientific_double_counting() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 2, 2);
        let order = identity.data_order_identity();
        let mut all = batches(&fixture, "train", &tokenizer);
        let second_pass = copy_batches(&all);
        all.extend(second_pass);

        let full_root = root("partial-full");
        let full_source = VecBatchSource::new(copy_batches(&all), order);
        let mut full = Trainer::new(
            &full_root,
            identity.clone(),
            config,
            &tokenizer,
            full_source,
            StopToken::new(),
        )
        .unwrap();
        let full_report = full.run(None).unwrap();
        let full_state = state_bits(&full);
        drop(full);

        let resumed_root = root("partial-resumed");
        let partial_source = VecBatchSource::new(copy_batches(&all[..1]), order);
        let mut partial = Trainer::new(
            &resumed_root,
            identity.clone(),
            config,
            &tokenizer,
            partial_source,
            StopToken::new(),
        )
        .unwrap();
        let partial_report = partial.run(None).unwrap();
        assert_eq!(partial_report.stop_reason, StopReason::InputExhausted);
        assert_eq!(partial_report.counters.completed_updates, 0);
        assert_eq!(partial_report.counters.committed_cursor, 0);
        assert_eq!(partial_report.counters.committed_consumed_tokens, 0);
        assert_eq!(partial_report.counters.discarded_consumed_tokens, 32);
        assert_eq!(partial_report.counters.attempted_consumed_tokens, 32);
        let checkpoint =
            CheckpointCodec::load(&resumed_root, &identity, config, &tokenizer).unwrap();
        assert_eq!(checkpoint.cursor, 0);
        drop(partial);

        let mut resumed = Trainer::resume(
            &resumed_root,
            identity.clone(),
            config,
            &tokenizer,
            VecBatchSource::new(copy_batches(&all), order),
            StopToken::new(),
        )
        .unwrap();
        let resumed_report = resumed.run(None).unwrap();
        assert_eq!(state_bits(&resumed), full_state);
        assert_eq!(
            resumed_report.counters.committed_consumed_tokens,
            full_report.counters.committed_consumed_tokens
        );
        assert_eq!(
            resumed_report.counters.committed_supervised_tokens,
            full_report.counters.committed_supervised_tokens
        );
        assert_eq!(resumed_report.counters.committed_cursor, 4);
        assert_eq!(resumed_report.counters.discarded_consumed_tokens, 32);
        assert_eq!(resumed_report.counters.attempted_consumed_tokens, 160);
        assert_eq!(resumed_report.counters.committed_consumed_tokens, 128);
        assert!(resumed_report.counters.cumulative_work > full_report.counters.cumulative_work);
        fs::remove_dir_all(full_root).unwrap();
        fs::remove_dir_all(resumed_root).unwrap();
    }

    #[test]
    fn resume_with_missing_journal_preserves_checkpoint_and_does_not_recreate_lineage() {
        let fixture = fixture();
        let tokenizer = tokenizer();
        let identity = identity(&tokenizer, &fixture);
        let config = config(&fixture, 1, 2);
        let order = identity.data_order_identity();
        let root = root("missing-journal-resume");
        let source = VecBatchSource::new(batches(&fixture, "train", &tokenizer), order);
        let mut trainer = Trainer::new(
            &root,
            identity.clone(),
            config,
            &tokenizer,
            source,
            StopToken::new(),
        )
        .unwrap();
        trainer.run(None).unwrap();
        drop(trainer);
        let checkpoint_before = fs::read(root.join("checkpoint.xyckpt")).unwrap();
        fs::remove_file(root.join("run.journal")).unwrap();

        assert!(matches!(
            Trainer::resume(
                &root,
                identity,
                config,
                &tokenizer,
                VecBatchSource::new(batches(&fixture, "train", &tokenizer), order),
                StopToken::new(),
            ),
            Err(TrainingError::Checkpoint("run_journal_missing_for_resume"))
        ));
        assert_eq!(
            fs::read(root.join("checkpoint.xyckpt")).unwrap(),
            checkpoint_before
        );
        assert!(!root.join("run.journal").exists());
        assert!(root.join(".run.lock").is_file());
        assert!(!crate::AdvisoryLock::is_held(&root.join(".run.lock")).unwrap());
        fs::remove_dir_all(root).unwrap();
    }
}
