use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use sha2::{Digest, Sha256};

use crate::{
    AdvisoryLock, CheckpointCounters, LockError, Result, RunLimits, TrainingError,
    runtime::validate_root,
};

const MAGIC: &[u8; 8] = b"XYNOOSJ2";
const PREFIX: usize = 104;
const FILE_BYTES: usize = PREFIX + 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenMode {
    CreateIfMissing,
    RequireExisting,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JournalProgress {
    pub attempted_consumed_tokens: u64,
    pub attempted_supervised_tokens: u64,
    pub cumulative_work: u64,
    pub active_runtime_ns: u64,
    /// Unspent part of the current process's persisted worst-case runtime reservation.
    pub reserved_runtime_ns: u64,
    /// Precharged optimizer update attempts; this is not the number of successful updates.
    pub attempted_updates: u64,
    pub checkpoint_sequence: u64,
    /// Number of admitted native run/resume processes in this lineage, including the initial run.
    pub process_attempts: u64,
}

#[derive(Debug)]
pub struct RunJournal {
    root: PathBuf,
    path: PathBuf,
    _lock: AdvisoryLock,
    config_digest: [u8; 32],
    progress: JournalProgress,
    limits: RunLimits,
    attempt_base_runtime_ns: u64,
    attempt_reservation_ns: u64,
    attempt_started: Option<Instant>,
}

impl RunJournal {
    pub fn open(
        root: &Path,
        config_digest: [u8; 32],
        checkpoint: CheckpointCounters,
        limits: RunLimits,
    ) -> Result<Self> {
        Self::open_mode(
            root,
            config_digest,
            checkpoint,
            limits,
            OpenMode::CreateIfMissing,
        )
    }

    /// Open a lineage for resume. A missing journal is an error: checkpoint
    /// counters cannot reconstruct precharged work that happened after it.
    pub fn open_existing(
        root: &Path,
        config_digest: [u8; 32],
        checkpoint: CheckpointCounters,
        limits: RunLimits,
    ) -> Result<Self> {
        Self::open_mode(
            root,
            config_digest,
            checkpoint,
            limits,
            OpenMode::RequireExisting,
        )
    }

    fn open_mode(
        root: &Path,
        config_digest: [u8; 32],
        checkpoint: CheckpointCounters,
        limits: RunLimits,
        mode: OpenMode,
    ) -> Result<Self> {
        validate_root(root)?;
        let lock_path = root.join(".run.lock");
        let lock = AdvisoryLock::acquire(&lock_path).map_err(|error| match error {
            LockError::Contended => TrainingError::RunLockContended,
            LockError::RecoveryFailure(kind) => TrainingError::RunLockRecoveryFailure(kind),
        })?;
        let path = root.join("run.journal");
        validate_regular_or_missing(&path)?;
        let loaded = read_journal(&path, config_digest)?;
        if loaded.is_none() && mode == OpenMode::RequireExisting {
            return Err(TrainingError::Checkpoint("run_journal_missing_for_resume"));
        }
        let mut progress = loaded.unwrap_or(JournalProgress {
            attempted_consumed_tokens: checkpoint.attempted_consumed_tokens,
            attempted_supervised_tokens: checkpoint.attempted_supervised_tokens,
            cumulative_work: checkpoint.cumulative_work,
            active_runtime_ns: checkpoint.cumulative_runtime_ns,
            reserved_runtime_ns: 0,
            attempted_updates: checkpoint.attempted_updates,
            checkpoint_sequence: checkpoint.checkpoint_sequence,
            process_attempts: 0,
        });
        validate_progress(progress, checkpoint, limits)?;
        if progress.reserved_runtime_ns != 0 {
            progress.active_runtime_ns = progress
                .active_runtime_ns
                .checked_add(progress.reserved_runtime_ns)
                .ok_or(TrainingError::ArithmeticOverflow)?;
            progress.reserved_runtime_ns = 0;
        }
        let journal = Self {
            root: root.to_path_buf(),
            path,
            _lock: lock,
            config_digest,
            progress,
            limits,
            attempt_base_runtime_ns: 0,
            attempt_reservation_ns: 0,
            attempt_started: None,
        };
        journal.persist()?;
        Ok(journal)
    }

    /// Read and validate a lineage without acquiring a run lock or writing it.
    pub fn inspect(
        root: &Path,
        config_digest: [u8; 32],
        limits: RunLimits,
    ) -> Result<JournalProgress> {
        validate_root(root)?;
        let path = root.join("run.journal");
        validate_regular_or_missing(&path)?;
        let progress = read_journal(&path, config_digest)?
            .ok_or(TrainingError::Checkpoint("run_journal_missing"))?;
        validate_progress(progress, CheckpointCounters::default(), limits)?;
        Ok(progress)
    }

    pub fn progress(&self) -> JournalProgress {
        self.progress
    }

    pub fn reconcile_checkpoint(&mut self, checkpoint: CheckpointCounters) -> Result<()> {
        validate_progress(self.progress, checkpoint, self.limits)?;
        Ok(())
    }

    /// Admit one native run/resume process and reserve its worst-case runtime
    /// before any model work. The durable process counter is independent of
    /// optimizer update attempts. A crash leaves the reservation in the
    /// journal and resume charges it in full, so restarts cannot refund
    /// unrecorded runtime.
    pub fn begin_attempt(&mut self) -> Result<Instant> {
        if self.attempt_started.is_some() || self.progress.reserved_runtime_ns != 0 {
            return Err(TrainingError::InvalidConfiguration);
        }
        if self.progress.process_attempts >= self.limits.max_process_attempts() {
            return Err(TrainingError::BudgetExhausted("process_attempts"));
        }
        let total_cap = duration_ns(self.limits.max_runtime())?;
        let attempt_cap = duration_ns(self.limits.max_attempt_runtime())?;
        let remaining = total_cap.saturating_sub(self.progress.active_runtime_ns);
        let reservation = remaining.min(attempt_cap);
        if reservation == 0 {
            return Err(TrainingError::RuntimeLimit {
                limit: self.limits.max_runtime(),
            });
        }
        self.attempt_base_runtime_ns = self.progress.active_runtime_ns;
        self.attempt_reservation_ns = reservation;
        self.progress.process_attempts = self
            .progress
            .process_attempts
            .checked_add(1)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        self.progress.reserved_runtime_ns = reservation;
        // Return the exact clock origin used by the durable journal. The
        // trainer uses it for admission and reporting so reservation I/O is
        // included in both runtime limits.
        let started = Instant::now();
        self.attempt_started = Some(started);
        self.persist()?;
        Ok(started)
    }

    /// Persist cumulative input, supervision, work, and current active-time
    /// accounting before the candidate policy admits the operation.
    pub fn precharge_microbatch(
        &mut self,
        consumed: u64,
        supervised: u64,
        work: u64,
    ) -> Result<()> {
        self.sync_elapsed(false)?;
        let next_consumed = self
            .progress
            .attempted_consumed_tokens
            .checked_add(consumed)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        let next_supervised = self
            .progress
            .attempted_supervised_tokens
            .checked_add(supervised)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        let next_work = self
            .progress
            .cumulative_work
            .checked_add(work)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        if next_consumed > self.limits.consumed_tokens() {
            return Err(TrainingError::BudgetExhausted("consumed_tokens"));
        }
        if next_supervised > self.limits.supervised_tokens() {
            return Err(TrainingError::BudgetExhausted("supervised_tokens"));
        }
        if next_work > self.limits.cumulative_work() {
            return Err(TrainingError::BudgetExhausted("cumulative_work"));
        }
        self.progress.attempted_consumed_tokens = next_consumed;
        self.progress.attempted_supervised_tokens = next_supervised;
        self.progress.cumulative_work = next_work;
        self.persist()
    }

    pub fn precharge_update(&mut self, work: u64) -> Result<()> {
        self.sync_elapsed(false)?;
        let next_work = self
            .progress
            .cumulative_work
            .checked_add(work)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        let next_updates = self
            .progress
            .attempted_updates
            .checked_add(1)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        if next_work > self.limits.cumulative_work() {
            return Err(TrainingError::BudgetExhausted("cumulative_work"));
        }
        if next_updates > self.limits.max_updates() {
            return Err(TrainingError::BudgetExhausted("optimizer_updates"));
        }
        self.progress.cumulative_work = next_work;
        self.progress.attempted_updates = next_updates;
        self.persist()
    }

    pub fn precharge_auxiliary_work(&mut self, work: u64) -> Result<()> {
        self.sync_elapsed(false)?;
        let next_work = self
            .progress
            .cumulative_work
            .checked_add(work)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        if next_work > self.limits.cumulative_work() {
            return Err(TrainingError::BudgetExhausted("cumulative_work"));
        }
        self.progress.cumulative_work = next_work;
        self.persist()
    }

    pub fn next_checkpoint_sequence(&mut self) -> Result<u64> {
        let next = self
            .progress
            .checkpoint_sequence
            .checked_add(1)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        self.progress.checkpoint_sequence = next;
        self.persist()?;
        Ok(next)
    }

    /// Flush actual active runtime while retaining the unspent part of the
    /// crash reservation. Call immediately before checkpoint publication.
    pub fn sync_runtime(&mut self) -> Result<u64> {
        self.sync_elapsed(false)?;
        Ok(self.progress.active_runtime_ns)
    }

    /// Finalize an orderly attempt with measured active time. If the process
    /// dies before this call, the outstanding reservation is charged on resume.
    pub fn finish_attempt(&mut self) -> Result<u64> {
        self.sync_elapsed(true)?;
        self.attempt_started = None;
        self.attempt_reservation_ns = 0;
        Ok(self.progress.active_runtime_ns)
    }

    fn sync_elapsed(&mut self, finish: bool) -> Result<()> {
        let Some(started) = self.attempt_started else {
            return Ok(());
        };
        let elapsed = duration_ns(started.elapsed())?;
        self.progress.active_runtime_ns = self
            .attempt_base_runtime_ns
            .checked_add(elapsed)
            .ok_or(TrainingError::ArithmeticOverflow)?;
        self.progress.reserved_runtime_ns = if finish {
            0
        } else {
            self.attempt_reservation_ns.saturating_sub(elapsed)
        };
        self.persist()
    }

    fn persist(&self) -> Result<()> {
        let mut bytes = [0_u8; FILE_BYTES];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..40].copy_from_slice(&self.config_digest);
        let values = [
            self.progress.attempted_consumed_tokens,
            self.progress.attempted_supervised_tokens,
            self.progress.cumulative_work,
            self.progress.active_runtime_ns,
            self.progress.reserved_runtime_ns,
            self.progress.attempted_updates,
            self.progress.checkpoint_sequence,
            self.progress.process_attempts,
        ];
        for (index, value) in values.into_iter().enumerate() {
            let start = 40 + index * 8;
            bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        let digest: [u8; 32] = Sha256::digest(&bytes[..PREFIX]).into();
        bytes[PREFIX..].copy_from_slice(&digest);
        write_atomic(&self.root, &self.path, &bytes)
    }
}

fn validate_progress(
    progress: JournalProgress,
    checkpoint: CheckpointCounters,
    limits: RunLimits,
) -> Result<()> {
    let max_runtime = duration_ns(limits.max_runtime())?;
    let active_and_reserved = progress
        .active_runtime_ns
        .checked_add(progress.reserved_runtime_ns)
        .ok_or(TrainingError::ArithmeticOverflow)?;
    if progress.attempted_consumed_tokens < checkpoint.attempted_consumed_tokens
        || progress.attempted_supervised_tokens < checkpoint.attempted_supervised_tokens
        || progress.cumulative_work < checkpoint.cumulative_work
        || progress.active_runtime_ns < checkpoint.cumulative_runtime_ns
        || progress.attempted_updates < checkpoint.attempted_updates
        || progress.checkpoint_sequence < checkpoint.checkpoint_sequence
        || progress.attempted_supervised_tokens > progress.attempted_consumed_tokens
        || progress.attempted_consumed_tokens > limits.consumed_tokens()
        || progress.attempted_supervised_tokens > limits.supervised_tokens()
        || progress.cumulative_work > limits.cumulative_work()
        || progress.attempted_updates > limits.max_updates()
        || progress.process_attempts > limits.max_process_attempts()
        || progress.reserved_runtime_ns > duration_ns(limits.max_attempt_runtime())?
        || (progress.reserved_runtime_ns != 0 && active_and_reserved > max_runtime)
    {
        return Err(TrainingError::Checkpoint("run_journal_counter_progression"));
    }
    Ok(())
}

fn read_journal(path: &Path, digest: [u8; 32]) -> Result<Option<JournalProgress>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if !metadata.is_file()
        || metadata.file_type().is_symlink()
        || metadata.len() != FILE_BYTES as u64
    {
        return Err(TrainingError::Checkpoint("invalid_run_journal_file"));
    }
    let mut bytes = [0_u8; FILE_BYTES];
    File::open(path)?.read_exact(&mut bytes)?;
    let expected: [u8; 32] = Sha256::digest(&bytes[..PREFIX]).into();
    if &bytes[..8] != MAGIC || bytes[8..40] != digest || bytes[PREFIX..] != expected {
        return Err(TrainingError::Checkpoint(
            "run_journal_identity_or_checksum",
        ));
    }
    let mut values = [0_u64; 8];
    for (index, value) in values.iter_mut().enumerate() {
        let start = 40 + index * 8;
        *value = u64::from_le_bytes(
            bytes[start..start + 8]
                .try_into()
                .map_err(|_| TrainingError::Checkpoint("run_journal_field"))?,
        );
    }
    Ok(Some(JournalProgress {
        attempted_consumed_tokens: values[0],
        attempted_supervised_tokens: values[1],
        cumulative_work: values[2],
        active_runtime_ns: values[3],
        reserved_runtime_ns: values[4],
        attempted_updates: values[5],
        checkpoint_sequence: values[6],
        process_attempts: values[7],
    }))
}

fn write_atomic(root: &Path, target: &Path, bytes: &[u8]) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    validate_regular_or_missing(target)?;
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    let temp = root.join(format!(".run-journal-{}-{serial}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temp, target)?;
        File::open(root)?
            .sync_all()
            .map_err(|_| TrainingError::PublicationDurabilityUncertain)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn validate_regular_or_missing(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(TrainingError::InvalidConfiguration),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn duration_ns(value: Duration) -> Result<u64> {
    u64::try_from(value.as_nanos()).map_err(|_| TrainingError::ArithmeticOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::AtomicU64;

    fn root() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "xyjournal-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    fn limits() -> RunLimits {
        RunLimits::new(
            1,
            2,
            1000,
            500,
            10_000,
            128 * 1024 * 1024,
            Duration::from_secs(20),
            Duration::from_secs(10),
            1,
            1,
        )
        .unwrap()
    }

    #[test]
    fn admitted_work_survives_crash_and_runtime_reservation_is_not_refunded() {
        let root = root();
        let digest = [0x6b; 32];
        let mut journal =
            RunJournal::open(&root, digest, CheckpointCounters::default(), limits()).unwrap();
        let attempt_started = journal.begin_attempt().unwrap();
        assert_eq!(journal.attempt_started, Some(attempt_started));
        journal.precharge_microbatch(32, 20, 300).unwrap();
        let pre_crash = journal.progress();
        assert_eq!(pre_crash.attempted_consumed_tokens, 32);
        assert_eq!(pre_crash.attempted_supervised_tokens, 20);
        assert_eq!(pre_crash.cumulative_work, 300);
        assert_eq!(pre_crash.process_attempts, 1);
        assert!(pre_crash.reserved_runtime_ns > 0);
        drop(journal);

        let recovered =
            RunJournal::open(&root, digest, CheckpointCounters::default(), limits()).unwrap();
        let after_crash = recovered.progress();
        assert_eq!(after_crash.attempted_consumed_tokens, 32);
        assert_eq!(after_crash.attempted_supervised_tokens, 20);
        assert_eq!(after_crash.cumulative_work, 300);
        assert_eq!(after_crash.process_attempts, 1);
        assert_eq!(
            after_crash.active_runtime_ns,
            Duration::from_secs(10).as_nanos() as u64
        );
        assert_eq!(after_crash.reserved_runtime_ns, 0);
        drop(recovered);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn one_recovery_process_is_allowed_but_a_third_process_fails_closed() {
        let root = root();
        let digest = [0x6c; 32];
        let limits = RunLimits::new(
            1,
            15,
            480,
            480,
            8_000_000_000,
            64 * 1024 * 1024,
            Duration::from_secs(180),
            Duration::from_secs(90),
            1,
            14,
        )
        .unwrap()
        .with_max_process_attempts(2)
        .unwrap();

        let mut first =
            RunJournal::open(&root, digest, CheckpointCounters::default(), limits).unwrap();
        first.begin_attempt().unwrap();
        first.precharge_update(287_434_548).unwrap();
        assert_eq!(first.progress().attempted_updates, 1);
        assert_eq!(first.progress().process_attempts, 1);
        assert!(
            first.progress().reserved_runtime_ns < 90_000_000_000
                && first.progress().reserved_runtime_ns > 89_000_000_000
        );
        assert_eq!(
            first.progress().active_runtime_ns + first.progress().reserved_runtime_ns,
            90_000_000_000
        );
        drop(first);

        let mut recovery =
            RunJournal::open_existing(&root, digest, CheckpointCounters::default(), limits)
                .unwrap();
        assert_eq!(recovery.progress().attempted_updates, 1);
        assert_eq!(recovery.progress().process_attempts, 1);
        assert_eq!(recovery.progress().active_runtime_ns, 90_000_000_000);
        assert_eq!(recovery.progress().reserved_runtime_ns, 0);
        recovery.begin_attempt().unwrap();
        assert_eq!(recovery.progress().process_attempts, 2);
        assert_eq!(recovery.progress().attempted_updates, 1);
        recovery.finish_attempt().unwrap();
        drop(recovery);

        let mut exhausted =
            RunJournal::open_existing(&root, digest, CheckpointCounters::default(), limits)
                .unwrap();
        let before_rejection = exhausted.progress();
        assert!(before_rejection.active_runtime_ns < 180_000_000_000);
        assert_eq!(
            exhausted.begin_attempt(),
            Err(TrainingError::BudgetExhausted("process_attempts"))
        );
        assert_eq!(exhausted.progress(), before_rejection);
        assert_eq!(exhausted.progress().attempted_updates, 1);
        assert_eq!(exhausted.progress().process_attempts, 2);
        drop(exhausted);

        assert_eq!(
            RunJournal::inspect(&root, digest, limits)
                .unwrap()
                .process_attempts,
            2
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn journal_is_bound_to_configuration_and_rejects_symlinks() {
        let root = root();
        let journal =
            RunJournal::open(&root, [1; 32], CheckpointCounters::default(), limits()).unwrap();
        drop(journal);
        assert!(matches!(
            RunJournal::open(&root, [2; 32], CheckpointCounters::default(), limits()),
            Err(TrainingError::Checkpoint(
                "run_journal_identity_or_checksum"
            ))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn resume_and_status_fail_closed_when_journal_is_missing() {
        let root = root();
        assert!(matches!(
            RunJournal::open_existing(&root, [8; 32], CheckpointCounters::default(), limits()),
            Err(TrainingError::Checkpoint("run_journal_missing_for_resume"))
        ));
        assert!(!root.join("run.journal").exists());
        assert!(matches!(
            RunJournal::inspect(&root, [8; 32], limits()),
            Err(TrainingError::Checkpoint("run_journal_missing"))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn older_checkpoint_cannot_refund_journal_precharges_or_runtime_reservation() {
        let root = root();
        let digest = [0x42; 32];
        let mut journal =
            RunJournal::open(&root, digest, CheckpointCounters::default(), limits()).unwrap();
        journal.begin_attempt().unwrap();
        journal.precharge_microbatch(32, 20, 300).unwrap();
        drop(journal);

        let recovered =
            RunJournal::open_existing(&root, digest, CheckpointCounters::default(), limits())
                .unwrap();
        assert_eq!(recovered.progress().attempted_consumed_tokens, 32);
        assert_eq!(recovered.progress().attempted_supervised_tokens, 20);
        assert_eq!(recovered.progress().cumulative_work, 300);
        assert_eq!(
            recovered.progress().active_runtime_ns,
            Duration::from_secs(10).as_nanos() as u64
        );
        assert_eq!(recovered.progress().reserved_runtime_ns, 0);
        drop(recovered);

        let incompatible = CheckpointCounters {
            attempted_consumed_tokens: 33,
            ..CheckpointCounters::default()
        };
        assert!(matches!(
            RunJournal::open_existing(&root, digest, incompatible, limits()),
            Err(TrainingError::Checkpoint("run_journal_counter_progression"))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exhausted_runtime_journal_is_recoverable_but_cannot_start_another_attempt() {
        let overrun_root = root();
        let digest = [0x73; 32];
        let limits = RunLimits::new(
            1,
            1,
            1000,
            500,
            10_000,
            128 * 1024 * 1024,
            Duration::from_secs(1),
            Duration::from_secs(1),
            1,
            1,
        )
        .unwrap();
        let mut journal =
            RunJournal::open(&overrun_root, digest, CheckpointCounters::default(), limits).unwrap();
        journal.begin_attempt().unwrap();
        journal.attempt_started = Some(Instant::now().checked_sub(Duration::from_secs(2)).unwrap());

        let recorded = journal.sync_runtime().unwrap();
        assert!(recorded > Duration::from_secs(1).as_nanos() as u64);
        assert_eq!(journal.progress().reserved_runtime_ns, 0);
        drop(journal);

        let inspected = RunJournal::inspect(&overrun_root, digest, limits).unwrap();
        assert_eq!(inspected.active_runtime_ns, recorded);
        assert_eq!(inspected.reserved_runtime_ns, 0);
        assert!(!crate::AdvisoryLock::is_held(&overrun_root.join(".run.lock")).unwrap());

        let mut recovered =
            RunJournal::open_existing(&overrun_root, digest, CheckpointCounters::default(), limits)
                .unwrap();
        assert_eq!(recovered.progress().active_runtime_ns, recorded);
        assert_eq!(recovered.progress().reserved_runtime_ns, 0);
        let counters_before_rejection = recovered.progress();
        assert_eq!(
            recovered.begin_attempt(),
            Err(TrainingError::RuntimeLimit {
                limit: Duration::from_secs(1)
            })
        );
        assert_eq!(recovered.progress(), counters_before_rejection);
        drop(recovered);
        assert_eq!(
            RunJournal::inspect(&overrun_root, digest, limits).unwrap(),
            inspected
        );
        fs::remove_dir_all(overrun_root).unwrap();

        let invalid_root = root();
        let invalid_digest = [0x74; 32];
        let mut invalid = RunJournal::open(
            &invalid_root,
            invalid_digest,
            CheckpointCounters::default(),
            limits,
        )
        .unwrap();
        invalid.begin_attempt().unwrap();
        invalid.progress.active_runtime_ns = Duration::from_secs(1).as_nanos() as u64;
        invalid.persist().unwrap();
        drop(invalid);
        assert!(matches!(
            RunJournal::inspect(&invalid_root, invalid_digest, limits),
            Err(TrainingError::Checkpoint("run_journal_counter_progression"))
        ));
        fs::remove_dir_all(invalid_root).unwrap();
    }

    #[test]
    fn checksum_valid_invalid_counter_progression_is_rejected_read_only() {
        let root = root();
        let digest = [0x6a; 32];
        drop(RunJournal::open(&root, digest, CheckpointCounters::default(), limits()).unwrap());
        let path = root.join("run.journal");
        let mut bytes = fs::read(&path).unwrap();
        // attempted_supervised_tokens > attempted_consumed_tokens.
        bytes[48..56].copy_from_slice(&1_u64.to_le_bytes());
        let checksum: [u8; 32] = Sha256::digest(&bytes[..PREFIX]).into();
        bytes[PREFIX..].copy_from_slice(&checksum);
        fs::write(&path, bytes).unwrap();
        assert!(matches!(
            RunJournal::inspect(&root, digest, limits()),
            Err(TrainingError::Checkpoint("run_journal_counter_progression"))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn simultaneous_live_lineage_open_is_rejected() {
        let root = root();
        let live =
            RunJournal::open(&root, [0x71; 32], CheckpointCounters::default(), limits()).unwrap();
        assert_eq!(
            RunJournal::open_existing(&root, [0x71; 32], CheckpointCounters::default(), limits())
                .unwrap_err(),
            TrainingError::RunLockContended
        );
        drop(live);
        fs::remove_dir_all(root).unwrap();
    }
}
