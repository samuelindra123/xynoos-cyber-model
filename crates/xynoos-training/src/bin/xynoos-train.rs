#![forbid(unsafe_code)]

use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use xynoos_autograd::{AdamWConfig, ResourceLimits};
use xynoos_data::{
    BatchConfig, Dataset, DatasetLimits, DocumentRecord, FittedTokenizer, ManifestValidator, Split,
    StreamConfig, Tail,
};
use xynoos_tokenizer::{Boundaries, SpecialDecodePolicy, TokenizerLimits};
use xynoos_training::{
    AdvisoryLock, CheckpointCodec, DecodingStrategy, EvaluationLimits, GenerationRequest,
    InferenceLimits, LinearWarmupDecay, LockError, NativeInferenceModel, RunIdentity, RunJournal,
    RunLimits, StopToken, Trainer, TrainingConfig, TrainingError, TrainingMemoryPlan,
    attest_source_checkout, process_vm_hwm_bytes,
};

const CONFIG_MAX: usize = 16 * 1024;
const FIT_RECORD_MAX: usize = 16 * 1024;
const SIDECAR: &str = "experiment.json";
const PROCESS_PID: &str = "process.pid";
const OBJECTIVE_A_V4_DATASET_ID: &str =
    "c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523";
const MODEL_T: usize = 32;
const INFERENCE_CLI_METADATA_BOUND: usize = 64 * 1024;

type CliResult<T> = Result<T, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandKind {
    Validate,
    Run,
    Resume,
    Status,
    Stop,
    InspectCheckpoint,
    Generate,
    ScoreValidation,
}

struct GenerateArgs {
    prompt: String,
    max_tokens: usize,
    seed: u64,
    temperature: f32,
    top_k: usize,
    checkpoint_sha256: String,
    tokenizer_sha256: String,
    work_limit: Option<u64>,
    memory_limit_bytes: Option<usize>,
    runtime_limit_seconds: Option<u64>,
    context_limit: Option<usize>,
}

struct ScoreValidationArgs {
    checkpoint_sha256: String,
    tokenizer_sha256: String,
    task_index_sha256: String,
    work_limit: Option<u64>,
    memory_limit_bytes: Option<usize>,
    runtime_limit_seconds: Option<u64>,
    context_limit: Option<usize>,
}

struct Args {
    command: CommandKind,
    config: Option<PathBuf>,
    admission_record: Option<PathBuf>,
    run_slot: Option<String>,
    root: PathBuf,
    detached: bool,
    approve_resource_policy: bool,
    authorize_training_run: bool,
    generate: Option<GenerateArgs>,
    score_validation: Option<ScoreValidationArgs>,
}

struct Prepared {
    experiment_id: String,
    source_repository_id: String,
    source_revision: String,
    dataset_id: String,
    config_sha256: [u8; 32],
    identity: RunIdentity,
    config: TrainingConfig,
    dataset: Dataset,
    tokenizer: FittedTokenizer,
    stream: StreamConfig,
    dataset_root: PathBuf,
    inference_external_memory_bytes: usize,
    program_work: Option<ProgramWorkBudget>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProgramWorkBudget {
    ceiling: u64,
    lineage_ceiling: u64,
    state_present_recovery: u64,
    state_absent_recovery: u64,
    second_recovery: u64,
    initialization: u64,
    baseline_ceiling: u64,
    scorer_ceiling: u64,
}

const OBJECTIVE_A_V4_PROGRAM_WORK_BUDGET: ProgramWorkBudget = ProgramWorkBudget {
    ceiling: 10_000_000_000,
    lineage_ceiling: 8_000_000_000,
    state_present_recovery: 5_903_882_668,
    state_absent_recovery: 7_101_720_396,
    second_recovery: 1_200_065_952,
    initialization: 40_236_560,
    baseline_ceiling: 900_000_000,
    scorer_ceiling: 600_000_000,
};

const MAX_PROGRAM_WORK: u64 = 10_000_000_000;
const MAX_LINEAGE_WORK: u64 = 8_000_000_000;
const MAX_GENERIC_RUNTIME: Duration = Duration::from_secs(120);
const MAX_ATTEMPT_RUNTIME: Duration = Duration::from_secs(90);
const MAX_GENERIC_UPDATES: u64 = 24;
const MAX_GENERIC_TOKENS: u64 = 768;
const MAX_AUTHORIZED_PROCESS_ATTEMPTS: u64 = 2;

impl ProgramWorkBudget {
    fn phase_ceilings(self) -> CliResult<u64> {
        self.initialization
            .checked_add(self.baseline_ceiling)
            .and_then(|work| work.checked_add(self.scorer_ceiling))
            .ok_or_else(|| "program work phase ceiling overflow".into())
    }

    fn max_admitted_program_work(self) -> CliResult<u64> {
        self.lineage_ceiling
            .checked_add(self.phase_ceilings()?)
            .ok_or_else(|| "program work aggregate ceiling overflow".into())
    }

    fn required_recovery_program_work(self) -> CliResult<u64> {
        self.state_absent_recovery
            .checked_add(self.phase_ceilings()?)
            .ok_or_else(|| "program recovery work aggregate overflow".into())
    }

    fn validate(self, run_lineage_ceiling: u64) -> CliResult<()> {
        if self.ceiling == 0
            || self.ceiling > MAX_PROGRAM_WORK
            || self.lineage_ceiling != run_lineage_ceiling
            || self.state_present_recovery == 0
            || self.state_absent_recovery < self.state_present_recovery
            || self.state_absent_recovery > self.lineage_ceiling
            || self.second_recovery == 0
            || self.initialization == 0
            || self.baseline_ceiling == 0
            || self.scorer_ceiling == 0
            || self
                .state_absent_recovery
                .checked_add(self.second_recovery)
                .is_none_or(|work| work <= self.lineage_ceiling)
            || self.max_admitted_program_work()? > self.ceiling
            || self.required_recovery_program_work()? > self.ceiling
        {
            return Err("program work budget is inconsistent or exceeds its ceiling".into());
        }
        Ok(())
    }

    fn json(self) -> CliResult<Value> {
        Ok(json!({
            "ceiling": self.ceiling,
            "lineage_ceiling": self.lineage_ceiling,
            "state_present_recovery_work": self.state_present_recovery,
            "state_absent_recovery_work": self.state_absent_recovery,
            "second_recovery_work": self.second_recovery,
            "initialization_work": self.initialization,
            "baseline_work_ceiling": self.baseline_ceiling,
            "scorer_work_ceiling": self.scorer_ceiling,
            "maximum_admitted_program_work": self.max_admitted_program_work()?,
            "required_recovery_program_work": self.required_recovery_program_work()?,
        }))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProcessIdentity {
    pid: u32,
    start_time_ticks: u64,
    boot_id: String,
}

impl ProcessIdentity {
    fn current() -> CliResult<Self> {
        let pid = std::process::id();
        Ok(Self {
            pid,
            start_time_ticks: process_start_time(pid)?,
            boot_id: read_boot_id()?,
        })
    }

    fn encode(&self) -> String {
        format!(
            "XYNOOS-PROCESS-1\t{}\t{}\t{}\n",
            self.pid, self.start_time_ticks, self.boot_id
        )
    }

    fn parse(value: &str) -> CliResult<Self> {
        let fields: Vec<_> = value.split_whitespace().collect();
        if fields.len() != 4 || fields[0] != "XYNOOS-PROCESS-1" {
            return Err("invalid process identity record".into());
        }
        let pid = fields[1]
            .parse::<u32>()
            .map_err(|_| "invalid process identity PID")?;
        let start_time_ticks = fields[2]
            .parse::<u64>()
            .map_err(|_| "invalid process start-time identity")?;
        let boot_id = fields[3].to_owned();
        if pid == 0 || !is_valid_boot_id(&boot_id) {
            return Err("invalid process identity fields".into());
        }
        Ok(Self {
            pid,
            start_time_ticks,
            boot_id,
        })
    }

    fn is_same_process_alive(&self) -> CliResult<bool> {
        if read_boot_id()? != self.boot_id {
            return Ok(false);
        }
        let state = match process_state(self.pid) {
            Ok(state) => state,
            Err(error) if error == "process not found" => return Ok(false),
            Err(error) => return Err(error),
        };
        if matches!(state.as_str(), "Z" | "X") {
            return Ok(false);
        }
        match process_start_time(self.pid) {
            Ok(start_time) => Ok(start_time == self.start_time_ticks),
            Err(error) if error == "process not found" => Ok(false),
            Err(error) => Err(error),
        }
    }
}

struct ProcessIdentityGuard {
    root: PathBuf,
    identity: ProcessIdentity,
    active: bool,
}

impl ProcessIdentityGuard {
    fn register(root: &Path) -> CliResult<Self> {
        if !live_run_lock(root)? {
            return Err("process identity cannot be registered without journal ownership".into());
        }
        let identity = ProcessIdentity::current()?;
        if let Some(previous) = read_process_identity(root)?
            && previous != identity
            && previous.is_same_process_alive()?
        {
            return Err("another live process identity remains registered".into());
        }
        write_process_identity(root, &identity)?;
        Ok(Self {
            root: root.to_path_buf(),
            identity,
            active: true,
        })
    }

    fn remove(mut self) -> CliResult<()> {
        self.remove_inner()?;
        self.active = false;
        Ok(())
    }

    fn remove_inner(&self) -> CliResult<()> {
        let Some(current) = read_process_identity(&self.root)? else {
            return Ok(());
        };
        if current != self.identity {
            return Err("process identity changed before owner cleanup".into());
        }
        fs::remove_file(self.root.join(PROCESS_PID))
            .map_err(|error| format!("remove process identity: {error}"))?;
        sync_directory(&self.root, "process identity cleanup")
    }
}

impl Drop for ProcessIdentityGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = self.remove_inner();
        }
    }
}

struct LaunchLock {
    _lock: AdvisoryLock,
}

struct InferenceLineageLock {
    _run_lock: AdvisoryLock,
    _inference_lock: AdvisoryLock,
}

fn main() {
    let values: Vec<String> = env::args().skip(1).collect();
    if is_help_request(&values) {
        print_help();
        return;
    }
    let parsed = parse_args(values);
    let code = match parsed {
        Ok(args) => dispatch(args).err().unwrap_or(0),
        Err(error) => {
            eprintln!("xynoos-train: {error}");
            2
        }
    };
    if code != 0 {
        std::process::exit(code);
    }
}

fn dispatch(args: Args) -> Result<(), i32> {
    let command_started = std::time::Instant::now();
    if let Err(error) = validate_root(&args.root) {
        return Err(report(error));
    }
    let detached_child = env::var_os("XYNOOS_TRAIN_DETACHED_CHILD").is_some();
    if matches!(
        args.command,
        CommandKind::Run
            | CommandKind::Resume
            | CommandKind::Generate
            | CommandKind::ScoreValidation
    ) {
        ensure_artifact_root_outside_checkout(&args.root).map_err(report)?;
    }
    let _launch_lock = if (matches!(args.command, CommandKind::Run | CommandKind::Resume)
        && !detached_child)
        || args.command == CommandKind::Generate
        || args.command == CommandKind::ScoreValidation
    {
        Some(acquire_launch_lock(&args.root).map_err(report)?)
    } else {
        None
    };
    match args.command {
        CommandKind::Stop => {
            if let Err(error) = read_sidecar(&args.root) {
                return Err(report(error));
            }
            StopToken::write_request(&args.root).map_err(|error| report(format!("{error:?}")))?;
            println!(
                "{}",
                json!({"status":"stop_requested","artifact_root":args.root})
            );
            Ok(())
        }
        _ => {
            let config_path = args
                .config
                .as_deref()
                .ok_or_else(|| report("--config is required for this command".to_owned()))?;
            let mut prepared = prepare(config_path).map_err(report)?;
            validate_training_resource_envelope(
                args.command,
                &prepared.dataset_id,
                prepared.config.limits(),
                prepared.config.schedule().total_updates(),
                prepared.program_work,
            )
            .map_err(report)?;
            validate_program_work_authorization(
                args.command,
                &prepared.dataset_id,
                prepared.program_work.is_some(),
                args.approve_resource_policy,
                args.authorize_training_run,
            )
            .map_err(report)?;
            if matches!(args.command, CommandKind::Run | CommandKind::Resume)
                && prepared.dataset_id == OBJECTIVE_A_V4_DATASET_ID
            {
                let admission_record = args.admission_record.as_deref().ok_or_else(|| {
                    report("Objective A v4 requires --admission-record".to_owned())
                })?;
                let run_slot = args
                    .run_slot
                    .as_deref()
                    .ok_or_else(|| report("Objective A v4 requires --run-slot".to_owned()))?;
                validate_current_training_workflow_context(
                    run_slot,
                    &prepared.source_repository_id,
                    &hex(&prepared.config_sha256),
                )
                .map_err(report)?;
                validate_objective_a_admission_record(
                    admission_record,
                    config_path,
                    &prepared,
                    run_slot,
                )
                .map_err(report)?;
            } else if args.admission_record.is_some() || args.run_slot.is_some() {
                return Err(report(
                    "--admission-record and --run-slot are reserved for Objective A v4".to_owned(),
                ));
            }
            check_root_state(&args.root, &prepared, args.command).map_err(report)?;
            if matches!(args.command, CommandKind::Run | CommandKind::Resume)
                && live_run_lock(&args.root).map_err(report)?
            {
                return Err(report("another process owns this experiment lineage"));
            }
            let _generation_lineage_lock = if matches!(
                args.command,
                CommandKind::Generate | CommandKind::ScoreValidation
            ) {
                Some(acquire_generation_lineage_lock(&args.root).map_err(report)?)
            } else {
                None
            };
            match args.command {
                CommandKind::Validate => {
                    let result = validation_json(&prepared, &args.root).map_err(report)?;
                    println!("{result}");
                    Ok(())
                }
                CommandKind::Run | CommandKind::Resume => {
                    if args.detached && !detached_child {
                        let experiment_id = prepared.experiment_id.clone();
                        drop(prepared);
                        return detach(&args, config_path, &experiment_id);
                    }
                    let initial_recovery =
                        initial_sidecar_recovery(&args.root, &prepared).map_err(report)?;
                    if args.command == CommandKind::Run && !initial_recovery {
                        write_sidecar(&args.root, &prepared).map_err(report)?;
                    } else {
                        verify_sidecar(&args.root, &prepared).map_err(report)?;
                    }
                    execute(
                        &args.root,
                        &mut prepared,
                        args.command == CommandKind::Resume && !initial_recovery,
                    )
                    .map_err(report)
                }
                CommandKind::Status => {
                    verify_sidecar(&args.root, &prepared).map_err(report)?;
                    let progress = RunJournal::inspect(
                        &args.root,
                        prepared.config.digest(&prepared.identity),
                        prepared.config.limits(),
                    )
                    .map_err(|error| report(format!("{error:?}")))?;
                    let final_report = read_optional_json(&args.root.join("final-report.json"))?;
                    let failure_report =
                        read_optional_json(&args.root.join("failure-report.json"))?;
                    let failed_final = final_report.as_ref().is_some_and(|report| {
                        report.get("error").is_some()
                            || matches!(
                                report.get("stop_reason").and_then(Value::as_str),
                                Some("failure" | "numerical_failure")
                            )
                    });
                    println!(
                        "{}",
                        json!({
                            "status": if training_status_active(&args.root).map_err(report)? { "active" } else if failure_report.is_some() || failed_final { "failed" } else if final_report.is_some() { "finished" } else { "interrupted" },
                            "experiment_id": prepared.experiment_id,
                            "run_config_sha256": hex(&prepared.config.digest(&prepared.identity)),
                            "journal": {
                                "attempted_consumed_tokens": progress.attempted_consumed_tokens,
                                "attempted_supervised_tokens": progress.attempted_supervised_tokens,
                                "cumulative_work": progress.cumulative_work,
                                "active_runtime_ns": progress.active_runtime_ns,
                                "reserved_runtime_ns": progress.reserved_runtime_ns,
                                "attempted_updates": progress.attempted_updates,
                                "process_attempts": progress.process_attempts,
                                "checkpoint_sequence": progress.checkpoint_sequence,
                            },
                            "final_report": final_report,
                            "failure_report": failure_report,
                        })
                    );
                    Ok(())
                }
                CommandKind::InspectCheckpoint => {
                    verify_sidecar(&args.root, &prepared).map_err(report)?;
                    let data = CheckpointCodec::load(
                        &args.root,
                        &prepared.identity,
                        prepared.config,
                        prepared.tokenizer.model(),
                    )
                    .map_err(|error| report(format!("{error:?}")))?;
                    println!(
                        "{}",
                        json!({
                            "experiment_id": prepared.experiment_id,
                            "integrity_payload_sha256": hex(&data.digest),
                            "sha256": hex(&data.digest),
                            "configuration_sha256": hex(&data.configuration_digest),
                            "cursor": data.cursor,
                            "optimizer_step": data.optimizer_step,
                            "parameter_sha256": checkpoint_parameter_sha256(&data.parameters),
                            "first_moments_sha256": checkpoint_moment_sha256(b"XYNOOS-ADAMW-M1-V1\0", &data.first_moments),
                            "second_moments_sha256": checkpoint_moment_sha256(b"XYNOOS-ADAMW-M2-V1\0", &data.second_moments),
                            "first_moment_nonzero_values": checkpoint_nonzero_values(&data.first_moments),
                            "second_moment_nonzero_values": checkpoint_nonzero_values(&data.second_moments),
                            "beta1_power_bits": format!("{:016x}", data.beta1_power.to_bits()),
                            "beta2_power_bits": format!("{:016x}", data.beta2_power.to_bits()),
                            "counters": {
                                "committed_consumed_tokens": data.counters.committed_consumed_tokens,
                                "committed_supervised_tokens": data.counters.committed_supervised_tokens,
                                "completed_updates": data.counters.completed_updates,
                                "checkpoint_sequence": data.counters.checkpoint_sequence,
                            }
                        })
                    );
                    Ok(())
                }
                CommandKind::Generate => {
                    let generation = args
                        .generate
                        .as_ref()
                        .ok_or_else(|| report("generation arguments are required".to_owned()))?;
                    if generation.tokenizer_sha256 != hex(&prepared.identity.tokenizer_sha256()) {
                        return Err(report(
                            "tokenizer identity does not match --tokenizer-sha256",
                        ));
                    }
                    let work_limit = generation.work_limit.unwrap_or(
                        prepared
                            .config
                            .limits()
                            .cumulative_work()
                            .min(InferenceLimits::MAX_WORK_UNITS),
                    );
                    let memory_limit = generation.memory_limit_bytes.unwrap_or(
                        prepared
                            .config
                            .limits()
                            .owned_memory_bytes()
                            .min(prepared.config.autograd_limits().max_bytes()),
                    );
                    validate_inference_memory_cap(memory_limit).map_err(report)?;
                    if generation.prompt.len() > TokenizerLimits::MAX.input_bytes {
                        return Err(report("prompt exceeds the tokenizer input-byte limit"));
                    }
                    let inference_external_memory_bytes = prepared
                        .inference_external_memory_bytes
                        .checked_add(generation.prompt.capacity())
                        .and_then(|bytes| bytes.checked_add(INFERENCE_CLI_METADATA_BOUND))
                        .ok_or_else(|| report("inference source memory bound overflow"))?;
                    let model_memory_limit = memory_limit
                        .checked_sub(inference_external_memory_bytes)
                        .filter(|&bytes| bytes > 0)
                        .ok_or_else(|| {
                            report("retained dataset, tokenizer, prompt, and CLI state exceed the memory limit")
                        })?;
                    let runtime_limit = generation.runtime_limit_seconds.unwrap_or(
                        prepared
                            .config
                            .limits()
                            .max_attempt_runtime()
                            .as_secs()
                            .min(InferenceLimits::MAX_RUNTIME.as_secs()),
                    );
                    let runtime_duration = validate_inference_runtime_cap(
                        runtime_limit,
                        prepared.config.limits().max_attempt_runtime().as_secs(),
                    )
                    .map_err(report)?;
                    let remaining_runtime =
                        remaining_runtime(command_started, runtime_duration).map_err(report)?;
                    let context_limit = generation
                        .context_limit
                        .unwrap_or(InferenceLimits::MAX_CONTEXT_TOKENS);
                    if context_limit == 0 || context_limit > InferenceLimits::MAX_CONTEXT_TOKENS {
                        return Err(report(format!(
                            "context limit must be between 1 and {} for the current forward-work ceiling",
                            InferenceLimits::MAX_CONTEXT_TOKENS
                        )));
                    }
                    let limits = InferenceLimits::new(
                        context_limit,
                        generation.max_tokens,
                        work_limit,
                        model_memory_limit,
                        remaining_runtime,
                    )
                    .map_err(report)?;
                    let model = NativeInferenceModel::load_checkpoint(
                        &args.root,
                        &prepared.identity,
                        prepared.config,
                        prepared.tokenizer.model(),
                        limits,
                    )
                    .map_err(report)?;
                    let loading_memory_bound = inference_external_memory_bytes
                        .checked_add(model.loading_memory_bound_bytes())
                        .ok_or_else(|| report("loading memory bound overflow"))?;
                    if loading_memory_bound > memory_limit {
                        return Err(report("checkpoint loading exceeds the CLI memory limit"));
                    }
                    if generation.checkpoint_sha256 != hex(&model.checkpoint_sha256()) {
                        return Err(report(
                            "checkpoint identity does not match --checkpoint-sha256",
                        ));
                    }
                    let strategy = if generation.temperature == 0.0 {
                        if generation.top_k != 0 {
                            return Err(report("--top-k requires positive --temperature"));
                        }
                        DecodingStrategy::Greedy
                    } else {
                        DecodingStrategy::Sample {
                            temperature: generation.temperature,
                            top_k: generation.top_k,
                        }
                    };
                    let request =
                        GenerationRequest::new(generation.max_tokens, generation.seed, strategy)
                            .map_err(report)?;
                    let result = model
                        .generate(prepared.tokenizer.model(), &generation.prompt, request)
                        .map_err(report)?;
                    let output_memory_available = model_memory_limit
                        .checked_sub(result.owned_memory_peak_bytes)
                        .ok_or_else(|| {
                            report("generation exceeded its reserved memory limit".to_owned())
                        })?;
                    let output_bytes_limit =
                        (output_memory_available / 16).min(TokenizerLimits::MAX.output_bytes);
                    let output_memory_reservation = output_bytes_limit
                        .checked_mul(16)
                        .ok_or_else(|| report("output memory reservation overflow".to_owned()))?;
                    let generation_memory_bound = inference_external_memory_bytes
                        .checked_add(result.owned_memory_peak_bytes)
                        .and_then(|bytes| bytes.checked_add(output_memory_reservation))
                        .ok_or_else(|| report("generation memory bound overflow"))?;
                    let cli_owned_memory_bound = loading_memory_bound.max(generation_memory_bound);
                    if cli_owned_memory_bound > memory_limit {
                        return Err(report("generation and output exceed the CLI memory limit"));
                    }
                    let tokenizer_retained_bytes = prepared
                        .tokenizer
                        .model()
                        .retained_bytes()
                        .map_err(report)?;
                    let mut decode_limits = TokenizerLimits::MAX;
                    decode_limits.output_bytes = output_bytes_limit;
                    decode_limits.output_tokens = result.generated_token_ids.len();
                    decode_limits.buffer_bytes = tokenizer_retained_bytes
                        .checked_add(output_bytes_limit)
                        .ok_or_else(|| report("decode memory limit overflow".to_owned()))?
                        .min(TokenizerLimits::MAX.buffer_bytes);
                    let decoded_bytes = prepared
                        .tokenizer
                        .model()
                        .decode(
                            &result.generated_token_ids,
                            SpecialDecodePolicy::Omit,
                            decode_limits,
                        )
                        .map_err(|error| report(format!("generated token decode: {error:?}")))?;
                    let process_vm_hwm_before_output_bytes =
                        process_vm_hwm_bytes().or(result.process_vm_hwm_bytes);
                    let generated_text_is_utf8 = std::str::from_utf8(&decoded_bytes).is_ok();
                    let decoded = String::from_utf8_lossy(&decoded_bytes).into_owned();
                    let generated_bytes_hex = hex(&decoded_bytes);
                    let model_config = model.model_config();
                    let cli_elapsed_before_output_ms =
                        command_started.elapsed().as_secs_f64() * 1000.0;
                    if command_started.elapsed() > Duration::from_secs(runtime_limit) {
                        return Err(report("CLI inference exceeded its runtime limit"));
                    }
                    let output = json!({
                        "status": "generated",
                        "model": {
                            "model_id": xynoos_training::MODEL_ID,
                            "vocabulary": model_config.vocabulary,
                            "width": model_config.width,
                            "layers": model_config.layers,
                            "heads": model_config.heads,
                            "ffn": model_config.ffn,
                            "context": model_config.context,
                            "parameter_count": model.parameter_count(),
                            "source_revision": model.source_revision(),
                            "initialization_seed": model.initialization_seed(),
                            "checkpoint_optimizer_step": model.checkpoint_optimizer_step(),
                            "parameter_sha256": hex(&model.parameter_sha256()),
                        },
                        "checkpoint": {
                            "integrity_payload_sha256": hex(&model.checkpoint_sha256()),
                            "configuration_sha256": hex(&model.configuration_sha256()),
                            "bytes": model.checkpoint_bytes(),
                        },
                        "tokenizer": {
                            "algorithm": prepared.tokenizer.model().algorithm(),
                            "sha256": hex(&model.tokenizer_sha256()),
                            "prompt_token_ids": result.prompt_token_ids,
                        },
                        "generation": {
                            "seed": generation.seed,
                            "strategy": if generation.temperature == 0.0 { "greedy" } else { "sample" },
                            "temperature": generation.temperature,
                            "top_k": generation.top_k,
                            "max_new_tokens": generation.max_tokens,
                            "generated_token_ids": result.generated_token_ids,
                            "generated_text": decoded,
                            "generated_text_is_utf8": generated_text_is_utf8,
                            "generated_bytes_hex": generated_bytes_hex,
                            "finish_reason": result.finish_reason.as_str(),
                            "forward_passes": result.forward_passes,
                            "load_elapsed_ms": model.load_elapsed().as_secs_f64() * 1000.0,
                            "first_token_latency_ms": result.first_token_latency.map(|value| value.as_secs_f64() * 1000.0),
                            "generation_elapsed_ms": result.generation_elapsed.as_secs_f64() * 1000.0,
                            "tokens_per_second": result.tokens_per_second,
                            "load_work_units": result.load_work_units,
                            "tokenizer_work_limit_units": result.tokenizer_work_limit_units,
                            "forward_work_units": result.forward_work_units,
                            "inference_work_bound_units": result.inference_work_bound_units,
                            "loading_memory_bound_bytes": loading_memory_bound,
                            "model_owned_memory_peak_bytes": result.owned_memory_peak_bytes,
                            "output_memory_reservation_bytes": output_memory_reservation,
                            "inference_memory_bound_bytes": cli_owned_memory_bound,
                            "preparation_memory_policy": "immutable_training_memory_plan",
                            "process_vm_hwm_before_output_bytes": process_vm_hwm_before_output_bytes,
                            "cli_elapsed_before_output_ms": cli_elapsed_before_output_ms,
                        },
                    });
                    let output = serde_json::to_string(&output)
                        .map_err(|error| report(format!("generation JSON: {error}")))?;
                    if command_started.elapsed() > Duration::from_secs(runtime_limit) {
                        return Err(report("CLI inference exceeded its runtime limit"));
                    }
                    // Do not keep experiment admission locks while a consumer
                    // applies backpressure to stdout.
                    drop(_generation_lineage_lock);
                    drop(_launch_lock);
                    let mut stdout = std::io::stdout();
                    writeln!(stdout, "{output}")
                        .and_then(|()| stdout.flush())
                        .map_err(|error| report(format!("generation output: {error}")))?;
                    if let Some(bytes) = process_vm_hwm_bytes() {
                        eprintln!("xynoos-train: process_vm_hwm_after_output_bytes={bytes}");
                    }
                    Ok(())
                }
                CommandKind::ScoreValidation => {
                    let score = args.score_validation.as_ref().ok_or_else(|| {
                        report("validation scoring arguments are required".to_owned())
                    })?;
                    let output = score_validation(&prepared, &args.root, score, command_started)
                        .map_err(report)?;
                    let runtime_limit = score.runtime_limit_seconds.unwrap_or(
                        prepared
                            .config
                            .limits()
                            .max_attempt_runtime()
                            .as_secs()
                            .min(InferenceLimits::MAX_RUNTIME.as_secs()),
                    );
                    let runtime_duration = validate_inference_runtime_cap(
                        runtime_limit,
                        prepared.config.limits().max_attempt_runtime().as_secs(),
                    )
                    .map_err(report)?;
                    let mut stdout = std::io::stdout();
                    write_score_validation_output(
                        &output,
                        command_started,
                        runtime_duration,
                        _generation_lineage_lock,
                        _launch_lock,
                        &mut stdout,
                    )
                    .map_err(report)?;
                    Ok(())
                }
                CommandKind::Stop => unreachable!(),
            }
        }
    }
}

fn parse_args(args: Vec<String>) -> CliResult<Args> {
    if args.is_empty() {
        print_help();
        return Err("help".into());
    }
    let command = match args[0].as_str() {
        "validate" => CommandKind::Validate,
        "run" => CommandKind::Run,
        "resume" => CommandKind::Resume,
        "status" => CommandKind::Status,
        "stop" => CommandKind::Stop,
        "inspect-checkpoint" => CommandKind::InspectCheckpoint,
        "generate" => CommandKind::Generate,
        "score-validation" => CommandKind::ScoreValidation,
        _ => return Err("unknown command".into()),
    };
    let mut config = None;
    let mut admission_record = None;
    let mut run_slot = None;
    let mut root = None;
    let mut detached = false;
    let mut approve_resource_policy = false;
    let mut authorize_training_run = false;
    let mut prompt = None;
    let mut max_tokens = None;
    let mut seed = None;
    let mut temperature = None;
    let mut top_k = None;
    let mut checkpoint_sha256 = None;
    let mut tokenizer_sha256 = None;
    let mut task_index_sha256 = None;
    let mut work_limit = None;
    let mut memory_limit_bytes = None;
    let mut runtime_limit_seconds = None;
    let mut context_limit = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--config" if config.is_none() => {
                index += 1;
                config = Some(PathBuf::from(
                    args.get(index).ok_or("missing --config value")?,
                ));
            }
            "--artifact-root" if root.is_none() => {
                index += 1;
                root = Some(PathBuf::from(
                    args.get(index).ok_or("missing --artifact-root value")?,
                ));
            }
            "--admission-record"
                if admission_record.is_none()
                    && matches!(command, CommandKind::Run | CommandKind::Resume) =>
            {
                index += 1;
                admission_record = Some(PathBuf::from(
                    args.get(index).ok_or("missing --admission-record value")?,
                ));
            }
            "--run-slot"
                if run_slot.is_none()
                    && matches!(command, CommandKind::Run | CommandKind::Resume) =>
            {
                index += 1;
                run_slot = Some(args.get(index).ok_or("missing --run-slot value")?.clone());
            }
            "--detach"
                if !detached && matches!(command, CommandKind::Run | CommandKind::Resume) =>
            {
                detached = true;
            }
            "--approve-resource-policy"
                if !approve_resource_policy
                    && matches!(command, CommandKind::Run | CommandKind::Resume) =>
            {
                approve_resource_policy = true;
            }
            "--authorize-training-run"
                if !authorize_training_run
                    && matches!(command, CommandKind::Run | CommandKind::Resume) =>
            {
                authorize_training_run = true;
            }
            "--prompt" if command == CommandKind::Generate && prompt.is_none() => {
                index += 1;
                prompt = Some(args.get(index).ok_or("missing --prompt value")?.clone());
            }
            "--max-tokens" if command == CommandKind::Generate && max_tokens.is_none() => {
                index += 1;
                max_tokens = Some(parse_cli_value(
                    args.get(index).ok_or("missing --max-tokens value")?,
                    "maximum generated tokens",
                )?);
            }
            "--seed" if command == CommandKind::Generate && seed.is_none() => {
                index += 1;
                seed = Some(parse_cli_value(
                    args.get(index).ok_or("missing --seed value")?,
                    "generation seed",
                )?);
            }
            "--temperature" if command == CommandKind::Generate && temperature.is_none() => {
                index += 1;
                temperature = Some(parse_cli_value(
                    args.get(index).ok_or("missing --temperature value")?,
                    "temperature",
                )?);
            }
            "--top-k" if command == CommandKind::Generate && top_k.is_none() => {
                index += 1;
                top_k = Some(parse_cli_value(
                    args.get(index).ok_or("missing --top-k value")?,
                    "top-k",
                )?);
            }
            "--checkpoint-sha256"
                if matches!(
                    command,
                    CommandKind::Generate | CommandKind::ScoreValidation
                ) && checkpoint_sha256.is_none() =>
            {
                index += 1;
                checkpoint_sha256 = Some(
                    args.get(index)
                        .ok_or("missing --checkpoint-sha256 value")?
                        .clone(),
                );
            }
            "--tokenizer-sha256"
                if matches!(
                    command,
                    CommandKind::Generate | CommandKind::ScoreValidation
                ) && tokenizer_sha256.is_none() =>
            {
                index += 1;
                tokenizer_sha256 = Some(
                    args.get(index)
                        .ok_or("missing --tokenizer-sha256 value")?
                        .clone(),
                );
            }
            "--task-index-sha256"
                if command == CommandKind::ScoreValidation && task_index_sha256.is_none() =>
            {
                index += 1;
                task_index_sha256 = Some(
                    args.get(index)
                        .ok_or("missing --task-index-sha256 value")?
                        .clone(),
                );
            }
            "--work-limit"
                if matches!(
                    command,
                    CommandKind::Generate | CommandKind::ScoreValidation
                ) && work_limit.is_none() =>
            {
                index += 1;
                work_limit = Some(parse_cli_value(
                    args.get(index).ok_or("missing --work-limit value")?,
                    "work limit",
                )?);
            }
            "--memory-limit-bytes"
                if matches!(
                    command,
                    CommandKind::Generate | CommandKind::ScoreValidation
                ) && memory_limit_bytes.is_none() =>
            {
                index += 1;
                memory_limit_bytes = Some(parse_cli_value(
                    args.get(index)
                        .ok_or("missing --memory-limit-bytes value")?,
                    "memory limit",
                )?);
            }
            "--runtime-limit-seconds"
                if matches!(
                    command,
                    CommandKind::Generate | CommandKind::ScoreValidation
                ) && runtime_limit_seconds.is_none() =>
            {
                index += 1;
                runtime_limit_seconds = Some(parse_cli_value(
                    args.get(index)
                        .ok_or("missing --runtime-limit-seconds value")?,
                    "runtime limit",
                )?);
            }
            "--context-limit"
                if matches!(
                    command,
                    CommandKind::Generate | CommandKind::ScoreValidation
                ) && context_limit.is_none() =>
            {
                index += 1;
                context_limit = Some(parse_cli_value(
                    args.get(index).ok_or("missing --context-limit value")?,
                    "context limit",
                )?);
            }
            _ => return Err(format!("unknown or duplicate argument: {}", args[index])),
        }
        index += 1;
    }
    let root = root.ok_or("--artifact-root is required")?;
    if !root.is_absolute()
        || root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("--artifact-root must be an absolute path without parent traversal".into());
    }
    if command != CommandKind::Stop && config.is_none() {
        return Err("--config is required".into());
    }
    if command == CommandKind::Stop && config.is_some() {
        return Err("stop accepts only --artifact-root".into());
    }
    let generate = if command == CommandKind::Generate {
        let checkpoint_sha256 = checkpoint_sha256
            .clone()
            .ok_or("--checkpoint-sha256 is required")?;
        let tokenizer_sha256 = tokenizer_sha256
            .clone()
            .ok_or("--tokenizer-sha256 is required")?;
        if !is_sha256_hex(&checkpoint_sha256) || !is_sha256_hex(&tokenizer_sha256) {
            return Err(
                "checkpoint and tokenizer identities must be lowercase SHA-256 values".into(),
            );
        }
        Some(GenerateArgs {
            prompt: prompt.clone().ok_or("--prompt is required")?,
            max_tokens: max_tokens.ok_or("--max-tokens is required")?,
            seed: seed.ok_or("--seed is required")?,
            temperature: temperature.unwrap_or(0.0),
            top_k: top_k.unwrap_or(0),
            checkpoint_sha256,
            tokenizer_sha256,
            work_limit,
            memory_limit_bytes,
            runtime_limit_seconds,
            context_limit,
        })
    } else {
        None
    };
    let score_validation = if command == CommandKind::ScoreValidation {
        if prompt.is_some()
            || max_tokens.is_some()
            || seed.is_some()
            || temperature.is_some()
            || top_k.is_some()
        {
            return Err(
                "prompt and decoding arguments are not accepted by score-validation".into(),
            );
        }
        let checkpoint_sha256 = checkpoint_sha256
            .clone()
            .ok_or("--checkpoint-sha256 is required")?;
        let tokenizer_sha256 = tokenizer_sha256
            .clone()
            .ok_or("--tokenizer-sha256 is required")?;
        let task_index_sha256 = task_index_sha256
            .clone()
            .ok_or("--task-index-sha256 is required")?;
        if !is_sha256_hex(&checkpoint_sha256)
            || !is_sha256_hex(&tokenizer_sha256)
            || !is_sha256_hex(&task_index_sha256)
        {
            return Err(
                "checkpoint, tokenizer, and task-index identities must be lowercase SHA-256 values"
                    .into(),
            );
        }
        Some(ScoreValidationArgs {
            checkpoint_sha256,
            tokenizer_sha256,
            task_index_sha256,
            work_limit,
            memory_limit_bytes,
            runtime_limit_seconds,
            context_limit,
        })
    } else {
        None
    };
    if !matches!(
        command,
        CommandKind::Generate | CommandKind::ScoreValidation
    ) && (prompt.is_some()
        || max_tokens.is_some()
        || seed.is_some()
        || checkpoint_sha256.is_some()
        || tokenizer_sha256.is_some()
        || task_index_sha256.is_some()
        || work_limit.is_some()
        || memory_limit_bytes.is_some()
        || runtime_limit_seconds.is_some()
        || context_limit.is_some()
        || temperature.is_some()
        || top_k.is_some())
    {
        return Err("inference arguments require generate or score-validation".into());
    }
    Ok(Args {
        command,
        config,
        admission_record,
        run_slot,
        root,
        detached,
        approve_resource_policy,
        authorize_training_run,
        generate,
        score_validation,
    })
}

fn is_help_request(args: &[String]) -> bool {
    let help = |value: &str| matches!(value, "--help" | "-h");
    match args {
        [only] if help(only) => true,
        [command, option]
            if help(option)
                && matches!(
                    command.as_str(),
                    "validate"
                        | "run"
                        | "resume"
                        | "status"
                        | "stop"
                        | "inspect-checkpoint"
                        | "generate"
                        | "score-validation"
                ) =>
        {
            true
        }
        _ => false,
    }
}

fn validate_program_work_authorization(
    command: CommandKind,
    dataset_id: &str,
    has_program_work: bool,
    approve_resource_policy: bool,
    authorize_training_run: bool,
) -> CliResult<()> {
    if !matches!(command, CommandKind::Run | CommandKind::Resume) {
        return Ok(());
    }
    if has_program_work && dataset_id != OBJECTIVE_A_V4_DATASET_ID {
        return Err("program_work authorization is reserved for Objective A v4".into());
    }
    require_program_work_for_dataset(dataset_id, has_program_work)?;
    if !has_program_work {
        return Ok(());
    }
    if !approve_resource_policy {
        return Err("Objective A program-work runs require --approve-resource-policy".into());
    }
    if !authorize_training_run {
        return Err("Objective A program-work runs require --authorize-training-run".into());
    }
    Ok(())
}

fn validate_training_resource_envelope(
    command: CommandKind,
    dataset_id: &str,
    limits: RunLimits,
    scheduled_updates: u64,
    program_work: Option<ProgramWorkBudget>,
) -> CliResult<()> {
    if !matches!(command, CommandKind::Run | CommandKind::Resume) {
        return Ok(());
    }
    let objective_a_v4 = dataset_id == OBJECTIVE_A_V4_DATASET_ID;
    if objective_a_v4 && program_work != Some(OBJECTIVE_A_V4_PROGRAM_WORK_BUDGET) {
        return Err("Objective A v4 requires its frozen program_work envelope".into());
    }
    if !objective_a_v4 && program_work.is_some() {
        return Err("program_work authorization is reserved for Objective A v4".into());
    }
    let (max_runtime, max_attempt_runtime, max_updates, max_tokens) = if objective_a_v4 {
        (
            Duration::from_secs(180),
            MAX_ATTEMPT_RUNTIME,
            15,
            MAX_GENERIC_TOKENS,
        )
    } else {
        (
            MAX_GENERIC_RUNTIME,
            MAX_ATTEMPT_RUNTIME,
            MAX_GENERIC_UPDATES,
            MAX_GENERIC_TOKENS,
        )
    };
    if limits.cumulative_work() > MAX_LINEAGE_WORK
        || limits.max_runtime() > max_runtime
        || limits.max_attempt_runtime() > max_attempt_runtime
        || limits.max_process_attempts() > MAX_AUTHORIZED_PROCESS_ATTEMPTS
        || limits.max_updates() > max_updates
        || scheduled_updates
            > if objective_a_v4 {
                14
            } else {
                MAX_GENERIC_UPDATES
            }
        || limits.consumed_tokens() > max_tokens
        || limits.supervised_tokens() > max_tokens
    {
        return Err(if objective_a_v4 {
            "Objective A v4 configuration exceeds its approved resource envelope".into()
        } else {
            "training configuration exceeds the existing generic resource ceilings".into()
        });
    }
    Ok(())
}

struct TrainingWorkflowContext<'a> {
    run_slot: &'a str,
    repository_id: &'a str,
    github_actions: Option<&'a str>,
    event_name: Option<&'a str>,
    git_ref: Option<&'a str>,
    workflow_ref: Option<&'a str>,
    run_attempt: Option<&'a str>,
    run_id: Option<&'a str>,
    environment_slot: Option<&'a str>,
}

fn validate_training_workflow_context(context: TrainingWorkflowContext<'_>) -> CliResult<()> {
    let TrainingWorkflowContext {
        run_slot,
        repository_id,
        github_actions,
        event_name,
        git_ref,
        workflow_ref,
        run_attempt,
        run_id,
        environment_slot,
    } = context;
    let expected_workflow_ref =
        format!("{repository_id}/.github/workflows/train-cpu.yml@refs/heads/main");
    if github_actions != Some("true")
        || event_name != Some("workflow_dispatch")
        || git_ref != Some("refs/heads/main")
        || workflow_ref != Some(expected_workflow_ref.as_str())
        || run_attempt != Some("1")
        || !run_id.is_some_and(|value| {
            !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
        })
        || environment_slot != Some(run_slot)
        || !matches!(
            run_slot,
            "qualification-1" | "qualification-2" | "qualification-3" | "first-training"
        )
    {
        return Err(
            "Objective A v4 training is restricted to its admitted main-branch workflow dispatch"
                .into(),
        );
    }
    Ok(())
}

fn validate_current_training_workflow_context(
    run_slot: &str,
    repository_id: &str,
    config_sha256: &str,
) -> CliResult<()> {
    let github_actions = env::var("GITHUB_ACTIONS").ok();
    let event_name = env::var("GITHUB_EVENT_NAME").ok();
    let git_ref = env::var("GITHUB_REF").ok();
    let workflow_ref = env::var("GITHUB_WORKFLOW_REF").ok();
    let run_attempt = env::var("GITHUB_RUN_ATTEMPT").ok();
    let run_id = env::var("GITHUB_RUN_ID").ok();
    let head_sha = env::var("GITHUB_SHA").ok();
    let environment_slot = env::var("XYNOOS_RUN_SLOT").ok();
    validate_training_workflow_context(TrainingWorkflowContext {
        run_slot,
        repository_id,
        github_actions: github_actions.as_deref(),
        event_name: event_name.as_deref(),
        git_ref: git_ref.as_deref(),
        workflow_ref: workflow_ref.as_deref(),
        run_attempt: run_attempt.as_deref(),
        run_id: run_id.as_deref(),
        environment_slot: environment_slot.as_deref(),
    })?;
    let run_id = run_id.ok_or("GitHub Actions run ID is unavailable")?;
    let run_attempt = run_attempt
        .ok_or("GitHub Actions run attempt is unavailable")?
        .parse::<u64>()
        .map_err(|_| "GitHub Actions run attempt is invalid")?;
    let head_sha = head_sha.ok_or("GitHub Actions head SHA is unavailable")?;
    let token = env::var("GH_TOKEN")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or("authenticated GitHub Actions token is unavailable")?;
    let response = authenticated_workflow_run(repository_id, &run_id, &token)?;
    validate_workflow_run_metadata(
        &response,
        repository_id,
        &run_id,
        run_attempt,
        &head_sha,
        run_slot,
        config_sha256,
    )
}

fn authenticated_workflow_run(repository_id: &str, run_id: &str, token: &str) -> CliResult<Value> {
    let endpoint = format!("repos/{repository_id}/actions/runs/{run_id}");
    let mut child = Command::new("gh")
        .args(["api", endpoint.as_str()])
        .env("GH_TOKEN", token)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "could not start the GitHub CLI to verify the active workflow run")?;
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = child
                    .wait_with_output()
                    .map_err(|_| "could not read the GitHub Actions run identity")?;
                if !status.success() || output.stdout.len() > 64 * 1024 {
                    return Err(
                        "GitHub API did not return a bounded active workflow identity".into(),
                    );
                }
                return serde_json::from_slice(&output.stdout)
                    .map_err(|_| "GitHub API returned an invalid workflow identity JSON".into());
            }
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("GitHub API workflow identity lookup exceeded 10 seconds".into());
            }
            Err(_) => return Err("could not inspect the GitHub API identity process".into()),
        }
    }
}

fn validate_workflow_run_metadata(
    run: &Value,
    repository_id: &str,
    run_id: &str,
    run_attempt: u64,
    head_sha: &str,
    run_slot: &str,
    config_sha256: &str,
) -> CliResult<()> {
    let expected_id = run_id
        .parse::<u64>()
        .map_err(|_| "GitHub Actions run ID is invalid")?;
    let expected_title = format!("XYNOOS Objective A v4 {run_slot} {config_sha256}");
    let repository_matches = run
        .get("repository")
        .and_then(Value::as_object)
        .and_then(|repository| repository.get("full_name"))
        .and_then(Value::as_str)
        == Some(repository_id);
    if run.get("id").and_then(Value::as_u64) != Some(expected_id)
        || run.get("run_attempt").and_then(Value::as_u64) != Some(run_attempt)
        || run_attempt != 1
        || run.get("event").and_then(Value::as_str) != Some("workflow_dispatch")
        || run.get("status").and_then(Value::as_str) != Some("in_progress")
        || !run.get("conclusion").is_some_and(Value::is_null)
        || run.get("head_branch").and_then(Value::as_str) != Some("main")
        || run.get("head_sha").and_then(Value::as_str) != Some(head_sha)
        || run.get("path").and_then(Value::as_str) != Some(".github/workflows/train-cpu.yml")
        || run.get("display_title").and_then(Value::as_str) != Some(expected_title.as_str())
        || !repository_matches
    {
        return Err(
            "authenticated GitHub Actions run does not match this admitted training slot".into(),
        );
    }
    Ok(())
}

fn require_admission_conditions(admission: &Value, run_slot: &str) -> CliResult<()> {
    if !matches!(
        run_slot,
        "qualification-1" | "qualification-2" | "qualification-3" | "first-training"
    ) {
        return Err("Objective A v4 admission slot is invalid".into());
    }
    const QUALIFICATION_CONDITIONS: &[&str] = &[
        "accepted_source_sha_confirmed",
        "aggregate_experiment_budget_approved",
        "dataset_tokenizer_verified",
        "engine_accepted_by_owner",
        "exact_head_foundation_ci_passed",
        "external_recovery_exercise_passed",
        "immutable_configuration_verified",
        "independent_review_completed",
        "private_checkpoint_destination_approved",
        "resource_policy_approved",
        "scientific_protocol_accepted",
        "synthetic_recovery_exercise_authorized",
        "three_workload_qualifications_authorized",
    ];
    const FIRST_TRAINING_CONDITIONS: &[&str] = &[
        "accepted_source_sha_confirmed",
        "aggregate_experiment_budget_approved",
        "dataset_tokenizer_verified",
        "engine_accepted_by_owner",
        "exact_head_foundation_ci_passed",
        "external_recovery_exercise_passed",
        "first_training_dispatch_authorized",
        "immutable_configuration_verified",
        "independent_review_completed",
        "private_checkpoint_destination_approved",
        "resource_policy_approved",
        "scientific_protocol_accepted",
        "synthetic_recovery_exercise_authorized",
        "three_workload_qualifications_authorized",
        "three_workload_qualifications_passed",
    ];
    let required = if run_slot == "first-training" {
        FIRST_TRAINING_CONDITIONS
    } else {
        QUALIFICATION_CONDITIONS
    };
    let conditions = admission
        .get("conditions")
        .and_then(Value::as_object)
        .ok_or("training admission conditions are missing")?;
    for name in required {
        let condition = conditions
            .get(*name)
            .and_then(Value::as_object)
            .ok_or_else(|| format!("training admission condition is missing: {name}"))?;
        if condition.get("passed").and_then(Value::as_bool) != Some(true)
            || condition
                .get("evidence")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
            || !condition
                .get("evidence_ref")
                .and_then(Value::as_str)
                .is_some_and(|reference| {
                    [
                        "github-actions:",
                        "human-review:",
                        "owner-instruction:",
                        "private-store:",
                        "repository:",
                        "review-session:",
                    ]
                    .iter()
                    .any(|prefix| reference.starts_with(prefix))
                })
        {
            return Err(format!(
                "training admission condition is not evidenced: {name}"
            ));
        }
    }
    if run_slot == "first-training"
        && admission.get("admission_status").and_then(Value::as_str) != Some("ready")
    {
        return Err("first-training admission record is not ready".into());
    }
    Ok(())
}

fn validate_objective_a_admission_record(
    record_path: &Path,
    config_path: &Path,
    prepared: &Prepared,
    run_slot: &str,
) -> CliResult<()> {
    let record_path = canonicalize_non_symlink(record_path)
        .map_err(|error| format!("admission record path: {error}"))?;
    let config_path = canonicalize_non_symlink(config_path)
        .map_err(|error| format!("configuration path: {error}"))?;
    let config_root = config_path
        .parent()
        .ok_or("configuration path has no repository root")?;
    let expected_record = config_root.join("docs/reports/TASK-006-U-TRAINING-ADMISSION.json");
    if record_path != expected_record {
        return Err(
            "Objective A v4 admission must use the record beside its tracked configuration".into(),
        );
    }
    let metadata = fs::symlink_metadata(&record_path)
        .map_err(|error| format!("admission record metadata: {error}"))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > 1024 * 1024 {
        return Err("admission record must be a regular file no larger than 1 MiB".into());
    }
    let raw = read_bounded(&record_path, 1024 * 1024)?;
    let admission: Value =
        serde_json::from_slice(&raw).map_err(|_| "training admission record is invalid JSON")?;
    if admission.get("schema_version").and_then(Value::as_u64) != Some(2) {
        return Err("training admission record has an unsupported schema".into());
    }
    let experiment = admission
        .get("experiment")
        .and_then(Value::as_object)
        .ok_or("training admission experiment identity is missing")?;
    if experiment.get("config_path").and_then(Value::as_str)
        != Some("task006-objective-a-v4-run.json")
        || experiment.get("config_raw_sha256").and_then(Value::as_str)
            != Some(hex(&prepared.config_sha256).as_str())
        || experiment
            .get("config_typed_sha256")
            .and_then(Value::as_str)
            != Some(hex(&prepared.config.digest(&prepared.identity)).as_str())
        || experiment.get("experiment_id").and_then(Value::as_str)
            != Some(prepared.experiment_id.as_str())
        || experiment.get("model_id").and_then(Value::as_str) != Some("xynoos-cyber-0.1")
        || experiment.get("source_revision").and_then(Value::as_str)
            != Some(prepared.source_revision.as_str())
        || experiment.get("dataset_id").and_then(Value::as_str)
            != Some(prepared.dataset_id.as_str())
        || experiment
            .get("dataset_manifest_sha256")
            .and_then(Value::as_str)
            != Some(hex(&prepared.identity.dataset_manifest_sha256()).as_str())
        || experiment.get("tokenizer_sha256").and_then(Value::as_str)
            != Some(hex(&prepared.identity.tokenizer_sha256()).as_str())
        || admission.get("accepted_source_sha").and_then(Value::as_str)
            != Some(prepared.source_revision.as_str())
    {
        return Err(
            "training admission identity differs from the prepared Objective A v4 run".into(),
        );
    }
    require_admission_conditions(&admission, run_slot)?;
    let validator = config_root.join("tools/validate_training_admission.py");
    let phase = if run_slot == "first-training" {
        "first-training"
    } else {
        "qualification"
    };
    let result = Command::new("python3")
        .arg(validator)
        .arg(record_path)
        .args(["--phase", phase])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|_| "could not run the full Objective A v4 admission validator")?;
    if !result.status.success() {
        return Err("the full Objective A v4 admission validator rejected the record".into());
    }
    Ok(())
}

fn require_program_work_for_dataset(dataset_id: &str, has_program_work: bool) -> CliResult<()> {
    if dataset_id == OBJECTIVE_A_V4_DATASET_ID && !has_program_work {
        return Err("Objective A v4 requires its immutable program_work envelope".into());
    }
    Ok(())
}

fn remaining_runtime(started: std::time::Instant, limit: Duration) -> CliResult<Duration> {
    limit
        .checked_sub(started.elapsed())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| "CLI inference runtime limit expired during source admission".into())
}

fn validate_inference_runtime_cap(
    runtime_limit_seconds: u64,
    immutable_attempt_limit_seconds: u64,
) -> CliResult<Duration> {
    if runtime_limit_seconds == 0
        || runtime_limit_seconds > InferenceLimits::MAX_RUNTIME.as_secs()
        || runtime_limit_seconds > immutable_attempt_limit_seconds
    {
        return Err(format!(
            "inference runtime limit must be positive and no greater than the immutable attempt limit or {} seconds",
            InferenceLimits::MAX_RUNTIME.as_secs()
        ));
    }
    Ok(Duration::from_secs(runtime_limit_seconds))
}

fn validate_inference_memory_cap(memory_limit: usize) -> CliResult<()> {
    if memory_limit == 0 || memory_limit > ResourceLimits::MAX_BYTES {
        return Err(format!(
            "inference memory limit must be positive and no greater than the {}-byte project ceiling",
            ResourceLimits::MAX_BYTES
        ));
    }
    Ok(())
}

fn tokenizer_encoding_work_bound(merge_count: usize, input_bytes: usize) -> CliResult<u64> {
    if merge_count == 0 || input_bytes < 2 {
        return Ok(0);
    }
    let windows = input_bytes - 1;
    let successful_passes = merge_count.min(windows);
    let scan_passes = successful_passes
        .checked_add(1)
        .ok_or("tokenizer work bound overflow")?;
    let binary_search_steps = usize::BITS - merge_count.leading_zeros();
    let per_window_work = (binary_search_steps as usize)
        .checked_add(1)
        .ok_or("tokenizer work bound overflow")?;
    let total = windows
        .checked_mul(per_window_work)
        .and_then(|work| work.checked_mul(scan_passes))
        .and_then(|work| {
            successful_passes
                .checked_mul(input_bytes)
                .and_then(|replace_work| work.checked_add(replace_work))
        })
        .and_then(|work| work.checked_add(input_bytes))
        .ok_or("tokenizer work bound overflow")?;
    u64::try_from(total).map_err(|_| "tokenizer work bound does not fit in u64".into())
}

fn validation_preparation_work_bounds(
    merge_count: usize,
    records: &[DocumentRecord],
    source_byte_limit: usize,
) -> CliResult<(u64, u64)> {
    let mut validation_records = 0usize;
    let mut source_work = u64::try_from(
        INFERENCE_CLI_METADATA_BOUND
            .checked_mul(4)
            .ok_or("task-index preparation work bound overflow")?,
    )
    .map_err(|_| "task-index preparation work bound does not fit in u64")?;
    let mut tokenizer_work = 0u64;
    for record in records
        .iter()
        .filter(|record| record.split == Split::Validation)
    {
        if record.byte_length > source_byte_limit {
            return Err("validation source exceeds its immutable byte limit".into());
        }
        let one_encoding = tokenizer_encoding_work_bound(merge_count, record.byte_length)?;
        let four_encodings = one_encoding
            .checked_mul(4)
            .ok_or("tokenizer preparation work bound overflow")?;
        tokenizer_work = tokenizer_work
            .checked_add(four_encodings)
            .ok_or("tokenizer preparation work bound overflow")?;
        let payload_source_work = u64::try_from(record.byte_length)
            .map_err(|_| "validation payload size does not fit in u64")?
            .checked_mul(3)
            .ok_or("validation source work bound overflow")?;
        source_work = source_work
            .checked_add(payload_source_work)
            .ok_or("validation source work bound overflow")?;
        validation_records += 1;
    }
    if validation_records != 12 {
        return Err("validation tokenizer admission requires exactly twelve source records".into());
    }
    Ok((source_work, tokenizer_work))
}

fn parse_cli_value<T: std::str::FromStr>(value: &str, label: &str) -> CliResult<T> {
    value.parse().map_err(|_| format!("invalid {label}"))
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(is_lower_hex)
}

fn training_stream_config(tokenizer_limits: TokenizerLimits) -> StreamConfig {
    StreamConfig {
        batch: BatchConfig {
            sequence_length: MODEL_T,
            stride: MODEL_T,
            batch_size: 1,
            tail: Tail::Pad,
            pad_final_batch: false,
        },
        boundaries: Boundaries {
            bos: true,
            eos: true,
        },
        tokenizer_limits,
    }
}

fn prepare(config_path: &Path) -> CliResult<Prepared> {
    let config_path =
        canonicalize_non_symlink(config_path).map_err(|e| format!("config path: {e}"))?;
    let metadata =
        fs::symlink_metadata(&config_path).map_err(|e| format!("config metadata: {e}"))?;
    let config_file_bytes = usize::try_from(metadata.len())
        .map_err(|_| "configuration size does not fit this platform")?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || config_file_bytes > CONFIG_MAX {
        return Err("configuration must be a regular file no larger than 16 KiB".into());
    }
    let raw_config = read_bounded(&config_path, CONFIG_MAX)?;
    let value: Value =
        serde_json::from_slice(&raw_config).map_err(|_| "invalid JSON configuration")?;
    let top = object_with_optional(
        &value,
        &[
            "schema_version",
            "experiment_id",
            "repository_id",
            "source_revision",
            "source_kind",
            "dataset_root",
            "tokenizer_artifact",
            "tokenizer_fit_record",
            "dataset_id",
            "dataset_manifest_sha256",
            "tokenizer_sha256",
            "optimizer",
            "schedule",
            "limits",
            "memory",
            "autograd",
            "gradient_clip",
            "seed",
        ],
        &["evaluation", "program_work"],
    )?;
    if u64_value(top, "schema_version")? != 2 {
        return Err("unsupported configuration schema".into());
    }
    let experiment_id = string_value(top, "experiment_id")?.to_owned();
    if experiment_id.is_empty()
        || experiment_id.len() > 96
        || !experiment_id.as_bytes()[0].is_ascii_alphanumeric()
        || !experiment_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err("experiment_id must be a nonempty immutable identifier".into());
    }
    let source_revision = string_value(top, "source_revision")?.to_owned();
    if source_revision.len() != 40 || !source_revision.bytes().all(is_lower_hex) {
        return Err("source_revision must be a lowercase 40-character commit SHA".into());
    }
    let repository_id = string_value(top, "repository_id")?;
    let source_identity = attest_source_checkout(
        Path::new(env!("CARGO_MANIFEST_DIR")),
        repository_id,
        &source_revision,
    )
    .map_err(|error| format!("source identity: {error}"))?;
    let source_repository_id = source_identity.repository_id().to_owned();
    let verified_source_revision = source_identity.revision().to_owned();
    if string_value(top, "source_kind")? != "manifest-v1-stream" {
        return Err("unsupported source_kind; only manifest-v1-stream is admitted".into());
    }
    let config_dir = config_path
        .parent()
        .ok_or("configuration has no parent directory")?;
    let dataset_root = resolve_config_path(config_dir, string_value(top, "dataset_root")?)?;
    let tokenizer_path = resolve_config_path(config_dir, string_value(top, "tokenizer_artifact")?)?;
    let fit_path = resolve_config_path(config_dir, string_value(top, "tokenizer_fit_record")?)?;

    let limits_obj = object(
        required(top, "limits")?,
        &[
            "microbatches_per_update",
            "max_updates",
            "consumed_tokens",
            "supervised_tokens",
            "cumulative_work",
            "owned_memory_bytes",
            "max_runtime_seconds",
            "max_attempt_runtime_seconds",
            "max_process_attempts",
            "checkpoint_every_updates",
            "validation_every_updates",
        ],
    )?;
    let owned = usize_value(limits_obj, "owned_memory_bytes")?;
    let memory_obj = object(required(top, "memory")?, &["data_allowance_bytes"])?;
    let memory =
        TrainingMemoryPlan::candidate(usize_value(memory_obj, "data_allowance_bytes")?, owned)
            .map_err(|error| format!("memory plan: {error:?}"))?;
    let run_limits = RunLimits::new(
        usize_value(limits_obj, "microbatches_per_update")?,
        u64_value(limits_obj, "max_updates")?,
        u64_value(limits_obj, "consumed_tokens")?,
        u64_value(limits_obj, "supervised_tokens")?,
        u64_value(limits_obj, "cumulative_work")?,
        owned,
        Duration::from_secs(u64_value(limits_obj, "max_runtime_seconds")?),
        Duration::from_secs(u64_value(limits_obj, "max_attempt_runtime_seconds")?),
        u64_value(limits_obj, "checkpoint_every_updates")?,
        u64_value(limits_obj, "validation_every_updates")?,
    )
    .map_err(|error| format!("run limits: {error:?}"))?
    .with_max_process_attempts(u64_value(limits_obj, "max_process_attempts")?)
    .map_err(|error| format!("process attempt limit: {error:?}"))?;
    let program_work =
        parse_program_work_budget(top.get("program_work"), run_limits.cumulative_work())?;
    let autograd_obj = object(
        required(top, "autograd")?,
        &["bytes", "values", "operations", "work"],
    )?;
    let autograd = ResourceLimits::new(
        usize_value(autograd_obj, "bytes")?,
        usize_value(autograd_obj, "values")?,
        usize_value(autograd_obj, "operations")?,
        usize_value(autograd_obj, "work")?,
    );
    if autograd.max_bytes() != usize_value(autograd_obj, "bytes")?
        || autograd.max_values() != usize_value(autograd_obj, "values")?
        || autograd.max_operations() != usize_value(autograd_obj, "operations")?
        || autograd.max_work() != usize_value(autograd_obj, "work")?
    {
        return Err("autograd caps exceed accepted project limits".into());
    }
    let optimizer_obj = object(
        required(top, "optimizer")?,
        &["beta1", "beta2", "epsilon", "weight_decay"],
    )?;
    let optimizer = AdamWConfig::new(
        f32_value(optimizer_obj, "beta1")?,
        f32_value(optimizer_obj, "beta2")?,
        f32_value(optimizer_obj, "epsilon")?,
        f32_value(optimizer_obj, "weight_decay")?,
    )
    .map_err(|error| format!("optimizer: {error:?}"))?;
    let schedule_obj = object(
        required(top, "schedule")?,
        &["total_updates", "warmup_updates", "peak_rate", "final_rate"],
    )?;
    let schedule = LinearWarmupDecay::new(
        u64_value(schedule_obj, "total_updates")?,
        u64_value(schedule_obj, "warmup_updates")?,
        f32_value(schedule_obj, "peak_rate")?,
        f32_value(schedule_obj, "final_rate")?,
    )
    .map_err(|error| format!("schedule: {error:?}"))?;
    let gradient_clip = match required(top, "gradient_clip")? {
        Value::Null => None,
        value => Some(as_f32(value, "gradient_clip")?),
    };
    let config = TrainingConfig::new(
        optimizer,
        schedule,
        run_limits,
        memory,
        autograd,
        gradient_clip,
        u64_value(top, "seed")?,
    )
    .map_err(|error| format!("training configuration: {error:?}"))?;
    let evaluation_limits = if let Some(value) = top.get("evaluation") {
        let evaluation = object(
            value,
            &[
                "max_batches",
                "max_consumed_tokens",
                "max_forward_work",
                "max_source_bytes",
                "max_batch_positions",
            ],
        )?;
        EvaluationLimits::new(
            u64_value(evaluation, "max_batches")?,
            u64_value(evaluation, "max_consumed_tokens")?,
            u64_value(evaluation, "max_forward_work")?,
            usize_value(evaluation, "max_source_bytes")?,
            usize_value(evaluation, "max_batch_positions")?,
        )
    } else {
        EvaluationLimits::new(
            1,
            65_536,
            ResourceLimits::MAX_WORK as u64,
            owned.min(64 * 1024 * 1024),
            65_536,
        )
    }
    .map_err(|error| format!("evaluation limits: {error:?}"))?;
    let config = config
        .with_validation_limits(evaluation_limits)
        .map_err(|error| format!("training evaluation policy: {error:?}"))?;

    let mut data_limits = DatasetLimits::MAX;
    // Train and validation streams are simultaneously live in Trainer. Split
    // reader and dataset-buffer reservations between both concrete streams.
    let per_stream_dataset_bytes = memory.dataset_buffer_bytes() / 2;
    let document_bytes = (per_stream_dataset_bytes / 2).max(1);
    let stream_buffer = per_stream_dataset_bytes
        .checked_sub(document_bytes)
        .ok_or("invalid dataset buffer split")?;
    let per_stream_reader_bytes = memory.reader_buffer_bytes() / 2;
    if stream_buffer < 4096 {
        return Err("dataset allowance is too small for the fixed training stream".into());
    }
    data_limits.metadata_bytes = memory.dataset_metadata_bytes();
    data_limits.document_bytes = document_bytes.min(DatasetLimits::MAX.document_bytes);
    data_limits.reader_bytes = per_stream_reader_bytes;
    data_limits.token_buffer_bytes = stream_buffer;
    data_limits.sequence_length = MODEL_T;
    data_limits.batch_size = 1;
    data_limits.batch_positions = MODEL_T;
    let dataset = ManifestValidator::open(&dataset_root, data_limits)
        .map_err(|error| format!("dataset admission: {error:?}"))?;

    let tokenizer_meta =
        fs::symlink_metadata(&tokenizer_path).map_err(|e| format!("tokenizer metadata: {e}"))?;
    if !tokenizer_meta.is_file() || tokenizer_meta.file_type().is_symlink() {
        return Err("tokenizer artifact must be a regular non-symlink file".into());
    }
    let artifact_size = usize::try_from(tokenizer_meta.len())
        .map_err(|_| "tokenizer artifact size does not fit this platform")?;
    let token_cap = memory.tokenizer_buffer_bytes();
    if artifact_size
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(4096))
        .is_none_or(|bytes| bytes > token_cap)
    {
        return Err(
            "tokenizer artifact and retained model exceed the reserved tokenizer budget".into(),
        );
    }
    let mut tokenizer_limits = TokenizerLimits::MAX;
    tokenizer_limits.buffer_bytes = token_cap - artifact_size;
    tokenizer_limits.artifact_bytes = tokenizer_limits.artifact_bytes.min(artifact_size);
    let tokenizer_bytes = read_bounded(&tokenizer_path, tokenizer_limits.artifact_bytes)?;
    if u64::try_from(tokenizer_bytes.len()).map_err(|_| "tokenizer length does not fit u64")?
        != tokenizer_meta.len()
    {
        return Err("tokenizer artifact changed while reading".into());
    }
    let tokenizer_sha: [u8; 32] = Sha256::digest(&tokenizer_bytes).into();
    if hex(&tokenizer_sha) != string_value(top, "tokenizer_sha256")? {
        return Err("tokenizer identity does not match configuration".into());
    }
    let fit_metadata = fs::symlink_metadata(&fit_path)
        .map_err(|error| format!("tokenizer fit metadata: {error}"))?;
    if !fit_metadata.is_file()
        || fit_metadata.file_type().is_symlink()
        || fit_metadata.len() > FIT_RECORD_MAX as u64
    {
        return Err("tokenizer fit record must be a regular file no larger than 16 KiB".into());
    }
    let fit_line = read_bounded(&fit_path, FIT_RECORD_MAX)?;
    let tokenizer = dataset
        .verify_fit(&fit_line, &tokenizer_bytes, tokenizer_limits)
        .map_err(|error| format!("dataset-bound tokenizer fit admission: {error:?}"))?;
    let tokenizer_model = tokenizer.model();
    if tokenizer_model.vocabulary_size() != 292 {
        return Err("tokenizer does not match the accepted 292-token model or memory cap".into());
    }
    let stream = training_stream_config(TokenizerLimits {
        buffer_bytes: stream_buffer,
        ..TokenizerLimits::MAX
    });
    let train_source = dataset
        .fitted_batches(Split::Train, &tokenizer, stream)
        .map_err(|error| format!("train stream admission: {error:?}"))?;
    let validation_source = dataset
        .fitted_batches(Split::Validation, &tokenizer, stream)
        .map_err(|error| format!("validation stream admission: {error:?}"))?;
    let train_order = train_source.order_identity();
    let validation_order = validation_source.order_identity();
    let source_limit = memory
        .dataset_metadata_bytes()
        .checked_add(memory.dataset_buffer_bytes())
        .and_then(|bytes| bytes.checked_add(memory.reader_buffer_bytes()))
        .ok_or("dataset source memory limit overflow")?;
    let mut simultaneous_source_bytes = 0usize;
    for requested in [
        train_source.reserved_memory_bytes(),
        validation_source.reserved_memory_bytes(),
    ] {
        let requested =
            requested.map_err(|error| format!("source memory accounting: {error:?}"))?;
        simultaneous_source_bytes = simultaneous_source_bytes
            .checked_add(requested)
            .ok_or("combined dataset source memory overflow")?;
        if requested > source_limit {
            return Err(format!(
                "standard source reservation {requested} exceeds admitted {source_limit} bytes"
            ));
        }
    }
    simultaneous_source_bytes = simultaneous_source_bytes
        .checked_sub(dataset.retained_metadata_bytes())
        .ok_or("dataset metadata accounting underflow")?;
    if simultaneous_source_bytes > source_limit {
        return Err(format!(
            "combined standard-source reservation {simultaneous_source_bytes} exceeds admitted {source_limit} bytes"
        ));
    }
    if dataset.manifest().dataset_id != string_value(top, "dataset_id")?
        || hex(&dataset.manifest_sha256()) != string_value(top, "dataset_manifest_sha256")?
    {
        return Err("dataset identity does not match immutable configuration".into());
    }
    let identity = RunIdentity::from_standard_dataset(
        source_identity,
        &dataset,
        tokenizer_model,
        train_order,
        validation_order,
    )
    .map_err(|error| format!("run identity: {error:?}"))?;
    config
        .validate(&identity, tokenizer_model)
        .map_err(|error| format!("configuration identity: {error:?}"))?;
    let tokenizer_model_bytes = tokenizer
        .model()
        .retained_bytes()
        .map_err(|error| format!("tokenizer memory: {error:?}"))?;
    let tokenizer_accounted = tokenizer_model_bytes
        .checked_add(tokenizer.artifact().len())
        .and_then(|bytes| {
            let record = tokenizer.record();
            let strings = record
                .dataset_id
                .len()
                .checked_add(record.training_manifest_sha256.len())?
                .checked_add(record.artifact_sha256.len())?;
            std::mem::size_of_val(record)
                .checked_add(strings.checked_mul(2)?)?
                .checked_add(bytes)
        })
        .ok_or("tokenizer memory accounting overflow")?;
    if tokenizer_accounted > memory.tokenizer_buffer_bytes()
        || dataset.retained_metadata_bytes() > memory.dataset_metadata_bytes()
    {
        return Err("source retained memory exceeds its reserved child budget".into());
    }
    let inference_external_memory_bytes = tokenizer_accounted
        .checked_sub(tokenizer_model_bytes)
        .and_then(|bytes| bytes.checked_add(dataset.retained_metadata_bytes()))
        .ok_or("inference source memory accounting overflow")?;
    Ok(Prepared {
        config_sha256: Sha256::digest(&raw_config).into(),
        experiment_id,
        source_repository_id,
        source_revision: verified_source_revision,
        dataset_id: dataset.manifest().dataset_id.clone(),
        identity,
        config,
        dataset,
        tokenizer,
        stream,
        dataset_root,
        inference_external_memory_bytes,
        program_work,
    })
}

fn execute(root: &Path, prepared: &mut Prepared, resume: bool) -> CliResult<()> {
    let train = prepared
        .dataset
        .fitted_batches(Split::Train, &prepared.tokenizer, prepared.stream)
        .map_err(|error| format!("train stream: {error:?}"))?;
    let mut validation = prepared
        .dataset
        .fitted_batches(Split::Validation, &prepared.tokenizer, prepared.stream)
        .map_err(|error| format!("validation stream: {error:?}"))?;
    let stop =
        StopToken::from_artifact_root(root).map_err(|error| format!("stop token: {error:?}"))?;
    let constructed = if resume {
        Trainer::resume(
            root,
            prepared.identity.clone(),
            prepared.config,
            prepared.tokenizer.model(),
            train,
            stop,
        )
    } else {
        Trainer::new(
            root,
            prepared.identity.clone(),
            prepared.config,
            prepared.tokenizer.model(),
            train,
            stop,
        )
    };
    let mut trainer = match constructed {
        Ok(trainer) => trainer,
        Err(error) if !should_publish_startup_failure(&error) => {
            return Err(format!("trainer admission failed: {error:?}"));
        }
        Err(error) => {
            let detail = format!("{error:?}");
            publish_startup_failure(root, prepared, &detail)
                .map_err(|publish| format!("trainer initialization failed: {detail}; failure-report publication failed: {publish}"))?;
            return Err(format!("trainer initialization failed: {detail}"));
        }
    };
    let process_identity = ProcessIdentityGuard::register(root)?;
    remove_failure_report(root)?;
    let run_result = trainer.run(Some(&mut validation));
    let cleanup_result = process_identity.remove();
    let report = run_result.map_err(|error| format!("training failed: {error:?}"))?;
    cleanup_result?;
    println!(
        "{}",
        json!({
            "experiment_id": prepared.experiment_id,
            "repository_id": prepared.source_repository_id,
            "run_config_sha256": hex(&prepared.config.digest(&prepared.identity)),
            "stop_reason": format!("{:?}", report.stop_reason),
            "completed_updates": report.counters.completed_updates,
            "committed_cursor": report.counters.committed_cursor,
            "attempted_consumed_tokens": report.counters.attempted_consumed_tokens,
            "process_attempts": report.process_attempts,
            "committed_consumed_tokens": report.counters.committed_consumed_tokens,
            "committed_supervised_tokens": report.counters.committed_supervised_tokens,
            "cumulative_work": report.counters.cumulative_work,
            "charged_owned_peak_bytes": report.owned_memory_peak_bytes,
            "autograd_ledger_peak_bytes": report.autograd_ledger_peak_bytes,
            "process_vm_hwm_bytes": report.process_vm_hwm_bytes,
        })
    );
    Ok(())
}

fn publish_startup_failure(root: &Path, prepared: &Prepared, detail: &str) -> CliResult<()> {
    let error: String = detail.chars().take(4096).collect();
    let progress = RunJournal::inspect(
        root,
        prepared.config.digest(&prepared.identity),
        prepared.config.limits(),
    )
    .ok();
    let value = json!({
        "schema_version":1,
        "status":"failed",
        "phase":"trainer_initialization",
        "experiment_id":prepared.experiment_id,
        "repository_id":prepared.source_repository_id,
        "source_sha":prepared.source_revision,
        "config_sha256":hex(&prepared.config.digest(&prepared.identity)),
        "model_id":xynoos_training::MODEL_ID,
        "dataset_id":prepared.dataset_id,
        "error":error,
        "journal":progress.map(|p| json!({
            "attempted_consumed_tokens":p.attempted_consumed_tokens,
            "attempted_supervised_tokens":p.attempted_supervised_tokens,
            "cumulative_work":p.cumulative_work,
            "active_runtime_ns":p.active_runtime_ns,
            "reserved_runtime_ns":p.reserved_runtime_ns,
            "attempted_updates":p.attempted_updates,
            "process_attempts":p.process_attempts,
            "checkpoint_sequence":p.checkpoint_sequence,
        })),
    });
    let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
    if bytes.len() > 64 * 1024 {
        return Err("startup failure report exceeds 64 KiB".into());
    }
    let path = root.join("failure-report.json");
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
        Ok(_) => return Err("failure-report path is not a regular file".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("failure-report metadata: {error}")),
    }
    static NEXT_FAILURE_REPORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let temp = root.join(format!(
        ".startup-failure-{}-{}.tmp",
        std::process::id(),
        NEXT_FAILURE_REPORT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)
        .map_err(|error| format!("failure-report temporary file: {error}"))?;
    let result = (|| {
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::rename(&temp, &path)?;
        File::open(root)?.sync_all()?;
        Ok::<(), std::io::Error>(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&temp);
        return Err(format!("failure-report publication: {error}"));
    }
    Ok(())
}

fn should_publish_startup_failure(error: &TrainingError) -> bool {
    !matches!(
        error,
        TrainingError::RunLockContended | TrainingError::RunLockRecoveryFailure(_)
    )
}

fn remove_failure_report(root: &Path) -> CliResult<()> {
    let path = root.join("failure-report.json");
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {
            fs::remove_file(path)
                .map_err(|error| format!("remove prior failure report: {error}"))?;
            File::open(root)
                .and_then(|directory| directory.sync_all())
                .map_err(|error| format!("sync failure-report cleanup: {error}"))?;
            Ok(())
        }
        Ok(_) => Err("failure-report path is not a regular file".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("failure-report metadata: {error}")),
    }
}

fn detach(args: &Args, config: &Path, experiment_id: &str) -> Result<(), i32> {
    clear_stale_process_identity(&args.root).map_err(report)?;
    let stdout = File::options()
        .write(true)
        .open("/dev/null")
        .map_err(|error| report(format!("stdout redirection: {error}")))?;
    let stderr_path = args.root.join("process.stderr");
    match fs::symlink_metadata(&stderr_path) {
        Ok(metadata)
            if metadata.is_file()
                && !metadata.file_type().is_symlink()
                && metadata.len() <= 64 * 1024 => {}
        Ok(_) => return Err(report("runtime stderr path is invalid or exceeds 64 KiB")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(report(format!("runtime stderr metadata: {error}"))),
    }
    let stderr = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&stderr_path)
        .map_err(|error| report(format!("runtime stderr: {error}")))?;
    let executable =
        env::current_exe().map_err(|error| report(format!("current executable: {error}")))?;
    let mut command = Command::new("setsid");
    command
        .arg(executable)
        .arg(if args.command == CommandKind::Resume {
            "resume"
        } else {
            "run"
        })
        .arg("--config")
        .arg(config)
        .arg("--artifact-root")
        .arg(&args.root);
    if let Some(admission_record) = &args.admission_record {
        command.arg("--admission-record").arg(admission_record);
    }
    if let Some(run_slot) = &args.run_slot {
        command.arg("--run-slot").arg(run_slot);
    }
    let mut child = command
        .args(
            args.approve_resource_policy
                .then_some("--approve-resource-policy"),
        )
        .args(
            args.authorize_training_run
                .then_some("--authorize-training-run"),
        )
        .env("XYNOOS_TRAIN_DETACHED_CHILD", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|error| report(format!("detached launch: {error}")))?;
    let started = std::time::Instant::now();
    let identity = loop {
        if let Ok(Some(identity)) = read_process_identity(&args.root)
            && identity.is_same_process_alive().unwrap_or(false)
            && live_run_lock(&args.root).unwrap_or(false)
        {
            break identity;
        }
        if let Some(status) = child
            .try_wait()
            .map_err(|error| report(format!("detached startup status: {error}")))?
        {
            return Err(report(format!(
                "detached child exited before acquiring lineage ownership: {status}"
            )));
        }
        if started.elapsed() >= Duration::from_secs(5) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(report(
                "detached child did not acquire lineage ownership within five seconds",
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    // The new session survives controller exit and terminal hangup; all stdio
    // is redirected before the controller releases the child.
    drop(child);
    println!(
        "{}",
        json!({"status":"launched","pid":identity.pid,"experiment_id":experiment_id,"artifact_root":args.root})
    );
    Ok(())
}

fn acquire_launch_lock(root: &Path) -> CliResult<LaunchLock> {
    let path = root.join(".launch.lock");
    match AdvisoryLock::acquire(&path) {
        Ok(lock) => Ok(LaunchLock { _lock: lock }),
        Err(LockError::Contended) => Err("another run or detached launch owns admission".into()),
        Err(LockError::RecoveryFailure(kind)) => {
            Err(format!("detached launch lock recovery failed: {kind:?}"))
        }
    }
}

fn acquire_generation_lineage_lock(root: &Path) -> CliResult<InferenceLineageLock> {
    let run_lock = match AdvisoryLock::acquire(&root.join(".run.lock")) {
        Ok(lock) => lock,
        Err(LockError::Contended) if live_inference_lock(root)? => {
            return Err("another inference request owns this experiment lineage".into());
        }
        Err(LockError::Contended) => {
            return Err("cannot load a checkpoint while its training lineage is active".into());
        }
        Err(LockError::RecoveryFailure(kind)) => {
            return Err(format!("run lock recovery failed: {kind:?}"));
        }
    };
    let inference_lock = match AdvisoryLock::acquire(&root.join(".inference.lock")) {
        Ok(lock) => lock,
        Err(LockError::Contended) => {
            return Err("another inference request owns this experiment lineage".into());
        }
        Err(LockError::RecoveryFailure(kind)) => {
            return Err(format!("inference lock recovery failed: {kind:?}"));
        }
    };
    Ok(InferenceLineageLock {
        _run_lock: run_lock,
        _inference_lock: inference_lock,
    })
}

fn reject_training_during_inference(root: &Path) -> CliResult<()> {
    if live_inference_lock(root)? {
        Err("cannot start training while native inference owns this experiment lineage".into())
    } else {
        Ok(())
    }
}

fn score_validation(
    prepared: &Prepared,
    root: &Path,
    args: &ScoreValidationArgs,
    command_started: std::time::Instant,
) -> CliResult<Value> {
    if args.tokenizer_sha256 != hex(&prepared.identity.tokenizer_sha256()) {
        return Err("tokenizer identity does not match --tokenizer-sha256".into());
    }
    let memory_limit = args.memory_limit_bytes.unwrap_or(
        prepared
            .config
            .limits()
            .owned_memory_bytes()
            .min(ResourceLimits::MAX_BYTES),
    );
    validate_inference_memory_cap(memory_limit)?;
    let scoring_metadata_bound = INFERENCE_CLI_METADATA_BOUND
        .checked_mul(9)
        .ok_or("validation scoring metadata memory bound overflow")?;
    let external_memory = prepared
        .inference_external_memory_bytes
        .checked_add(scoring_metadata_bound)
        .ok_or("validation scoring external memory bound overflow")?;
    let model_memory_limit = memory_limit
        .checked_sub(external_memory)
        .filter(|&bytes| bytes > 0)
        .ok_or("dataset, tokenizer, and task-index state exceed the inference memory limit")?;

    let work_limit = args.work_limit.unwrap_or(
        prepared
            .config
            .limits()
            .cumulative_work()
            .min(InferenceLimits::MAX_WORK_UNITS),
    );
    if work_limit == 0 || work_limit > InferenceLimits::MAX_WORK_UNITS {
        return Err(
            "validation scoring work limit must be positive and within the project ceiling".into(),
        );
    }
    let runtime_limit = args.runtime_limit_seconds.unwrap_or(
        prepared
            .config
            .limits()
            .max_attempt_runtime()
            .as_secs()
            .min(InferenceLimits::MAX_RUNTIME.as_secs()),
    );
    let runtime_duration = validate_inference_runtime_cap(
        runtime_limit,
        prepared.config.limits().max_attempt_runtime().as_secs(),
    )?;
    let _ = remaining_runtime(command_started, runtime_duration)?;
    let context_limit = args
        .context_limit
        .unwrap_or(InferenceLimits::MAX_CONTEXT_TOKENS);
    if context_limit == 0 || context_limit > InferenceLimits::MAX_CONTEXT_TOKENS {
        return Err("validation context limit must be within the native inference ceiling".into());
    }
    let (validation_source_work_bound, validation_tokenizer_work_bound) =
        validation_preparation_work_bounds(
            prepared.tokenizer.model().merges().len(),
            prepared.dataset.records(),
            prepared
                .config
                .validation_limits()
                .max_source_bytes()
                .min(DatasetLimits::MAX.document_bytes),
        )?;
    let validation_preparation_work_bound = validation_source_work_bound
        .checked_add(validation_tokenizer_work_bound)
        .ok_or("validation preparation work bound overflow")?;
    let scoring_work_limit = work_limit
        .checked_sub(validation_preparation_work_bound)
        .filter(|&remaining| remaining > 0)
        .ok_or("work limit cannot cover bounded validation tokenizer preparation")?;

    let index_path = prepared.dataset_root.join("task-index.json");
    let index_metadata = fs::symlink_metadata(&index_path)
        .map_err(|error| format!("task-index metadata: {error}"))?;
    if !index_metadata.is_file()
        || index_metadata.file_type().is_symlink()
        || index_metadata.len() > INFERENCE_CLI_METADATA_BOUND as u64
    {
        return Err("task-index must be a regular file no larger than 64 KiB".into());
    }
    let index_bytes = read_bounded(&index_path, INFERENCE_CLI_METADATA_BOUND)?;
    let index_sha256 = hex(&Sha256::digest(&index_bytes));
    if args.task_index_sha256 != index_sha256 {
        return Err("task-index identity does not match --task-index-sha256".into());
    }
    let index: Value =
        serde_json::from_slice(&index_bytes).map_err(|_| "task-index is not valid bounded JSON")?;
    if index.get("dataset_id").and_then(Value::as_str)
        != Some(prepared.dataset.manifest().dataset_id.as_str())
        || index.get("dataset_manifest_sha256").and_then(Value::as_str)
            != Some(hex(&prepared.dataset.manifest_sha256()).as_str())
        || index
            .get("tokenizer_artifact_sha256")
            .and_then(Value::as_str)
            != Some(args.tokenizer_sha256.as_str())
    {
        return Err("task-index dataset or tokenizer binding mismatch".into());
    }
    let task_rows = index
        .get("examples")
        .and_then(Value::as_array)
        .ok_or("task-index examples must be an array")?;
    if task_rows.len() != prepared.dataset.records().len() || task_rows.len() > 64 {
        return Err("task-index example count does not match the admitted dataset".into());
    }

    let templates = [
        "parity2({n}) case {tag}={label}",
        "parity2:{n} case {tag}={label}",
        "parity2 {n} case {tag}={label}",
        "parity2[{n}] case {tag}={label}",
        "parity({n}) id {tag}={label}",
        "parity-case[{n}] id {tag}={label}",
        "P=parity2({n}) case {tag}={label}",
        "parity2 n={n} case {tag}={label}",
    ];
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut contexts = Vec::new();
    let mut expected_tokens = Vec::new();
    let mut validation_examples = Vec::new();
    let mut validation_strata = std::collections::BTreeMap::new();
    let mut validation_metadata_bytes = 0usize;
    let source_byte_limit = prepared
        .config
        .validation_limits()
        .max_source_bytes()
        .min(DatasetLimits::MAX.document_bytes);
    for task in task_rows {
        if task.get("split").and_then(Value::as_str) != Some("validation") {
            continue;
        }
        let document_id = task
            .get("document_id")
            .and_then(Value::as_str)
            .ok_or("validation task has no document identity")?;
        if !seen_ids.insert(document_id.to_owned()) {
            return Err("task-index contains a duplicate validation document identity".into());
        }
        let record = prepared
            .dataset
            .records()
            .iter()
            .find(|record| record.document_id == document_id)
            .ok_or("validation task does not map to an admitted document")?;
        if record.split != Split::Validation || record.byte_length > source_byte_limit {
            return Err("validation document exceeds its admitted source bounds".into());
        }
        let task_inputs = task
            .get("inputs")
            .and_then(Value::as_object)
            .ok_or("validation task inputs are malformed")?;
        let integer = task_inputs
            .get("integer")
            .and_then(Value::as_u64)
            .filter(|value| *value <= 255)
            .ok_or("validation task integer is outside the Objective A v4 domain")?;
        let decimal_digits = integer.to_string().len();
        if task
            .get("operand_decimal_digits")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            != Some(decimal_digits)
        {
            return Err("validation operand-length metadata does not match its integer".into());
        }
        let label = if integer % 2 == 0 { "even" } else { "odd" };
        if task.get("family").and_then(Value::as_str) != Some("parity")
            || task.get("target").and_then(Value::as_str) != Some(label)
        {
            return Err("validation task target disagrees with the controlled parity rule".into());
        }
        let template_index = task
            .get("template_index")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value < templates.len())
            .ok_or("validation task prompt template is invalid")?;
        let tag = task
            .get("tag")
            .and_then(Value::as_str)
            .filter(|value| value.len() == 1)
            .ok_or("validation task tag is invalid")?;
        let expected_text = templates[template_index]
            .replace("{n}", &integer.to_string())
            .replace("{tag}", tag)
            .replace("{label}", label);
        let payload_path = prepared.dataset_root.join(&record.payload_path);
        let payload_metadata = fs::symlink_metadata(&payload_path)
            .map_err(|error| format!("validation payload metadata: {error}"))?;
        if !payload_metadata.is_file()
            || payload_metadata.file_type().is_symlink()
            || payload_metadata.len() != record.byte_length as u64
        {
            return Err("validation payload metadata does not match its admitted record".into());
        }
        validation_metadata_bytes = validation_metadata_bytes
            .checked_add(record.byte_length)
            .ok_or("validation payload byte count overflow")?;
        let payload = read_bounded(&payload_path, source_byte_limit)?;
        if payload.len() != record.byte_length
            || hex(&Sha256::digest(&payload)) != record.content_sha256
            || payload != expected_text.as_bytes()
        {
            return Err("validation payload integrity or task-template verification failed".into());
        }
        let prompt_end = task
            .get("prompt_completion_start_byte_offset")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("validation prompt boundary is invalid")?;
        let answer_start = task
            .get("answer_start_byte_offset")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("validation answer boundary is invalid")?;
        let target_end = task
            .get("target_end_byte_offset")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("validation target boundary is invalid")?;
        let expected_answer_start = expected_text
            .find(label)
            .ok_or("validation template has no answer label")?;
        let expected_prompt_end = expected_text[..expected_answer_start]
            .rfind(tag)
            .ok_or("validation template has no task tag")?
            + tag.len();
        if answer_start != expected_answer_start
            || target_end != answer_start + label.len()
            || prompt_end != expected_prompt_end
            || payload.get(prompt_end..target_end) != Some(format!("={label}").as_bytes())
        {
            return Err("validation task byte offsets do not match the verified template".into());
        }
        let tokenizer = prepared.tokenizer.model();
        let payload_tokens = tokenizer
            .encode_bytes(&payload, TokenizerLimits::MAX)
            .map_err(|error| format!("validation tokenization: {error:?}"))?;
        let prompt_tokens = tokenizer
            .encode_bytes(&payload[..prompt_end], TokenizerLimits::MAX)
            .map_err(|error| format!("validation prompt tokenization: {error:?}"))?;
        if payload_tokens.get(..prompt_tokens.len()) != Some(prompt_tokens.as_slice()) {
            return Err("validation prompt is not a complete-token prefix of its payload".into());
        }
        let completion = tokenizer
            .encode_bytes(&payload[prompt_end..target_end], TokenizerLimits::MAX)
            .map_err(|error| format!("validation completion tokenization: {error:?}"))?;
        if completion.len() != 1 || payload_tokens.get(prompt_tokens.len()) != completion.first() {
            return Err("validation class completion is not a single tokenizer token".into());
        }
        let prompt_with_bos = tokenizer
            .encode_with_specials(
                &payload[..prompt_end],
                Boundaries {
                    bos: true,
                    eos: false,
                },
                TokenizerLimits::MAX,
            )
            .map_err(|error| format!("validation prompt boundary tokenization: {error:?}"))?;
        if prompt_with_bos.len() != prompt_tokens.len() + 1
            || prompt_with_bos.get(1..) != Some(prompt_tokens.as_slice())
        {
            return Err("validation prompt token identity mismatch".into());
        }
        contexts.push(prompt_with_bos);
        expected_tokens.push(completion[0]);
        let stratum = (template_index, decimal_digits, integer % 2 == 0);
        *validation_strata.entry(stratum).or_insert(0usize) += 1;
        validation_examples.push((
            document_id.to_owned(),
            template_index as u64,
            integer,
            label.to_owned(),
        ));
    }
    if contexts.len() != 12 {
        return Err("Objective A v4 validation split must contain exactly twelve examples".into());
    }
    let expected_validation_strata: std::collections::BTreeMap<_, _> = [
        ((4, 1, true), 1),
        ((4, 2, true), 1),
        ((4, 2, false), 1),
        ((4, 3, true), 1),
        ((4, 3, false), 2),
        ((5, 1, false), 1),
        ((5, 2, true), 1),
        ((5, 2, false), 1),
        ((5, 3, true), 2),
        ((5, 3, false), 1),
    ]
    .into_iter()
    .collect();
    if validation_strata != expected_validation_strata {
        return Err(
            "validation split differs from the frozen template × digit-length × class quotas"
                .into(),
        );
    }
    let remaining = remaining_runtime(command_started, runtime_duration)?;
    let limits = InferenceLimits::new(
        context_limit,
        0,
        scoring_work_limit,
        model_memory_limit,
        remaining,
    )
    .map_err(|error| format!("inference limits: {error:?}"))?;
    let model = NativeInferenceModel::load_checkpoint(
        root,
        &prepared.identity,
        prepared.config,
        prepared.tokenizer.model(),
        limits,
    )
    .map_err(|error| format!("checkpoint load: {error:?}"))?;
    if args.checkpoint_sha256 != hex(&model.checkpoint_sha256()) {
        return Err("checkpoint identity does not match --checkpoint-sha256".into());
    }
    let result = model
        .score_next_tokens(&contexts, &expected_tokens)
        .map_err(|error| format!("native validation scoring: {error:?}"))?;
    let total_work_bound = result
        .inference_work_bound_units
        .checked_add(validation_preparation_work_bound)
        .ok_or("validation scoring work bound overflow")?;
    if total_work_bound > work_limit {
        return Err("validation scoring exceeds the combined CLI work limit".into());
    }
    let mut per_template = std::collections::BTreeMap::new();
    let mut total_nll = 0.0f64;
    let mut correct = 0usize;
    for ((_, template, _, _), scored) in validation_examples.iter().zip(&result.examples) {
        let entry = per_template.entry(template.to_string()).or_insert_with(
            || serde_json::json!({"examples":0,"correct":0,"completion_token_nll_sum":0.0}),
        );
        let example_count = entry["examples"].as_u64().unwrap_or(0) + 1;
        let template_correct = entry["correct"].as_u64().unwrap_or(0)
            + if scored.predicted_token_id == scored.expected_token_id {
                1
            } else {
                0
            };
        let template_nll = entry["completion_token_nll_sum"].as_f64().unwrap_or(0.0)
            + scored.negative_log_likelihood;
        entry["examples"] = json!(example_count);
        entry["correct"] = json!(template_correct);
        entry["completion_token_nll_sum"] = json!(template_nll);
        total_nll += scored.negative_log_likelihood;
        correct += usize::from(scored.predicted_token_id == scored.expected_token_id);
    }
    for value in per_template.values_mut() {
        let count = value["examples"].as_u64().unwrap_or(0);
        let correct_count = value["correct"].as_u64().unwrap_or(0);
        let nll_sum = value["completion_token_nll_sum"].as_f64().unwrap_or(0.0);
        value["accuracy"] = json!(correct_count as f64 / count as f64);
        value["mean_completion_token_nll"] = json!(nll_sum / count as f64);
    }
    let loading_memory_bound = external_memory
        .checked_add(model.loading_memory_bound_bytes())
        .ok_or("checkpoint loading memory bound overflow")?;
    let scoring_memory_bound = external_memory
        .checked_add(result.owned_memory_peak_bytes)
        .ok_or("validation scoring memory bound overflow")?;
    let memory_peak_bound = loading_memory_bound.max(scoring_memory_bound);
    if memory_peak_bound > memory_limit {
        return Err("checkpoint loading or validation scoring exceeds the CLI memory limit".into());
    }
    if command_started.elapsed() > runtime_duration {
        return Err("CLI validation scoring exceeded its runtime limit".into());
    }
    Ok(json!({
        "status":"scored",
        "metric":"full-vocabulary next-token NLL and native legal-token greedy exact-class accuracy",
        "model": {
            "model_id": xynoos_training::MODEL_ID,
            "source_revision": model.source_revision(),
            "initialization_seed": model.initialization_seed(),
            "checkpoint_optimizer_step": model.checkpoint_optimizer_step(),
            "parameter_sha256": hex(&model.parameter_sha256()),
            "configuration_file_sha256": hex(&prepared.config_sha256),
            "run_configuration_sha256": hex(&prepared.config.digest(&prepared.identity)),
        },
        "checkpoint": {
            "sha256": hex(&model.checkpoint_sha256()),
            "configuration_sha256": hex(&model.configuration_sha256()),
            "bytes": model.checkpoint_bytes(),
        },
        "dataset": {
            "dataset_id": prepared.dataset.manifest().dataset_id,
            "manifest_sha256": hex(&prepared.dataset.manifest_sha256()),
            "task_index_sha256": index_sha256,
            "tokenizer_sha256": args.tokenizer_sha256,
            "validation_examples": result.examples.len(),
            "validation_payload_bytes": validation_metadata_bytes,
            "task_index_includes_public_test_label_metadata": true,
            "public_test_payloads_opened": false,
        },
        "validation": {
            "exact_class_token_accuracy": correct as f64 / result.examples.len() as f64,
            "correct": correct,
            "examples": result.examples.len(),
            "mean_completion_token_nll": total_nll / result.examples.len() as f64,
            "per_template": per_template,
            "per_example": validation_examples.iter().zip(&result.examples).map(|((document_id, template, integer, label), score)| json!({
                "document_id": document_id,
                "template_index": template,
                "integer": integer,
                "expected_class": label,
                "operand_decimal_digits": integer.to_string().len(),
                "expected_token_id": score.expected_token_id,
                "predicted_token_id": score.predicted_token_id,
                "negative_log_likelihood": score.negative_log_likelihood,
                "context_tokens": score.context_tokens,
                "forward_work_units": score.forward_work_units,
            })).collect::<Vec<_>>(),
        },
        "resources": {
            "load_work_units": result.load_work_units,
            "tokenizer_work_limit_units": result.tokenizer_work_limit_units,
            "forward_work_units": result.forward_work_units,
            "source_preparation_work_bound_units": validation_source_work_bound,
            "tokenizer_preparation_work_bound_units": validation_tokenizer_work_bound,
            "inference_work_bound_units": total_work_bound,
            "owned_memory_peak_bound_bytes": memory_peak_bound,
            "process_vm_hwm_bytes": result.process_vm_hwm_bytes,
            "model_load_ms": model.load_elapsed().as_secs_f64() * 1000.0,
            "configuration_file_sha256": hex(&prepared.config_sha256),
            "run_configuration_sha256": hex(&prepared.config.digest(&prepared.identity)),
            "scoring_ms": result.elapsed.as_secs_f64() * 1000.0,
            "cli_elapsed_ms": command_started.elapsed().as_secs_f64() * 1000.0,
            "work_limit_units": work_limit,
            "memory_limit_bytes": memory_limit,
            "runtime_limit_seconds": runtime_limit,
        }
    }))
}

fn write_score_validation_output(
    output: &Value,
    command_started: std::time::Instant,
    runtime_duration: Duration,
    generation_lineage_lock: Option<InferenceLineageLock>,
    launch_lock: Option<LaunchLock>,
    stdout: &mut impl Write,
) -> CliResult<()> {
    let output = serde_json::to_string(output)
        .map_err(|error| format!("validation scoring JSON: {error}"))?;
    if command_started.elapsed() > runtime_duration {
        return Err("CLI validation scoring exceeded its runtime limit".into());
    }
    // Output may block on its consumer. Release every admission lock before
    // the first write so stdout backpressure cannot retain experiment ownership.
    drop(generation_lineage_lock);
    drop(launch_lock);
    writeln!(stdout, "{output}")
        .and_then(|()| stdout.flush())
        .map_err(|error| format!("validation scoring output: {error}"))
}

fn check_root_state(root: &Path, prepared: &Prepared, command: CommandKind) -> CliResult<()> {
    if command == CommandKind::Validate {
        if sidecar_exists(root)? {
            verify_sidecar(root, prepared)?;
        }
        return Ok(());
    }
    if matches!(command, CommandKind::Run | CommandKind::Resume) {
        reject_training_during_inference(root)?;
        recover_sidecar_staging(root)?;
    }
    if command == CommandKind::Run {
        if sidecar_exists(root)? {
            if initial_sidecar_recovery(root, prepared)? {
                return Ok(());
            }
            return Err("fresh run cannot reuse an initialized artifact root".into());
        }
        for entry in fs::read_dir(root).map_err(|error| format!("artifact root: {error}"))? {
            let entry = entry.map_err(|error| format!("artifact root entry: {error}"))?;
            if matches!(
                entry.file_name().to_str(),
                Some(".launch.lock" | ".run.lock" | ".inference.lock")
            ) && entry
                .file_type()
                .map_err(|error| format!("artifact entry type: {error}"))?
                .is_file()
            {
                continue;
            }
            if env::var_os("XYNOOS_TRAIN_DETACHED_CHILD").is_some()
                && entry.file_name() == "process.stderr"
                && entry
                    .file_type()
                    .map_err(|error| format!("artifact entry type: {error}"))?
                    .is_file()
            {
                continue;
            }
            return Err(format!(
                "fresh run requires an empty artifact root (found {})",
                entry.file_name().to_string_lossy()
            ));
        }
        return Ok(());
    }
    verify_sidecar(root, prepared)
}

fn initial_sidecar_recovery(root: &Path, prepared: &Prepared) -> CliResult<bool> {
    if !sidecar_exists(root)? {
        return Ok(false);
    }
    verify_sidecar(root, prepared)?;
    for name in [
        "run.journal",
        "checkpoint.xyckpt",
        "metrics.jsonl",
        "handoff.json",
        "final-report.json",
        PROCESS_PID,
    ] {
        if regular_file_exists(root, name)? {
            return Ok(false);
        }
    }
    for entry in fs::read_dir(root).map_err(|error| format!("artifact root: {error}"))? {
        let entry = entry.map_err(|error| format!("artifact root entry: {error}"))?;
        if !matches!(
            entry.file_name().to_str(),
            Some(
                SIDECAR
                    | ".launch.lock"
                    | ".run.lock"
                    | ".inference.lock"
                    | "process.stderr"
                    | "failure-report.json"
            )
        ) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn regular_file_exists(root: &Path, name: &str) -> CliResult<bool> {
    match fs::symlink_metadata(root.join(name)) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => Ok(true),
        Ok(_) => Err(format!("artifact path {name} is not a regular file")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(format!("artifact metadata for {name}: {error}")),
    }
}

fn ensure_artifact_root_outside_checkout(root: &Path) -> CliResult<()> {
    let artifact_root = root
        .canonicalize()
        .map_err(|error| format!("artifact root canonicalization: {error}"))?;
    let output = Command::new("git")
        .arg("-C")
        .arg(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .map_err(|error| format!("source checkout lookup: {error}"))?;
    if !output.status.success() {
        return Err("could not identify source checkout for artifact placement".into());
    }
    let checkout = PathBuf::from(
        String::from_utf8(output.stdout)
            .map_err(|_| "source checkout path is not valid UTF-8")?
            .trim(),
    )
    .canonicalize()
    .map_err(|error| format!("source checkout canonicalization: {error}"))?;
    if artifact_root.starts_with(checkout) {
        return Err("artifact root must be outside the source checkout".into());
    }
    Ok(())
}

fn process_start_time(pid: u32) -> CliResult<u64> {
    let stat_path = format!("/proc/{pid}/stat");
    let stat = fs::read_to_string(&stat_path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            "process not found".to_owned()
        } else {
            format!("read process identity: {error}")
        }
    })?;
    let (_, fields) = stat
        .rsplit_once(") ")
        .ok_or("invalid Linux process stat record")?;
    fields
        .split_whitespace()
        .nth(19)
        .ok_or_else(|| "Linux process stat is missing start time".to_owned())?
        .parse::<u64>()
        .map_err(|_| "invalid Linux process start time".into())
}

fn process_state(pid: u32) -> CliResult<String> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            "process not found".to_owned()
        } else {
            format!("read process identity: {error}")
        }
    })?;
    let (_, fields) = stat
        .rsplit_once(") ")
        .ok_or("invalid Linux process stat record")?;
    fields
        .split_whitespace()
        .next()
        .map(str::to_owned)
        .ok_or_else(|| "Linux process stat is missing state".into())
}

fn read_boot_id() -> CliResult<String> {
    let value = fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map_err(|error| format!("read Linux boot identity: {error}"))?
        .trim()
        .to_owned();
    if !is_valid_boot_id(&value) {
        return Err("invalid Linux boot identity".into());
    }
    Ok(value)
}

fn is_valid_boot_id(value: &str) -> bool {
    value.len() == 36
        && value.chars().enumerate().all(|(index, character)| {
            if [8, 13, 18, 23].contains(&index) {
                character == '-'
            } else {
                character.is_ascii_hexdigit()
            }
        })
}

fn read_process_identity(root: &Path) -> CliResult<Option<ProcessIdentity>> {
    let path = root.join(PROCESS_PID);
    let metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("process identity metadata: {error}")),
    };
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > 256 {
        return Err("invalid process identity file".into());
    }
    let text =
        fs::read_to_string(path).map_err(|error| format!("read process identity: {error}"))?;
    ProcessIdentity::parse(&text).map(Some)
}

fn write_process_identity(root: &Path, identity: &ProcessIdentity) -> CliResult<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let target = root.join(PROCESS_PID);
    match fs::symlink_metadata(&target) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
        Ok(_) => return Err("process identity target is not a regular file".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("process identity target metadata: {error}")),
    }
    let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp = root.join(format!(
        ".process-identity-{}-{serial}.tmp",
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)
        .map_err(|error| format!("process identity staging file: {error}"))?;
    let result = (|| {
        file.write_all(identity.encode().as_bytes())
            .map_err(|error| format!("write process identity: {error}"))?;
        file.sync_all()
            .map_err(|error| format!("sync process identity: {error}"))?;
        fs::rename(&temp, &target).map_err(|error| format!("publish process identity: {error}"))?;
        sync_directory(root, "process identity publication")
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn sync_directory(root: &Path, operation: &str) -> CliResult<()> {
    File::open(root)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| format!("sync directory after {operation}: {error}"))
}

fn clear_stale_process_identity(root: &Path) -> CliResult<()> {
    if live_run_lock(root)? {
        return Err("another process owns this experiment lineage".into());
    }
    let Some(previous) = read_process_identity(root)? else {
        return Ok(());
    };
    if previous.is_same_process_alive()? {
        return Err("live process identity exists without the journal ownership lock".into());
    }
    fs::remove_file(root.join(PROCESS_PID))
        .map_err(|error| format!("remove stale process identity: {error}"))?;
    sync_directory(root, "stale process identity cleanup")
}

fn validation_json(prepared: &Prepared, root: &Path) -> CliResult<Value> {
    Ok(json!({
        "status":"valid",
        "experiment_id":prepared.experiment_id,
        "repository_id":prepared.source_repository_id,
        "source_revision":prepared.source_revision,
        "training_implementation_revision":prepared.source_revision,
        "model_id":xynoos_training::MODEL_ID,
        "parameters":914400,
        "tensors":74,
        "dataset_id":prepared.dataset_id,
        "dataset_manifest_sha256":hex(&prepared.identity.dataset_manifest_sha256()),
        "tokenizer_sha256":hex(&prepared.identity.tokenizer_sha256()),
        "train_order_sha256":hex(&prepared.identity.data_order_identity()),
        "validation_order_sha256":hex(&prepared.identity.validation_order_identity()),
        "dataset_root":prepared.dataset_root,
        "artifact_root":root,
        "run_config_sha256":hex(&prepared.config.digest(&prepared.identity)),
        "configuration_file_sha256":hex(&prepared.config_sha256),
        "program_work":prepared.program_work.map(ProgramWorkBudget::json).transpose()?,
        "limits":{
            "max_updates":prepared.config.limits().max_updates(),
            "consumed_tokens":prepared.config.limits().consumed_tokens(),
            "supervised_tokens":prepared.config.limits().supervised_tokens(),
            "cumulative_work":prepared.config.limits().cumulative_work(),
            "owned_memory_bytes":prepared.config.limits().owned_memory_bytes(),
            "max_runtime_seconds":prepared.config.limits().max_runtime().as_secs(),
            "max_attempt_runtime_seconds":prepared.config.limits().max_attempt_runtime().as_secs(),
            "max_process_attempts":prepared.config.limits().max_process_attempts(),
        },
        "evaluation_limits":{
            "max_batches":prepared.config.validation_limits().max_batches(),
            "max_consumed_tokens":prepared.config.validation_limits().max_consumed_tokens(),
            "max_forward_work":prepared.config.validation_limits().max_forward_work(),
            "max_source_bytes":prepared.config.validation_limits().max_source_bytes(),
            "max_batch_positions":prepared.config.validation_limits().max_batch_positions(),
        },
        "source_kind":"manifest-v1-stream",
        "batch":{"B":1,"T":MODEL_T},
    }))
}

fn write_sidecar(root: &Path, prepared: &Prepared) -> CliResult<()> {
    let value = json!({
        "schema_version":2,
        "experiment_id":prepared.experiment_id,
        "repository_id":prepared.source_repository_id,
        "source_revision":prepared.source_revision,
        "dataset_id":prepared.dataset_id,
        "configuration_file_sha256":hex(&prepared.config_sha256),
        "run_config_sha256":hex(&prepared.config.digest(&prepared.identity)),
    });
    let mut bytes = serde_json::to_vec(&value)
        .map_err(|error| format!("serialize experiment identity: {error}"))?;
    bytes.push(b'\n');
    publish_initial_sidecar(root, &bytes, |_| Ok(()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SidecarBoundary {
    BeforeStaging,
    AfterStaging,
    AfterWrite,
    AfterFileSync,
    AfterPublish,
    BeforePublishDirectorySync,
    AfterPublishDirectorySync,
    AfterTemporaryRemoval,
    BeforeCleanupDirectorySync,
    AfterCleanupDirectorySync,
}

fn publish_initial_sidecar(
    root: &Path,
    bytes: &[u8],
    mut inject: impl FnMut(SidecarBoundary) -> CliResult<()>,
) -> CliResult<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let target = root.join(SIDECAR);
    let temp = root.join(format!(
        ".experiment.json-init-{}-{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let mut published = false;
    let result = (|| {
        inject(SidecarBoundary::BeforeStaging)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)
            .map_err(|error| format!("experiment identity staging: {error}"))?;
        inject(SidecarBoundary::AfterStaging)?;
        file.write_all(bytes)
            .map_err(|error| format!("experiment identity write: {error}"))?;
        inject(SidecarBoundary::AfterWrite)?;
        file.sync_all()
            .map_err(|error| format!("experiment identity file sync: {error}"))?;
        inject(SidecarBoundary::AfterFileSync)?;
        fs::hard_link(&temp, &target)
            .map_err(|error| format!("experiment identity atomic publication: {error}"))?;
        published = true;
        inject(SidecarBoundary::AfterPublish)?;
        inject(SidecarBoundary::BeforePublishDirectorySync)?;
        sync_directory(root, "experiment identity publication")?;
        inject(SidecarBoundary::AfterPublishDirectorySync)?;
        fs::remove_file(&temp)
            .map_err(|error| format!("experiment identity staging cleanup: {error}"))?;
        inject(SidecarBoundary::AfterTemporaryRemoval)?;
        inject(SidecarBoundary::BeforeCleanupDirectorySync)?;
        sync_directory(root, "experiment identity staging cleanup")?;
        inject(SidecarBoundary::AfterCleanupDirectorySync)?;
        Ok(())
    })();
    if result.is_err() {
        if fs::remove_file(&temp).is_ok() {
            let _ = sync_directory(root, "failed experiment identity staging cleanup");
        }
        if published {
            // The canonical sidecar is complete. Keep it so a restart can
            // verify and resume the initial, pre-journal state.
        }
    }
    result
}

fn recover_sidecar_staging(root: &Path) -> CliResult<()> {
    let mut removed = false;
    for entry in fs::read_dir(root).map_err(|error| format!("artifact root: {error}"))? {
        let entry = entry.map_err(|error| format!("artifact root entry: {error}"))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with(".experiment.json-init-") || !name.ends_with(".tmp") {
            continue;
        }
        let metadata = fs::symlink_metadata(entry.path())
            .map_err(|error| format!("sidecar staging metadata: {error}"))?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err("invalid experiment identity staging entry".into());
        }
        fs::remove_file(entry.path())
            .map_err(|error| format!("remove interrupted sidecar staging: {error}"))?;
        removed = true;
    }
    if removed {
        sync_directory(root, "interrupted sidecar staging recovery")?;
    }
    Ok(())
}

fn verify_sidecar(root: &Path, prepared: &Prepared) -> CliResult<()> {
    let value = read_sidecar(root)?;
    if value["schema_version"] != 2
        || value["experiment_id"] != prepared.experiment_id
        || value["repository_id"] != prepared.source_repository_id
        || value["source_revision"] != prepared.source_revision
        || value["dataset_id"] != prepared.dataset_id
        || value["configuration_file_sha256"] != hex(&prepared.config_sha256)
        || value["run_config_sha256"] != hex(&prepared.config.digest(&prepared.identity))
    {
        return Err(
            "artifact root is bound to a different immutable experiment configuration".into(),
        );
    }
    Ok(())
}

fn read_sidecar(root: &Path) -> CliResult<Value> {
    let path = root.join(SIDECAR);
    let metadata = fs::symlink_metadata(&path)
        .map_err(|error| format!("experiment identity missing: {error}"))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > 4096 {
        return Err("invalid experiment identity file".into());
    }
    let bytes = read_bounded(&path, 4096)?;
    serde_json::from_slice(&bytes).map_err(|_| "corrupt experiment identity file".into())
}

fn live_run_lock(root: &Path) -> CliResult<bool> {
    live_kernel_lock(root, ".run.lock", "run")
}

fn live_inference_lock(root: &Path) -> CliResult<bool> {
    live_kernel_lock(root, ".inference.lock", "inference")
}

fn training_status_active(root: &Path) -> CliResult<bool> {
    Ok(live_run_lock(root)? && !live_inference_lock(root)?)
}

fn live_kernel_lock(root: &Path, filename: &str, kind: &str) -> CliResult<bool> {
    match AdvisoryLock::is_held(&root.join(filename)) {
        Ok(held) => Ok(held),
        Err(LockError::Contended) => Ok(true),
        Err(LockError::RecoveryFailure(error_kind)) => {
            Err(format!("{kind} lock recovery failed: {error_kind:?}"))
        }
    }
}

fn sidecar_exists(root: &Path) -> CliResult<bool> {
    match fs::symlink_metadata(root.join(SIDECAR)) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => Ok(true),
        Ok(_) => Err("invalid experiment identity path".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(format!("experiment identity metadata: {error}")),
    }
}

fn read_optional_json(path: &Path) -> Result<Option<Value>, i32> {
    match fs::symlink_metadata(path) {
        Ok(metadata)
            if metadata.is_file()
                && !metadata.file_type().is_symlink()
                && metadata.len() <= 64 * 1024 =>
        {
            let data = read_bounded(path, 64 * 1024).map_err(report)?;
            serde_json::from_slice(&data)
                .map(Some)
                .map_err(|_| report("invalid final report JSON"))
        }
        Ok(_) => Err(report("invalid final report file")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(report(format!("final report metadata: {error}"))),
    }
}

fn resolve_config_path(base: &Path, path: &str) -> CliResult<PathBuf> {
    let given = Path::new(path);
    if given.as_os_str().is_empty()
        || given
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(
            "configuration paths must be nonempty and must not traverse parent directories".into(),
        );
    }
    let joined = if given.is_absolute() {
        given.to_path_buf()
    } else {
        base.join(given)
    };
    canonicalize_non_symlink(&joined).map_err(|error| format!("configured path: {error}"))
}

fn canonicalize_non_symlink(path: &Path) -> CliResult<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()
            .map_err(|error| error.to_string())?
            .join(path)
    };
    let mut current = PathBuf::new();
    for component in absolute.components() {
        current.push(component.as_os_str());
        let metadata = fs::symlink_metadata(&current).map_err(|error| error.to_string())?;
        if metadata.file_type().is_symlink() {
            return Err(format!(
                "symlink path component is not admitted: {}",
                current.display()
            ));
        }
    }
    fs::canonicalize(absolute).map_err(|error| error.to_string())
}

fn validate_root(root: &Path) -> CliResult<()> {
    if !root.is_absolute()
        || root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("artifact root must be absolute and must not use parent traversal".into());
    }
    let mut current = PathBuf::new();
    for component in root.components() {
        current.push(component.as_os_str());
        let metadata = fs::symlink_metadata(&current)
            .map_err(|error| format!("artifact root path: {error}"))?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(
                "artifact root and every parent must be a real directory, not a symlink".into(),
            );
        }
        if current == root && metadata.permissions().mode() & 0o077 != 0 {
            return Err("artifact root must be private (owner access only)".into());
        }
    }
    Ok(())
}

fn read_bounded(path: &Path, limit: usize) -> CliResult<Vec<u8>> {
    let file = File::open(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let mut bytes = Vec::new();
    let reserve = file
        .metadata()
        .map_err(|error| format!("metadata: {error}"))?
        .len()
        .min(limit as u64) as usize;
    bytes
        .try_reserve_exact(reserve)
        .map_err(|_| "bounded allocation failed")?;
    file.take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    if bytes.len() > limit {
        return Err(format!("{} exceeds its {limit}-byte cap", path.display()));
    }
    Ok(bytes)
}

fn object<'a>(value: &'a Value, allowed: &[&str]) -> CliResult<&'a Map<String, Value>> {
    let object = value.as_object().ok_or("configuration object expected")?;
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unknown configuration field: {key}"));
        }
    }
    for key in allowed {
        if !object.contains_key(*key) {
            return Err(format!("missing configuration field: {key}"));
        }
    }
    Ok(object)
}

fn parse_program_work_budget(
    value: Option<&Value>,
    run_lineage_ceiling: u64,
) -> CliResult<Option<ProgramWorkBudget>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let values = object(
        value,
        &[
            "ceiling",
            "lineage_ceiling",
            "state_present_recovery_work",
            "state_absent_recovery_work",
            "second_recovery_work",
            "initialization_work",
            "baseline_work_ceiling",
            "scorer_work_ceiling",
        ],
    )?;
    let budget = ProgramWorkBudget {
        ceiling: u64_value(values, "ceiling")?,
        lineage_ceiling: u64_value(values, "lineage_ceiling")?,
        state_present_recovery: u64_value(values, "state_present_recovery_work")?,
        state_absent_recovery: u64_value(values, "state_absent_recovery_work")?,
        second_recovery: u64_value(values, "second_recovery_work")?,
        initialization: u64_value(values, "initialization_work")?,
        baseline_ceiling: u64_value(values, "baseline_work_ceiling")?,
        scorer_ceiling: u64_value(values, "scorer_work_ceiling")?,
    };
    budget.validate(run_lineage_ceiling)?;
    Ok(Some(budget))
}

fn object_with_optional<'a>(
    value: &'a Value,
    required: &[&str],
    optional: &[&str],
) -> CliResult<&'a Map<String, Value>> {
    let object = value.as_object().ok_or("configuration object expected")?;
    for key in object.keys() {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(format!("unknown configuration field: {key}"));
        }
    }
    for key in required {
        if !object.contains_key(*key) {
            return Err(format!("missing configuration field: {key}"));
        }
    }
    Ok(object)
}

fn required<'a>(object: &'a Map<String, Value>, key: &str) -> CliResult<&'a Value> {
    object
        .get(key)
        .ok_or_else(|| format!("missing configuration field: {key}"))
}

fn string_value<'a>(object: &'a Map<String, Value>, key: &str) -> CliResult<&'a str> {
    required(object, key)?
        .as_str()
        .ok_or_else(|| format!("{key} must be a string"))
}

fn u64_value(object: &Map<String, Value>, key: &str) -> CliResult<u64> {
    required(object, key)?
        .as_u64()
        .ok_or_else(|| format!("{key} must be a nonnegative integer"))
}

fn usize_value(object: &Map<String, Value>, key: &str) -> CliResult<usize> {
    usize::try_from(u64_value(object, key)?)
        .map_err(|_| format!("{key} does not fit this platform"))
}

fn f32_value(object: &Map<String, Value>, key: &str) -> CliResult<f32> {
    as_f32(required(object, key)?, key)
}

fn as_f32(value: &Value, key: &str) -> CliResult<f32> {
    let value = value
        .as_f64()
        .ok_or_else(|| format!("{key} must be a finite number"))? as f32;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("{key} must be finite"))
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn checkpoint_parameter_sha256(tensors: &[Vec<f32>]) -> String {
    let mut digest = Sha256::new();
    for tensor in tensors {
        for value in tensor {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    hex(&digest.finalize())
}

fn checkpoint_moment_sha256(domain: &[u8], tensors: &[Vec<f32>]) -> String {
    let mut digest = Sha256::new();
    digest.update(domain);
    for tensor in tensors {
        digest.update((tensor.len() as u64).to_le_bytes());
        for value in tensor {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    hex(&digest.finalize())
}

fn checkpoint_nonzero_values(tensors: &[Vec<f32>]) -> usize {
    tensors
        .iter()
        .flatten()
        .filter(|&&value| value != 0.0)
        .count()
}

fn is_lower_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
}

fn report(error: impl std::fmt::Display) -> i32 {
    eprintln!("xynoos-train: {error}");
    2
}

fn print_help() {
    eprintln!(
        "xynoos-train <validate|run|resume|status|stop|inspect-checkpoint|generate|score-validation> --artifact-root ABSOLUTE_DIR [--config IMMUTABLE.json]\n  run/resume: --config IMMUTABLE.json [--approve-resource-policy --authorize-training-run] [--admission-record JSON --run-slot SLOT] [--detach]\n  generate: --config IMMUTABLE.json --prompt TEXT --max-tokens N --seed N --checkpoint-sha256 HEX --tokenizer-sha256 HEX [--temperature F32 --top-k N --work-limit N --memory-limit-bytes N --runtime-limit-seconds N --context-limit N (max 48)]\n  score-validation: --config IMMUTABLE.json --checkpoint-sha256 HEX --tokenizer-sha256 HEX --task-index-sha256 HEX [--work-limit N --memory-limit-bytes N --runtime-limit-seconds N --context-limit N (max 48)]"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use xynoos_autograd::AdamW;
    use xynoos_tokenizer::SpecialToken;
    use xynoos_training::{CheckpointCounters, CheckpointSnapshot};
    use xynoos_transformer::{Config, Transformer};

    #[test]
    fn objective_a_workflow_runs_require_separate_policy_and_run_authorization() {
        assert!(
            validate_program_work_authorization(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                false,
                true,
                true
            )
            .unwrap_err()
            .contains("immutable program_work envelope")
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Run,
                "other-dataset",
                false,
                false,
                false
            )
            .is_ok()
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Run,
                "other-dataset",
                true,
                true,
                true
            )
            .unwrap_err()
            .contains("reserved for Objective A v4")
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                true,
                false,
                false
            )
            .unwrap_err()
            .contains("--approve-resource-policy")
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Resume,
                OBJECTIVE_A_V4_DATASET_ID,
                true,
                true,
                false
            )
            .unwrap_err()
            .contains("--authorize-training-run")
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                true,
                true,
                true
            )
            .is_ok()
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Validate,
                OBJECTIVE_A_V4_DATASET_ID,
                false,
                false,
                false
            )
            .is_ok()
        );
        assert!(
            validate_program_work_authorization(
                CommandKind::Run,
                "other-dataset",
                false,
                false,
                false
            )
            .is_ok()
        );

        let parsed = parse_args(vec![
            "run".into(),
            "--config".into(),
            "config.json".into(),
            "--artifact-root".into(),
            "/tmp/xynoos-auth-test".into(),
            "--approve-resource-policy".into(),
            "--authorize-training-run".into(),
        ])
        .unwrap();
        assert!(parsed.approve_resource_policy);
        assert!(parsed.authorize_training_run);
    }

    #[test]
    fn objective_a_native_run_rejects_unapproved_admission_state() {
        let direct_local_invocation = parse_args(vec![
            "run".into(),
            "--config".into(),
            "task006-objective-a-v4-run.json".into(),
            "--artifact-root".into(),
            "/tmp/xynoos-direct-local-run".into(),
            "--admission-record".into(),
            "docs/reports/TASK-006-U-TRAINING-ADMISSION.json".into(),
            "--run-slot".into(),
            "qualification-1".into(),
            "--approve-resource-policy".into(),
            "--authorize-training-run".into(),
        ])
        .unwrap();
        assert!(direct_local_invocation.approve_resource_policy);
        assert!(direct_local_invocation.authorize_training_run);
        let admission: Value = serde_json::from_str(include_str!(
            "../../../../docs/reports/TASK-006-U-TRAINING-ADMISSION.json"
        ))
        .unwrap();
        assert!(
            require_admission_conditions(&admission, "qualification-1")
                .unwrap_err()
                .contains("not evidenced")
        );
        assert!(
            validate_training_workflow_context(TrainingWorkflowContext {
                run_slot: "qualification-1",
                repository_id: "samuelindra123/xynoos-cyber-model",
                github_actions: None,
                event_name: None,
                git_ref: None,
                workflow_ref: None,
                run_attempt: None,
                run_id: None,
                environment_slot: None,
            })
            .unwrap_err()
            .contains("restricted to its admitted main-branch workflow")
        );
    }

    #[test]
    fn objective_a_native_run_requires_the_exact_main_workflow_context() {
        assert!(
            validate_training_workflow_context(TrainingWorkflowContext {
                run_slot: "qualification-1",
                repository_id: "samuelindra123/xynoos-cyber-model",
                github_actions: Some("true"),
                event_name: Some("workflow_dispatch"),
                git_ref: Some("refs/heads/main"),
                workflow_ref: Some("samuelindra123/xynoos-cyber-model/.github/workflows/train-cpu.yml@refs/heads/main"),
                run_attempt: Some("1"),
                run_id: Some("123456789"),
                environment_slot: Some("qualification-1"),
            })
            .is_ok()
        );
        assert!(
            validate_training_workflow_context(TrainingWorkflowContext {
                run_slot: "qualification-1",
                repository_id: "samuelindra123/xynoos-cyber-model",
                github_actions: Some("true"),
                event_name: Some("workflow_dispatch"),
                git_ref: Some("refs/heads/main"),
                workflow_ref: Some("samuelindra123/xynoos-cyber-model/.github/workflows/train-cpu.yml@refs/heads/main"),
                run_attempt: Some("2"),
                run_id: Some("123456789"),
                environment_slot: Some("qualification-1"),
            })
            .is_err()
        );

        let config_sha = "a".repeat(64);
        let head_sha = "b".repeat(40);
        let workflow_run = json!({
            "id": 123456789_u64,
            "run_attempt": 1,
            "event": "workflow_dispatch",
            "status": "in_progress",
            "conclusion": null,
            "head_branch": "main",
            "head_sha": head_sha,
            "path": ".github/workflows/train-cpu.yml",
            "display_title": format!("XYNOOS Objective A v4 qualification-1 {config_sha}"),
            "repository": {"full_name": "samuelindra123/xynoos-cyber-model"}
        });
        assert!(
            validate_workflow_run_metadata(
                &workflow_run,
                "samuelindra123/xynoos-cyber-model",
                "123456789",
                1,
                &head_sha,
                "qualification-1",
                &config_sha,
            )
            .is_ok()
        );
        assert!(
            validate_workflow_run_metadata(
                &json!({}),
                "samuelindra123/xynoos-cyber-model",
                "123456789",
                1,
                &head_sha,
                "qualification-1",
                &config_sha,
            )
            .is_err()
        );
    }

    #[test]
    fn v4_cli_arguments_carry_admission_record_and_finite_slot() {
        let parsed = parse_args(vec![
            "run".into(),
            "--config".into(),
            "config.json".into(),
            "--artifact-root".into(),
            "/tmp/xynoos-admission-test".into(),
            "--admission-record".into(),
            "/tmp/admission.json".into(),
            "--run-slot".into(),
            "qualification-1".into(),
        ])
        .unwrap();
        assert_eq!(
            parsed.admission_record.as_deref(),
            Some(Path::new("/tmp/admission.json"))
        );
        assert_eq!(parsed.run_slot.as_deref(), Some("qualification-1"));
    }

    fn scope_limits(
        max_runtime_seconds: u64,
        max_process_attempts: u64,
        cumulative_work: u64,
        max_updates: u64,
        token_limit: u64,
    ) -> RunLimits {
        RunLimits::new(
            1,
            max_updates,
            token_limit,
            token_limit,
            cumulative_work,
            ResourceLimits::MAX_BYTES,
            Duration::from_secs(max_runtime_seconds),
            Duration::from_secs(90),
            1,
            1,
        )
        .unwrap()
        .with_max_process_attempts(max_process_attempts)
        .unwrap()
    }

    #[test]
    fn elevated_resource_envelope_is_limited_to_objective_a_v4() {
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                "other-dataset",
                scope_limits(120, 2, 8_000_000_000, 24, 768),
                24,
                None,
            )
            .is_ok()
        );
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                "other-dataset",
                scope_limits(180, 2, 8_000_000_000, 24, 768),
                24,
                None,
            )
            .unwrap_err()
            .contains("generic resource ceilings")
        );
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                "other-dataset",
                scope_limits(120, 4, 8_000_000_000, 24, 768),
                24,
                None,
            )
            .is_err()
        );
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                scope_limits(180, 2, 8_000_000_000, 15, 480),
                14,
                Some(OBJECTIVE_A_V4_PROGRAM_WORK_BUDGET),
            )
            .is_ok()
        );
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                scope_limits(181, 2, 8_000_000_000, 15, 480),
                14,
                Some(OBJECTIVE_A_V4_PROGRAM_WORK_BUDGET),
            )
            .is_err()
        );
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                scope_limits(180, 2, 8_000_000_001, 15, 480),
                14,
                Some(OBJECTIVE_A_V4_PROGRAM_WORK_BUDGET),
            )
            .is_err()
        );
        let mut altered_program_work = OBJECTIVE_A_V4_PROGRAM_WORK_BUDGET;
        altered_program_work.ceiling += 1;
        assert!(
            validate_training_resource_envelope(
                CommandKind::Run,
                OBJECTIVE_A_V4_DATASET_ID,
                scope_limits(180, 2, 8_000_000_000, 15, 480),
                14,
                Some(altered_program_work),
            )
            .is_err()
        );
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = env::temp_dir().join(format!(
                "task006-cli-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn temp_entries(root: &Path) -> Vec<PathBuf> {
        fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect()
    }

    #[test]
    fn objective_a_program_work_budget_admits_one_recovery_and_rejects_a_second() {
        let budget = ProgramWorkBudget {
            ceiling: 10_000_000_000,
            lineage_ceiling: 8_000_000_000,
            state_present_recovery: 5_903_882_668,
            state_absent_recovery: 7_101_720_396,
            second_recovery: 1_200_065_952,
            initialization: 40_236_560,
            baseline_ceiling: 900_000_000,
            scorer_ceiling: 600_000_000,
        };
        budget.validate(8_000_000_000).unwrap();
        assert_eq!(budget.max_admitted_program_work().unwrap(), 9_540_236_560);
        assert_eq!(
            budget.required_recovery_program_work().unwrap(),
            8_641_956_956
        );
        assert!(budget.max_admitted_program_work().unwrap() <= budget.ceiling);
        assert!(budget.lineage_ceiling - budget.state_absent_recovery < budget.second_recovery);

        let mut permits_second_recovery = budget;
        permits_second_recovery.state_absent_recovery = 6_600_000_000;
        permits_second_recovery.ceiling = 10_000_000_000;
        assert!(permits_second_recovery.validate(8_000_000_000).is_err());

        let mut aggregate_overflow = budget;
        aggregate_overflow.ceiling = 9_000_000_000;
        assert!(aggregate_overflow.validate(8_000_000_000).is_err());

        let mut exceeds_program_envelope = budget;
        exceeds_program_envelope.ceiling = MAX_PROGRAM_WORK + 1;
        assert!(exceeds_program_envelope.validate(8_000_000_000).is_err());
    }

    #[test]
    fn cli_training_stream_keeps_every_v4_row_at_batch_one_context_32() {
        // Exercises the production CLI stream configuration without creating
        // a Trainer or applying an optimizer update.
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dataset_root = repository.join("../../datasets/task006-objective-a-v4");
        let dataset = ManifestValidator::open(&dataset_root, DatasetLimits::MAX).unwrap();
        let fitted = dataset
            .fit_bpe(Split::Train, 32, TokenizerLimits::MAX)
            .unwrap();
        let config = training_stream_config(TokenizerLimits::MAX);
        let audit: Value = serde_json::from_slice(
            &fs::read(repository.join("../../tools/fixtures/task006-objective-a-v4-audit.json"))
                .unwrap(),
        )
        .unwrap();
        let task_index: Value =
            serde_json::from_slice(&fs::read(dataset_root.join("task-index.json")).unwrap())
                .unwrap();
        let validation_tasks: Vec<Value> = task_index["examples"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|task| task["split"] == "validation")
            .cloned()
            .collect();
        let model = xynoos_transformer::Transformer::new(
            xynoos_transformer::Config::RESEARCH_CANDIDATE,
            fitted.model(),
            107,
            ResourceLimits::default(),
        )
        .unwrap();
        assert_eq!(config.batch.sequence_length, 32);
        assert_eq!(config.batch.stride, 32);
        assert_eq!(config.batch.batch_size, 1);
        assert!(matches!(config.batch.tail, Tail::Pad));

        let mut class_token_ids = std::collections::BTreeMap::new();
        let mut validation_examples = 0_usize;
        let mut exact_class_tokens = 0_usize;
        let mut class_token_nll = 0.0_f64;
        let mut full_sequence_weighted_loss = 0.0_f64;
        let mut validation_supervised_tokens = 0_u64;
        let mut validation_forward_work = 0_u64;
        for (split, expected_batches) in [(Split::Train, 40), (Split::Validation, 12)] {
            let mut source = dataset.fitted_batches(split, &fitted, config).unwrap();
            let mut batches = 0;
            let mut supervised_targets = 0;
            while let Some(batch) = source.next_batch().unwrap() {
                assert_eq!(batch.shape(), [1, MODEL_T]);
                let valid = batch.valid_mask().unwrap();
                let loss = batch.loss_mask().unwrap();
                let valid_positions = valid.iter().map(|&value| usize::from(value)).sum::<usize>();
                assert!(valid_positions > 0);
                assert_eq!(loss, valid);
                assert_eq!(
                    batch.target()[valid_positions - 1],
                    xynoos_tokenizer::SpecialToken::Eos.id()
                );
                if split == Split::Validation {
                    let task = &validation_tasks[batches];
                    let task_id = task["document_id"].as_str().unwrap();
                    let record = dataset
                        .records()
                        .iter()
                        .find(|record| record.document_id == task_id)
                        .unwrap();
                    let payload = fs::read(dataset_root.join(&record.payload_path)).unwrap();
                    let prompt_end = task["prompt_completion_start_byte_offset"]
                        .as_u64()
                        .unwrap() as usize;
                    let target_end = task["target_end_byte_offset"].as_u64().unwrap() as usize;
                    let prompt = fitted
                        .model()
                        .encode_with_specials(
                            &payload[..prompt_end],
                            Boundaries {
                                bos: true,
                                eos: false,
                            },
                            TokenizerLimits::MAX,
                        )
                        .unwrap();
                    assert_eq!(
                        prompt.len(),
                        task["generation_prompt_prefix_bpe_tokens"]
                            .as_u64()
                            .unwrap() as usize
                            + 1
                    );
                    let completion = fitted
                        .model()
                        .encode_bytes(&payload[prompt_end..target_end], TokenizerLimits::MAX)
                        .unwrap();
                    assert_eq!(completion.len(), 1);
                    let label = task["target"].as_str().unwrap();
                    let token_id = completion[0];
                    if let Some(previous) = class_token_ids.insert(label.to_owned(), token_id) {
                        assert_eq!(previous, token_id);
                    }
                    let completion_text = format!("={label}");
                    assert_eq!(
                        audit["class_completion_token_ids"][&completion_text]
                            .as_u64()
                            .unwrap() as u32,
                        token_id
                    );

                    let evaluation = model.evaluate_batch(&batch).unwrap();
                    let metrics = evaluation.metrics().unwrap();
                    validation_forward_work += metrics.forward_work as u64;
                    let logits = evaluation.logits();
                    assert_eq!(logits.shape(), [1, MODEL_T, 292]);
                    let prompt_position = task["generation_prompt_prefix_bpe_tokens"]
                        .as_u64()
                        .unwrap() as usize;
                    assert_eq!(prompt_position + 1, prompt.len());
                    assert_eq!(&batch.input()[..prompt.len()], prompt.as_slice());
                    assert_eq!(batch.target()[prompt_position], token_id);
                    let start = prompt_position * 292;
                    let next_token_logits = &logits.data()[start..start + 292];
                    assert!(next_token_logits.iter().all(|value| value.is_finite()));
                    let maximum = next_token_logits
                        .iter()
                        .copied()
                        .map(f64::from)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let log_partition = maximum
                        + next_token_logits
                            .iter()
                            .map(|value| (f64::from(*value) - maximum).exp())
                            .sum::<f64>()
                            .ln();
                    let nll = log_partition - f64::from(next_token_logits[token_id as usize]);
                    assert!(nll.is_finite() && nll >= 0.0);
                    class_token_nll += nll;
                    let mut best = None;
                    for (candidate, logit) in next_token_logits.iter().enumerate() {
                        if candidate as u32 == SpecialToken::Bos.id()
                            || candidate as u32 == SpecialToken::Pad.id()
                            || candidate as u32 == SpecialToken::DocSep.id()
                        {
                            continue;
                        }
                        if best.is_none_or(|previous| *logit > next_token_logits[previous]) {
                            best = Some(candidate);
                        }
                    }
                    let predicted = best.expect("vocabulary has sampleable tokens") as u32;
                    exact_class_tokens += usize::from(predicted == token_id);
                    let supervised = loss.iter().map(|&value| u64::from(value)).sum::<u64>();
                    full_sequence_weighted_loss += f64::from(evaluation.loss()) * supervised as f64;
                    validation_supervised_tokens += supervised;
                    validation_examples += 1;
                }
                supervised_targets += loss.iter().map(|&value| usize::from(value)).sum::<usize>();
                batches += 1;
            }
            assert_eq!(batches, expected_batches);
            assert!(supervised_targets > 0);
            assert_eq!(source.stats().batches, expected_batches);
            assert_eq!(source.stats().dropped_tails, 0);
        }
        assert_eq!(validation_examples, 12);
        assert_eq!(class_token_ids.len(), 2);
        assert_eq!(
            class_token_ids["even"],
            audit["class_completion_token_ids"]["=even"]
                .as_u64()
                .unwrap() as u32
        );
        assert_eq!(
            class_token_ids["odd"],
            audit["class_completion_token_ids"]["=odd"]
                .as_u64()
                .unwrap() as u32
        );
        assert_eq!(
            validation_supervised_tokens,
            audit["supervised_targets_by_split"]["validation"]
                .as_u64()
                .unwrap()
        );
        eprintln!(
            "TASK006_I_V4_BASELINE seed=107 validation_examples={validation_examples} completion_token_nll={:.15} greedy_exact_class_tokens={exact_class_tokens}/{validation_examples} full_sequence_token_weighted_cross_entropy={:.15} supervised_tokens={validation_supervised_tokens} forward_work={validation_forward_work} completion_token_ids==even:{};=odd:{}",
            class_token_nll / validation_examples as f64,
            full_sequence_weighted_loss / validation_supervised_tokens as f64,
            class_token_ids["even"],
            class_token_ids["odd"],
        );
    }

    #[test]
    fn checkpoint_bound_validation_scorer_reads_only_validation_payloads() {
        let scratch = Scratch::new("score-validation-control");
        let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap();
        let dataset_root = repository.join("datasets/task006-objective-a-v4");
        let manifest_bytes = fs::read(dataset_root.join("manifest.json")).unwrap();
        let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
        let tokenizer_bytes = fs::read(dataset_root.join("tokenizer.tsv")).unwrap();
        let tokenizer_sha256 = hex(&Sha256::digest(&tokenizer_bytes));
        let config_path = repository.join("target/task006-v4-score-validation-test.json");
        let value = json!({
            "schema_version":2,
            "experiment_id":"task006-v4-score-software-control",
            "repository_id":"samuelindra123/xynoos-cyber-model",
            "source_revision":env!("XYNOOS_BUILD_SOURCE_REVISION"),
            "source_kind":"manifest-v1-stream",
            "dataset_root":dataset_root.display().to_string(),
            "tokenizer_artifact":dataset_root.join("tokenizer.tsv").display().to_string(),
            "tokenizer_fit_record":dataset_root.join("tokenizer-fit.jsonl").display().to_string(),
            "dataset_id":manifest["dataset_id"],
            "dataset_manifest_sha256":hex(&Sha256::digest(&manifest_bytes)),
            "tokenizer_sha256":tokenizer_sha256,
            "optimizer":{"beta1":0.9,"beta2":0.999,"epsilon":1e-8,"weight_decay":0.01},
            "schedule":{"total_updates":14,"warmup_updates":0,"peak_rate":0.001,"final_rate":0.0001},
            "limits":{
                "microbatches_per_update":1,
                "max_updates":15,
                "consumed_tokens":480,
                "supervised_tokens":480,
                "cumulative_work":5900000000_u64,
                "owned_memory_bytes":67108864,
                "max_runtime_seconds":120,
                "max_attempt_runtime_seconds":90,
                "max_process_attempts":2,
                "checkpoint_every_updates":1,
                "validation_every_updates":14
            },
            "memory":{"data_allowance_bytes":4194304},
            "autograd":{"bytes":67108864,"values":100000,"operations":100000,"work":100000000},
            "gradient_clip":1.0,
            "seed":107,
            "evaluation":{
                "max_batches":12,
                "max_consumed_tokens":384,
                "max_forward_work":1000000000_u64,
                "max_source_bytes":4194304,
                "max_batch_positions":32
            }
        });
        let mut config_bytes = serde_json::to_vec_pretty(&value).unwrap();
        config_bytes.push(b'\n');
        fs::write(&config_path, config_bytes).unwrap();
        let mut prepared = prepare(&config_path).unwrap();
        fs::remove_file(&config_path).unwrap();
        assert_eq!(
            prepared.dataset_id,
            manifest["dataset_id"].as_str().unwrap()
        );
        assert_eq!(prepared.tokenizer.artifact(), tokenizer_bytes);
        assert_eq!(
            prepared.tokenizer.record().dataset_id,
            manifest["dataset_id"].as_str().unwrap()
        );

        let admitted_dataset_root = prepared.dataset_root.clone();
        prepared.dataset_root = scratch.0.join("missing-dataset-root");
        let tiny_memory = score_validation(
            &prepared,
            &scratch.0.join("missing-artifacts"),
            &ScoreValidationArgs {
                checkpoint_sha256: "00".repeat(32),
                tokenizer_sha256: tokenizer_sha256.clone(),
                task_index_sha256: "00".repeat(32),
                work_limit: Some(600_000_000),
                memory_limit_bytes: Some(1),
                runtime_limit_seconds: Some(90),
                context_limit: Some(InferenceLimits::MAX_CONTEXT_TOKENS),
            },
            std::time::Instant::now(),
        )
        .unwrap_err();
        assert!(tiny_memory.contains("inference memory limit"));
        prepared.dataset_root = admitted_dataset_root;

        let root = scratch.0.join("artifacts");
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        write_sidecar(&root, &prepared).unwrap();
        verify_sidecar(&root, &prepared).unwrap();
        let limits = ResourceLimits::new(
            64 * 1024 * 1024,
            ResourceLimits::MAX_VALUES,
            ResourceLimits::MAX_OPERATIONS,
            ResourceLimits::MAX_WORK,
        );
        let model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            prepared.tokenizer.model(),
            107,
            limits,
        )
        .unwrap();
        let optimizer = AdamW::new(model.parameters(), prepared.config.optimizer()).unwrap();
        let snapshot = CheckpointSnapshot::new(
            &prepared.identity,
            prepared.config,
            &model,
            &optimizer,
            CheckpointCounters::default(),
            Tail::Pad,
        )
        .unwrap();
        CheckpointCodec::write_atomic(&root, &snapshot).unwrap();
        let checkpoint = CheckpointCodec::load(
            &root,
            &prepared.identity,
            prepared.config,
            prepared.tokenizer.model(),
        )
        .unwrap();
        assert!(matches!(checkpoint.tail_policy, Tail::Pad));
        let task_index_bytes = fs::read(dataset_root.join("task-index.json")).unwrap();
        let task_index: Value = serde_json::from_slice(&task_index_bytes).unwrap();
        let task_index_sha256 = hex(&Sha256::digest(&task_index_bytes));
        let output = score_validation(
            &prepared,
            &root,
            &ScoreValidationArgs {
                checkpoint_sha256: hex(&checkpoint.digest),
                tokenizer_sha256,
                task_index_sha256: task_index_sha256.clone(),
                work_limit: Some(600_000_000),
                memory_limit_bytes: Some(64 * 1024 * 1024),
                runtime_limit_seconds: Some(90),
                context_limit: Some(InferenceLimits::MAX_CONTEXT_TOKENS),
            },
            std::time::Instant::now(),
        )
        .unwrap();
        assert_eq!(output["status"], "scored");
        assert_eq!(output["dataset"]["validation_examples"], 12);
        assert_eq!(output["dataset"]["dataset_id"], manifest["dataset_id"]);
        assert_eq!(output["dataset"]["task_index_sha256"], task_index_sha256);
        assert_eq!(output["dataset"]["public_test_payloads_opened"], false);
        assert_eq!(
            output["dataset"]["task_index_includes_public_test_label_metadata"],
            true
        );
        assert_eq!(output["model"]["checkpoint_optimizer_step"], 0);
        assert!(
            output["validation"]["mean_completion_token_nll"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
        assert_eq!(
            output["validation"]["per_example"]
                .as_array()
                .unwrap()
                .len(),
            12
        );
        assert!(
            output["resources"]["inference_work_bound_units"]
                .as_u64()
                .unwrap()
                <= 600_000_000
        );
        assert!(
            output["resources"]["owned_memory_peak_bound_bytes"]
                .as_u64()
                .unwrap()
                <= 64 * 1024 * 1024
        );

        let scored_rows = output["validation"]["per_example"].as_array().unwrap();
        let mut validation_stream = prepared
            .dataset
            .fitted_batches(Split::Validation, &prepared.tokenizer, prepared.stream)
            .unwrap();
        let mut baseline_rows = 0usize;
        while let Some(batch) = validation_stream.next_batch().unwrap() {
            let task = &task_index["examples"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|task| task["split"] == "validation")
                .nth(baseline_rows)
                .unwrap()
                .clone();
            let prompt_position = task["generation_prompt_prefix_bpe_tokens"]
                .as_u64()
                .unwrap() as usize;
            let evaluation = model.evaluate_batch(&batch).unwrap();
            let logits = evaluation.logits();
            let start = prompt_position * Config::RESEARCH_CANDIDATE.vocabulary;
            let values = &logits.data()[start..start + Config::RESEARCH_CANDIDATE.vocabulary];
            let expected = scored_rows[baseline_rows]["expected_token_id"]
                .as_u64()
                .unwrap() as u32;
            let maximum = values
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let partition = values
                .iter()
                .map(|value| (f64::from(*value) - maximum).exp())
                .sum::<f64>();
            let baseline_nll = (maximum - f64::from(values[expected as usize])) + partition.ln();
            let mut baseline_greedy = None;
            for (candidate, value) in values.iter().enumerate() {
                if [
                    SpecialToken::Bos.id(),
                    SpecialToken::Pad.id(),
                    SpecialToken::DocSep.id(),
                ]
                .contains(&(candidate as u32))
                {
                    continue;
                }
                if baseline_greedy.is_none_or(|best| *value > values[best]) {
                    baseline_greedy = Some(candidate);
                }
            }
            let baseline_greedy = baseline_greedy.unwrap() as u32;
            assert_eq!(
                scored_rows[baseline_rows]["predicted_token_id"], baseline_greedy,
                "greedy prediction differs from the full-sequence baseline at row {baseline_rows}"
            );
            assert!(
                (scored_rows[baseline_rows]["negative_log_likelihood"]
                    .as_f64()
                    .unwrap()
                    - baseline_nll)
                    .abs()
                    < 1e-6,
                "NLL differs from the full-sequence baseline at row {baseline_rows}"
            );
            baseline_rows += 1;
        }
        assert_eq!(baseline_rows, 12);
        eprintln!("TASK006_I_V4_SCORE_VALIDATION {}", output);
    }

    #[test]
    fn artifact_root_must_not_be_group_or_world_accessible() {
        let scratch = Scratch::new("private-root");
        let root = scratch.0.join("permissive");
        fs::create_dir(&root).unwrap();
        assert!(validate_root(&root).is_err());

        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(validate_root(&root).is_ok());
    }

    #[test]
    fn sidecar_failures_before_publication_clean_staging() {
        for boundary in [
            SidecarBoundary::BeforeStaging,
            SidecarBoundary::AfterStaging,
            SidecarBoundary::AfterWrite,
            SidecarBoundary::AfterFileSync,
        ] {
            let scratch = Scratch::new("sidecar-prepublish");
            let bytes = b"{\"schema_version\":2}\n";
            let result = publish_initial_sidecar(&scratch.0, bytes, |current| {
                if current == boundary {
                    Err("injected sidecar failure".into())
                } else {
                    Ok(())
                }
            });
            assert!(result.is_err(), "boundary {boundary:?} did not fail");
            assert!(!scratch.0.join(SIDECAR).exists());
            assert!(
                temp_entries(&scratch.0).is_empty(),
                "staging file remained after {boundary:?}"
            );
            recover_sidecar_staging(&scratch.0).unwrap();
            assert!(temp_entries(&scratch.0).is_empty());
        }
    }

    #[test]
    fn sidecar_failures_after_atomic_publish_leave_a_complete_recoverable_identity() {
        for boundary in [
            SidecarBoundary::AfterPublish,
            SidecarBoundary::BeforePublishDirectorySync,
            SidecarBoundary::AfterPublishDirectorySync,
            SidecarBoundary::AfterTemporaryRemoval,
            SidecarBoundary::BeforeCleanupDirectorySync,
            SidecarBoundary::AfterCleanupDirectorySync,
        ] {
            let scratch = Scratch::new("sidecar-postpublish");
            let bytes = b"{\"schema_version\":2,\"experiment_id\":\"stable\"}\n";
            let result = publish_initial_sidecar(&scratch.0, bytes, |current| {
                if current == boundary {
                    Err("injected sidecar failure".into())
                } else {
                    Ok(())
                }
            });
            assert!(result.is_err(), "boundary {boundary:?} did not fail");
            assert_eq!(fs::read(scratch.0.join(SIDECAR)).unwrap(), bytes);
            assert!(
                temp_entries(&scratch.0) == [scratch.0.join(SIDECAR)],
                "staging file remained after {boundary:?}"
            );
            assert!(read_sidecar(&scratch.0).unwrap()["experiment_id"] == "stable");
        }
    }

    #[test]
    fn sidecar_publication_preserves_existing_artifacts_and_recovers_orphan_staging() {
        let scratch = Scratch::new("sidecar-existing");
        let target = scratch.0.join(SIDECAR);
        fs::write(&target, b"existing artifact\n").unwrap();
        assert!(publish_initial_sidecar(&scratch.0, b"new artifact\n", |_| Ok(())).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"existing artifact\n");

        fs::remove_file(&target).unwrap();
        let orphan = scratch.0.join(".experiment.json-init-999-1.tmp");
        fs::write(&orphan, b"incomplete staging data").unwrap();
        recover_sidecar_staging(&scratch.0).unwrap();
        assert!(!orphan.exists());
        publish_initial_sidecar(&scratch.0, b"{\"schema_version\":2}\n", |_| Ok(())).unwrap();
        assert_eq!(fs::read(target).unwrap(), b"{\"schema_version\":2}\n");
    }

    #[test]
    fn process_identity_detects_pid_reuse_by_start_time_and_boot_id() {
        let current = ProcessIdentity::current().unwrap();
        let encoded = current.encode();
        assert_eq!(ProcessIdentity::parse(&encoded).unwrap(), current);
        assert!(current.is_same_process_alive().unwrap());

        let reused = ProcessIdentity {
            start_time_ticks: current.start_time_ticks + 1,
            ..current
        };
        assert!(!reused.is_same_process_alive().unwrap());

        let missing = ProcessIdentity {
            pid: u32::MAX,
            ..ProcessIdentity::current().unwrap()
        };
        assert!(!missing.is_same_process_alive().unwrap());
    }

    #[test]
    fn generate_arguments_require_both_artifact_hashes_and_reject_duplicates() {
        let scratch = Scratch::new("generate-arguments");
        let root = scratch.0.join("artifacts");
        let mut valid = vec![
            "generate".to_owned(),
            "--config".to_owned(),
            scratch.0.join("experiment.json").display().to_string(),
            "--artifact-root".to_owned(),
            root.display().to_string(),
            "--prompt".to_owned(),
            "--help".to_owned(),
            "--max-tokens".to_owned(),
            "4".to_owned(),
            "--seed".to_owned(),
            "7".to_owned(),
            "--checkpoint-sha256".to_owned(),
            "ab".repeat(32),
            "--tokenizer-sha256".to_owned(),
            "cd".repeat(32),
        ];
        let parsed = parse_args(valid.clone()).unwrap();
        let generation = parsed.generate.unwrap();
        assert_eq!(generation.prompt, "--help");
        assert_eq!(generation.max_tokens, 4);
        assert_eq!(generation.seed, 7);

        valid.extend(["--temperature".to_owned(), "1.0".to_owned()]);
        valid.extend(["--temperature".to_owned(), "2.0".to_owned()]);
        assert!(
            matches!(parse_args(valid), Err(ref error) if error.contains("unknown or duplicate argument"))
        );

        let missing_identity = vec![
            "generate".to_owned(),
            "--config".to_owned(),
            scratch.0.join("experiment.json").display().to_string(),
            "--artifact-root".to_owned(),
            root.display().to_string(),
            "--prompt".to_owned(),
            "test".to_owned(),
            "--max-tokens".to_owned(),
            "1".to_owned(),
            "--seed".to_owned(),
            "0".to_owned(),
        ];
        assert!(matches!(
            parse_args(missing_identity),
            Err(ref error) if error.contains("--checkpoint-sha256 is required")
        ));
    }

    #[test]
    fn validation_scoring_arguments_require_artifact_and_task_index_identities() {
        let scratch = Scratch::new("score-validation-arguments");
        let root = scratch.0.join("artifacts");
        let valid = vec![
            "score-validation".to_owned(),
            "--config".to_owned(),
            scratch.0.join("experiment.json").display().to_string(),
            "--artifact-root".to_owned(),
            root.display().to_string(),
            "--checkpoint-sha256".to_owned(),
            "ab".repeat(32),
            "--tokenizer-sha256".to_owned(),
            "cd".repeat(32),
            "--task-index-sha256".to_owned(),
            "ef".repeat(32),
            "--work-limit".to_owned(),
            "1100000000".to_owned(),
            "--memory-limit-bytes".to_owned(),
            "67108864".to_owned(),
            "--runtime-limit-seconds".to_owned(),
            "90".to_owned(),
        ];
        let parsed = parse_args(valid.clone()).unwrap();
        assert!(parsed.generate.is_none());
        let score = parsed.score_validation.unwrap();
        assert_eq!(score.checkpoint_sha256, "ab".repeat(32));
        assert_eq!(score.tokenizer_sha256, "cd".repeat(32));
        assert_eq!(score.task_index_sha256, "ef".repeat(32));
        assert_eq!(score.work_limit, Some(1_100_000_000));
        assert_eq!(score.memory_limit_bytes, Some(64 * 1024 * 1024));
        assert_eq!(score.runtime_limit_seconds, Some(90));

        let missing_tokenizer = valid.into_iter().take(7).collect::<Vec<_>>();
        assert!(matches!(
            parse_args(missing_tokenizer),
            Err(ref error) if error.contains("--tokenizer-sha256 is required")
        ));
        assert!(is_help_request(&[
            "score-validation".into(),
            "--help".into()
        ]));
    }

    #[test]
    fn inference_holds_shared_lineage_lock_without_masquerading_as_training() {
        let scratch = Scratch::new("generate-lineage-lock");
        let root = scratch.0.join("artifacts");
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let lock = acquire_generation_lineage_lock(&root).unwrap();
        assert!(live_inference_lock(&root).unwrap());
        assert!(live_run_lock(&root).unwrap());
        assert!(!training_status_active(&root).unwrap());
        assert!(matches!(
            AdvisoryLock::acquire(&root.join(".run.lock")),
            Err(LockError::Contended)
        ));
        assert!(reject_training_during_inference(&root).is_err());
        drop(lock);
        assert!(!live_inference_lock(&root).unwrap());
        assert!(reject_training_during_inference(&root).is_ok());
        assert!(!live_run_lock(&root).unwrap());

        let training = AdvisoryLock::acquire(&root.join(".run.lock")).unwrap();
        assert!(acquire_generation_lineage_lock(&root).is_err());
        assert!(training_status_active(&root).unwrap());
        drop(training);
    }

    #[test]
    fn score_validation_releases_all_admission_locks_before_stdout() {
        struct LockCheckingWriter {
            root: PathBuf,
            bytes: Vec<u8>,
        }

        impl Write for LockCheckingWriter {
            fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
                let mut locks = Vec::new();
                for name in [".run.lock", ".inference.lock", ".launch.lock"] {
                    let lock = AdvisoryLock::acquire(&self.root.join(name)).map_err(|_| {
                        std::io::Error::other(format!("{name} remained locked during stdout"))
                    })?;
                    locks.push(lock);
                }
                drop(locks);
                self.bytes.extend_from_slice(buffer);
                Ok(buffer.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let scratch = Scratch::new("score-validation-output-locks");
        let root = scratch.0.join("artifacts");
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let launch_lock = Some(acquire_launch_lock(&root).unwrap());
        let lineage_lock = Some(acquire_generation_lineage_lock(&root).unwrap());
        let mut writer = LockCheckingWriter {
            root: root.clone(),
            bytes: Vec::new(),
        };

        write_score_validation_output(
            &json!({"status":"scored"}),
            std::time::Instant::now(),
            Duration::from_secs(1),
            lineage_lock,
            launch_lock,
            &mut writer,
        )
        .unwrap();

        assert_eq!(
            serde_json::from_slice::<Value>(&writer.bytes).unwrap(),
            json!({"status":"scored"})
        );
        assert!(!live_run_lock(&root).unwrap());
        assert!(!live_inference_lock(&root).unwrap());
        assert!(AdvisoryLock::acquire(&root.join(".launch.lock")).is_ok());
    }

    #[test]
    fn inference_limits_reject_oversized_cli_caps_and_expired_preparation_time() {
        assert!(validate_inference_memory_cap(ResourceLimits::MAX_BYTES).is_ok());
        assert!(validate_inference_memory_cap(ResourceLimits::MAX_BYTES + 1).is_err());
        assert!(validate_inference_runtime_cap(15, 15).is_ok());
        assert!(validate_inference_runtime_cap(16, 15).is_err());
        assert!(validate_inference_runtime_cap(121, 121).is_err());
        assert!(remaining_runtime(std::time::Instant::now(), Duration::ZERO).is_err());
        assert!(remaining_runtime(std::time::Instant::now(), Duration::from_secs(1)).is_ok());
    }

    #[test]
    fn unowned_lineage_lock_errors_do_not_publish_startup_failure() {
        assert!(!should_publish_startup_failure(
            &TrainingError::RunLockContended
        ));
        assert!(!should_publish_startup_failure(
            &TrainingError::RunLockRecoveryFailure(std::io::ErrorKind::PermissionDenied)
        ));
        assert!(should_publish_startup_failure(
            &TrainingError::InvalidConfiguration
        ));
    }

    #[test]
    fn subcommand_help_is_successful_without_consuming_prompt_text() {
        assert!(is_help_request(&["run".into(), "--help".into()]));
        assert!(is_help_request(&["generate".into(), "-h".into()]));
        assert!(is_help_request(&["score-validation".into(), "-h".into()]));
        assert!(!is_help_request(&[
            "generate".into(),
            "--prompt".into(),
            "--help".into()
        ]));
    }
}
