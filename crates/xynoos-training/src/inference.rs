//! Bounded native CPU inference over validated XYNOOS checkpoints.

use std::{fmt, path::Path, time::Duration, time::Instant};

use sha2::{Digest, Sha256};
use xynoos_autograd::{AutogradError, ResourceLimits};
use xynoos_tokenizer::{
    Boundaries, SpecialToken, Tokenizer, TokenizerArtifact, TokenizerError, TokenizerLimits,
};
use xynoos_transformer::{Config, Transformer};

use crate::{CheckpointCodec, RunIdentity, TrainingConfig, TrainingError, process_vm_hwm_bytes};

const MAX_GENERATION_WORK: u64 = 8_000_000_000;
const MAX_INFERENCE_RUNTIME: Duration = Duration::from_secs(120);
// At the ordinary 100M per-pass work ceiling, this no-cache reference path
// admits inputs through 47 tokens. A 48-token input exceeds the measured
// forward-work ceiling, so the total sequence limit is 48 including output.
const MAX_INFERENCE_CONTEXT: usize = 48;
const MAX_SCORING_EXAMPLES: usize = 256;
const CHECKPOINT_STAGE_BOUND: usize = 17 * 1024 * 1024;
const MODEL_STAGE_BOUND_PER_PARAMETER: usize = 8;
const INFERENCE_TEMPORARY_MEMORY_BOUND: usize = TokenizerLimits::MAX.buffer_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceLimits {
    context_tokens: usize,
    generated_tokens: usize,
    total_work_units: u64,
    owned_memory_bytes: usize,
    runtime: Duration,
}

impl InferenceLimits {
    pub const MAX_WORK_UNITS: u64 = MAX_GENERATION_WORK;
    pub const MAX_RUNTIME: Duration = MAX_INFERENCE_RUNTIME;
    pub const MAX_CONTEXT_TOKENS: usize = MAX_INFERENCE_CONTEXT;

    pub fn new(
        context_tokens: usize,
        generated_tokens: usize,
        total_work_units: u64,
        owned_memory_bytes: usize,
        runtime: Duration,
    ) -> Result<Self, InferenceError> {
        if context_tokens == 0
            || context_tokens > MAX_INFERENCE_CONTEXT
            || generated_tokens > Config::RESEARCH_CANDIDATE.context
            || total_work_units == 0
            || total_work_units > MAX_GENERATION_WORK
            || owned_memory_bytes == 0
            || owned_memory_bytes > ResourceLimits::MAX_BYTES
            || runtime.is_zero()
            || runtime > MAX_INFERENCE_RUNTIME
        {
            return Err(InferenceError::InvalidLimits);
        }
        Ok(Self {
            context_tokens,
            generated_tokens,
            total_work_units,
            owned_memory_bytes,
            runtime,
        })
    }

    pub fn context_tokens(self) -> usize {
        self.context_tokens
    }

    pub fn generated_tokens(self) -> usize {
        self.generated_tokens
    }

    pub fn total_work_units(self) -> u64 {
        self.total_work_units
    }

    pub fn owned_memory_bytes(self) -> usize {
        self.owned_memory_bytes
    }

    pub fn runtime(self) -> Duration {
        self.runtime
    }

    fn parameter_limits(
        self,
        tokenizer_bytes: usize,
        remaining_work: u64,
        initialization_work: u64,
    ) -> Result<ResourceLimits, InferenceError> {
        let reserved_bytes = tokenizer_bytes
            .checked_add(INFERENCE_TEMPORARY_MEMORY_BOUND)
            .ok_or(InferenceError::ArithmeticOverflow)?;
        let ledger_bytes = self.owned_memory_bytes.checked_sub(reserved_bytes).ok_or(
            InferenceError::MemoryLimit {
                requested: reserved_bytes,
                limit: self.owned_memory_bytes,
            },
        )?;
        let pass_work = usize::try_from(remaining_work)
            .unwrap_or(usize::MAX)
            .min(ResourceLimits::MAX_WORK)
            .max(
                usize::try_from(initialization_work)
                    .map_err(|_| InferenceError::ArithmeticOverflow)?,
            );
        Ok(ResourceLimits::new(
            ledger_bytes,
            ResourceLimits::MAX_VALUES,
            ResourceLimits::MAX_OPERATIONS,
            pass_work,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecodingStrategy {
    Greedy,
    Sample { temperature: f32, top_k: usize },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationRequest {
    max_new_tokens: usize,
    seed: u64,
    strategy: DecodingStrategy,
}

impl GenerationRequest {
    pub fn new(
        max_new_tokens: usize,
        seed: u64,
        strategy: DecodingStrategy,
    ) -> Result<Self, InferenceError> {
        if let DecodingStrategy::Sample { temperature, top_k } = strategy
            && (!temperature.is_finite() || temperature <= 0.0 || top_k > 292)
        {
            return Err(InferenceError::InvalidRequest("sampling_configuration"));
        }
        Ok(Self {
            max_new_tokens,
            seed,
            strategy,
        })
    }

    pub fn max_new_tokens(self) -> usize {
        self.max_new_tokens
    }

    pub fn seed(self) -> u64 {
        self.seed
    }

    pub fn strategy(self) -> DecodingStrategy {
        self.strategy
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    EndOfSequence,
    MaxTokens,
    ContextLimit,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EndOfSequence => "eos",
            Self::MaxTokens => "max_tokens",
            Self::ContextLimit => "context_limit",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationResult {
    pub prompt_token_ids: Vec<u32>,
    pub generated_token_ids: Vec<u32>,
    pub finish_reason: FinishReason,
    pub forward_passes: usize,
    pub forward_work_units: u64,
    pub load_work_units: u64,
    pub tokenizer_work_limit_units: u64,
    pub inference_work_bound_units: u64,
    pub first_token_latency: Option<Duration>,
    pub generation_elapsed: Duration,
    pub tokens_per_second: Option<f64>,
    pub owned_memory_peak_bytes: usize,
    pub process_vm_hwm_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredNextToken {
    pub expected_token_id: u32,
    pub predicted_token_id: u32,
    pub negative_log_likelihood: f64,
    pub context_tokens: usize,
    pub forward_work_units: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenScoringResult {
    pub examples: Vec<ScoredNextToken>,
    pub load_work_units: u64,
    pub tokenizer_work_limit_units: u64,
    pub forward_work_units: u64,
    pub inference_work_bound_units: u64,
    pub owned_memory_peak_bytes: usize,
    pub process_vm_hwm_bytes: Option<u64>,
    pub elapsed: Duration,
}

#[derive(Debug, PartialEq, Eq)]
pub enum InferenceError {
    InvalidLimits,
    InvalidRequest(&'static str),
    Checkpoint(TrainingError),
    Transformer(xynoos_transformer::Error),
    Tokenizer(TokenizerError),
    ArithmeticOverflow,
    ContextLimit { limit: usize, actual: usize },
    WorkLimit { requested: u64, limit: u64 },
    MemoryLimit { requested: usize, limit: usize },
    RuntimeLimit { limit: Duration },
    InvalidToken { position: usize, token: u32 },
    NonFiniteLogit { token: usize },
    InvalidProbabilityMass,
}

impl fmt::Display for InferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for InferenceError {}

impl From<TrainingError> for InferenceError {
    fn from(error: TrainingError) -> Self {
        Self::Checkpoint(error)
    }
}

impl From<xynoos_transformer::Error> for InferenceError {
    fn from(error: xynoos_transformer::Error) -> Self {
        Self::Transformer(error)
    }
}

impl From<TokenizerError> for InferenceError {
    fn from(error: TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

/// A loaded checkpoint whose parameters are held by the project's native model.
#[derive(Debug)]
pub struct NativeInferenceModel {
    model: Transformer,
    source_revision: String,
    checkpoint_sha256: [u8; 32],
    configuration_sha256: [u8; 32],
    tokenizer_sha256: [u8; 32],
    parameter_sha256: [u8; 32],
    checkpoint_optimizer_step: u64,
    checkpoint_bytes: u64,
    initialization_seed: u64,
    load_work_units: u64,
    loading_memory_bound_bytes: usize,
    tokenizer_retained_bytes: usize,
    limits: InferenceLimits,
    load_elapsed: Duration,
}

impl NativeInferenceModel {
    pub fn load_checkpoint(
        root: &Path,
        identity: &RunIdentity,
        config: TrainingConfig,
        tokenizer: &Tokenizer,
        limits: InferenceLimits,
    ) -> Result<Self, InferenceError> {
        if config.model() != Config::RESEARCH_CANDIDATE {
            return Err(InferenceError::InvalidRequest("model_configuration"));
        }
        let tokenizer_bytes = tokenizer.retained_bytes()?;
        let model_stage_bound = config
            .model()
            .parameter_count()
            .map_err(InferenceError::Transformer)?
            .checked_mul(MODEL_STAGE_BOUND_PER_PARAMETER)
            .ok_or(InferenceError::ArithmeticOverflow)?;
        let loading_peak = CHECKPOINT_STAGE_BOUND
            .checked_add(model_stage_bound)
            .and_then(|bytes| bytes.checked_add(tokenizer_bytes))
            .and_then(|bytes| bytes.checked_add(INFERENCE_TEMPORARY_MEMORY_BOUND))
            .ok_or(InferenceError::ArithmeticOverflow)?;
        if loading_peak > limits.owned_memory_bytes {
            return Err(InferenceError::MemoryLimit {
                requested: loading_peak,
                limit: limits.owned_memory_bytes,
            });
        }
        let started = Instant::now();
        let checkpoint_bytes = checkpoint_file_size(root)?;
        let initialization_work = u64::try_from(
            Transformer::initialization_work_for(config.model())
                .map_err(InferenceError::Transformer)?,
        )
        .map_err(|_| InferenceError::ArithmeticOverflow)?;
        let tokenizer_identity_work = u64::try_from(TokenizerLimits::MAX.artifact_bytes)
            .map_err(|_| InferenceError::ArithmeticOverflow)?;
        let load_work_units = checkpoint_bytes
            .checked_mul(2)
            .and_then(|read_work| read_work.checked_add(initialization_work))
            .and_then(|work| work.checked_add(tokenizer_identity_work))
            .ok_or(InferenceError::ArithmeticOverflow)?;
        if load_work_units > limits.total_work_units {
            return Err(InferenceError::WorkLimit {
                requested: load_work_units,
                limit: limits.total_work_units,
            });
        }
        let remaining_work = limits.total_work_units - load_work_units;
        let checkpoint = CheckpointCodec::load(root, identity, config, tokenizer)?;
        let parameters = Transformer::from_parameter_values(
            config.model(),
            tokenizer,
            limits.parameter_limits(tokenizer_bytes, remaining_work, initialization_work)?,
            &checkpoint.parameters,
        )?;
        let parameter_sha256 = parameter_identity_sha256(&checkpoint.parameters);
        let loaded = Self {
            model: parameters,
            source_revision: checkpoint.identity.source_revision().to_owned(),
            checkpoint_sha256: checkpoint.digest,
            configuration_sha256: checkpoint.configuration_digest,
            tokenizer_sha256: checkpoint.identity.tokenizer_sha256(),
            parameter_sha256,
            checkpoint_optimizer_step: checkpoint.optimizer_step,
            checkpoint_bytes,
            initialization_seed: checkpoint.config.seed(),
            load_work_units,
            loading_memory_bound_bytes: loading_peak,
            tokenizer_retained_bytes: tokenizer_bytes,
            limits,
            load_elapsed: started.elapsed(),
        };
        if loaded.load_elapsed > limits.runtime {
            return Err(InferenceError::RuntimeLimit {
                limit: limits.runtime,
            });
        }
        Ok(loaded)
    }

    pub fn model_config(&self) -> Config {
        self.model.config()
    }

    pub fn parameter_count(&self) -> usize {
        self.model.parameter_count()
    }

    pub fn source_revision(&self) -> &str {
        &self.source_revision
    }

    pub fn checkpoint_sha256(&self) -> [u8; 32] {
        self.checkpoint_sha256
    }

    pub fn configuration_sha256(&self) -> [u8; 32] {
        self.configuration_sha256
    }

    pub fn tokenizer_sha256(&self) -> [u8; 32] {
        self.tokenizer_sha256
    }

    pub fn parameter_sha256(&self) -> [u8; 32] {
        self.parameter_sha256
    }

    pub fn checkpoint_optimizer_step(&self) -> u64 {
        self.checkpoint_optimizer_step
    }

    pub fn checkpoint_bytes(&self) -> u64 {
        self.checkpoint_bytes
    }

    pub fn load_work_units(&self) -> u64 {
        self.load_work_units
    }

    pub fn loading_memory_bound_bytes(&self) -> usize {
        self.loading_memory_bound_bytes
    }

    pub fn initialization_seed(&self) -> u64 {
        self.initialization_seed
    }

    pub fn load_elapsed(&self) -> Duration {
        self.load_elapsed
    }

    pub fn limits(&self) -> InferenceLimits {
        self.limits
    }

    pub fn tokenize_prompt(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
    ) -> Result<Vec<u32>, InferenceError> {
        self.validate_tokenizer(tokenizer)?;
        let mut tokenizer_limits = TokenizerLimits::MAX;
        tokenizer_limits.buffer_bytes = tokenizer
            .retained_bytes()?
            .checked_add(INFERENCE_TEMPORARY_MEMORY_BOUND)
            .ok_or(InferenceError::ArithmeticOverflow)?
            .min(TokenizerLimits::MAX.buffer_bytes);
        if tokenizer_limits.buffer_bytes < tokenizer.retained_bytes()? {
            return Err(InferenceError::InvalidLimits);
        }
        Ok(tokenizer.encode_with_specials(
            prompt.as_bytes(),
            Boundaries {
                bos: true,
                eos: false,
            },
            tokenizer_limits,
        )?)
    }

    pub fn generate(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        request: GenerationRequest,
    ) -> Result<GenerationResult, InferenceError> {
        let generation_started = Instant::now();
        if request.max_new_tokens > self.limits.generated_tokens {
            return Err(InferenceError::InvalidRequest("maximum_generated_tokens"));
        }
        validate_strategy(request.strategy, self.model.config().vocabulary)?;
        let tokenizer_work_limit_units = u64::try_from(
            TokenizerLimits::MAX
                .encoding_work
                .checked_add(TokenizerLimits::MAX.artifact_bytes)
                .ok_or(InferenceError::ArithmeticOverflow)?,
        )
        .map_err(|_| InferenceError::ArithmeticOverflow)?;
        let pre_tokenization_work = self
            .load_work_units
            .checked_add(tokenizer_work_limit_units)
            .ok_or(InferenceError::ArithmeticOverflow)?;
        if pre_tokenization_work > self.limits.total_work_units {
            return Err(InferenceError::WorkLimit {
                requested: pre_tokenization_work,
                limit: self.limits.total_work_units,
            });
        }
        let prompt_token_ids = self.tokenize_prompt(tokenizer, prompt)?;
        if prompt_token_ids.len() > self.limits.context_tokens {
            return Err(InferenceError::ContextLimit {
                limit: self.limits.context_tokens,
                actual: prompt_token_ids.len(),
            });
        }
        let step_capacity = request
            .max_new_tokens
            .min(self.limits.context_tokens - prompt_token_ids.len());
        for length in prompt_token_ids.len()
            ..prompt_token_ids
                .len()
                .checked_add(step_capacity)
                .ok_or(InferenceError::ArithmeticOverflow)?
        {
            self.model.preflight_forward_tokens(length)?;
        }
        let max_pass_work = u64::try_from(self.model.parameters().limits().max_work())
            .map_err(|_| InferenceError::ArithmeticOverflow)?;
        let admitted_generation_work = u64::try_from(step_capacity)
            .map_err(|_| InferenceError::ArithmeticOverflow)?
            .checked_mul(max_pass_work)
            .ok_or(InferenceError::ArithmeticOverflow)?;
        let admitted_work = pre_tokenization_work
            .checked_add(admitted_generation_work)
            .ok_or(InferenceError::ArithmeticOverflow)?;
        if admitted_work > self.limits.total_work_units {
            return Err(InferenceError::WorkLimit {
                requested: admitted_work,
                limit: self.limits.total_work_units,
            });
        }

        let mut tokens = Vec::new();
        tokens.try_reserve_exact(step_capacity).map_err(|_| {
            InferenceError::Transformer(xynoos_transformer::Error::Autograd(
                AutogradError::AllocationFailed,
            ))
        })?;
        let mut rng = SplitMix64::new(request.seed);
        let mut forward_passes = 0_usize;
        let mut forward_work_units = 0_u64;
        let mut first_token_latency = None;
        let mut finish_reason = FinishReason::MaxTokens;

        while tokens.len() < request.max_new_tokens {
            if prompt_token_ids.len() + tokens.len() >= self.limits.context_tokens {
                finish_reason = FinishReason::ContextLimit;
                break;
            }
            if self.load_elapsed + generation_started.elapsed() >= self.limits.runtime {
                return Err(InferenceError::RuntimeLimit {
                    limit: self.limits.runtime,
                });
            }
            let mut context = Vec::new();
            context
                .try_reserve_exact(prompt_token_ids.len() + tokens.len())
                .map_err(|_| {
                    InferenceError::Transformer(xynoos_transformer::Error::Autograd(
                        AutogradError::AllocationFailed,
                    ))
                })?;
            context.extend_from_slice(&prompt_token_ids);
            context.extend_from_slice(&tokens);
            let output = self.model.forward_tokens(&context)?;
            let work = u64::try_from(output.metrics()?.forward_work)
                .map_err(|_| InferenceError::ArithmeticOverflow)?;
            forward_work_units = forward_work_units
                .checked_add(work)
                .ok_or(InferenceError::ArithmeticOverflow)?;
            let inference_work_bound_units = self
                .load_work_units
                .checked_add(tokenizer_work_limit_units)
                .and_then(|work| work.checked_add(forward_work_units))
                .ok_or(InferenceError::ArithmeticOverflow)?;
            if inference_work_bound_units > self.limits.total_work_units {
                return Err(InferenceError::WorkLimit {
                    requested: inference_work_bound_units,
                    limit: self.limits.total_work_units,
                });
            }
            let logits = output.logits();
            let vocab = self.model.config().vocabulary;
            let start = logits
                .numel()
                .checked_sub(vocab)
                .ok_or(InferenceError::InvalidRequest("empty_logits"))?;
            let next = choose_token(&logits.data()[start..], request.strategy, &mut rng)?;
            let token_finish = append_generated_token(&mut tokens, next, vocab)?;
            forward_passes += 1;
            first_token_latency.get_or_insert_with(|| generation_started.elapsed());
            if let Some(reason) = token_finish {
                finish_reason = reason;
                break;
            }
        }

        if request.max_new_tokens > step_capacity && finish_reason != FinishReason::EndOfSequence {
            finish_reason = FinishReason::ContextLimit;
        }
        let generation_elapsed = generation_started.elapsed();
        if self.load_elapsed + generation_elapsed > self.limits.runtime {
            return Err(InferenceError::RuntimeLimit {
                limit: self.limits.runtime,
            });
        }
        let tokens_per_second = (generation_elapsed.as_secs_f64() > 0.0)
            .then_some(tokens.len() as f64 / generation_elapsed.as_secs_f64());
        let memory_peak = self.model.parameters().peak_accounted_bytes();
        let owned_memory_peak_bytes = memory_peak
            .checked_add(tokenizer.retained_bytes()?)
            .and_then(|bytes| bytes.checked_add(INFERENCE_TEMPORARY_MEMORY_BOUND))
            .ok_or(InferenceError::ArithmeticOverflow)?;
        if owned_memory_peak_bytes > self.limits.owned_memory_bytes {
            return Err(InferenceError::MemoryLimit {
                requested: owned_memory_peak_bytes,
                limit: self.limits.owned_memory_bytes,
            });
        }
        Ok(GenerationResult {
            prompt_token_ids,
            generated_token_ids: tokens,
            finish_reason,
            forward_passes,
            forward_work_units,
            load_work_units: self.load_work_units,
            tokenizer_work_limit_units,
            inference_work_bound_units: self
                .load_work_units
                .checked_add(tokenizer_work_limit_units)
                .and_then(|work| work.checked_add(forward_work_units))
                .ok_or(InferenceError::ArithmeticOverflow)?,
            first_token_latency,
            generation_elapsed,
            tokens_per_second,
            owned_memory_peak_bytes,
            process_vm_hwm_bytes: process_vm_hwm_bytes(),
        })
    }

    /// Score one expected next token for each bounded context using the loaded
    /// checkpoint's native forward path and the same greedy policy as decode.
    /// The admission check reserves the maximum per-pass work before scoring.
    pub fn score_next_tokens(
        &self,
        contexts: &[Vec<u32>],
        expected_token_ids: &[u32],
    ) -> Result<TokenScoringResult, InferenceError> {
        let started = Instant::now();
        if contexts.is_empty()
            || contexts.len() != expected_token_ids.len()
            || contexts.len() > MAX_SCORING_EXAMPLES
        {
            return Err(InferenceError::InvalidRequest("scoring_example_count"));
        }
        let vocabulary = self.model.config().vocabulary;
        let mut context_bytes = 0usize;
        for (example_index, (context, &expected)) in
            contexts.iter().zip(expected_token_ids).enumerate()
        {
            if context.is_empty() {
                return Err(InferenceError::InvalidRequest("empty_scoring_context"));
            }
            if context.len() > self.limits.context_tokens {
                return Err(InferenceError::ContextLimit {
                    limit: self.limits.context_tokens,
                    actual: context.len(),
                });
            }
            if let Some((position, &token)) = context
                .iter()
                .enumerate()
                .find(|(_, token)| **token as usize >= vocabulary)
            {
                return Err(InferenceError::InvalidToken { position, token });
            }
            if expected as usize >= vocabulary {
                return Err(InferenceError::InvalidToken {
                    position: example_index,
                    token: expected,
                });
            }
            self.model.preflight_forward_tokens(context.len())?;
            context_bytes = context_bytes
                .checked_add(
                    context
                        .len()
                        .checked_mul(std::mem::size_of::<u32>())
                        .ok_or(InferenceError::ArithmeticOverflow)?,
                )
                .ok_or(InferenceError::ArithmeticOverflow)?;
        }

        let tokenizer_work_limit_units = u64::try_from(
            TokenizerLimits::MAX
                .encoding_work
                .checked_add(TokenizerLimits::MAX.artifact_bytes)
                .ok_or(InferenceError::ArithmeticOverflow)?,
        )
        .map_err(|_| InferenceError::ArithmeticOverflow)?;
        let max_pass_work = u64::try_from(self.model.parameters().limits().max_work())
            .map_err(|_| InferenceError::ArithmeticOverflow)?;
        let reserved_forward_work = max_pass_work;
        let reserved_total_work = self
            .load_work_units
            .checked_add(tokenizer_work_limit_units)
            .and_then(|work| work.checked_add(reserved_forward_work))
            .ok_or(InferenceError::ArithmeticOverflow)?;
        if reserved_total_work > self.limits.total_work_units {
            return Err(InferenceError::WorkLimit {
                requested: reserved_total_work,
                limit: self.limits.total_work_units,
            });
        }

        let mut examples = Vec::new();
        examples
            .try_reserve_exact(contexts.len())
            .map_err(|_| InferenceError::InvalidRequest("scoring_allocation"))?;
        let mut forward_work_units = 0u64;
        let mut owned_memory_peak_bytes = 0usize;
        for (context, &expected) in contexts.iter().zip(expected_token_ids) {
            if self.load_elapsed + started.elapsed() >= self.limits.runtime {
                return Err(InferenceError::RuntimeLimit {
                    limit: self.limits.runtime,
                });
            }
            let next_pass_admission = self
                .load_work_units
                .checked_add(tokenizer_work_limit_units)
                .and_then(|work| work.checked_add(forward_work_units))
                .and_then(|work| work.checked_add(max_pass_work))
                .ok_or(InferenceError::ArithmeticOverflow)?;
            if next_pass_admission > self.limits.total_work_units {
                return Err(InferenceError::WorkLimit {
                    requested: next_pass_admission,
                    limit: self.limits.total_work_units,
                });
            }
            let output = self.model.forward_tokens(context)?;
            let pass_work = u64::try_from(output.metrics()?.forward_work)
                .map_err(|_| InferenceError::ArithmeticOverflow)?;
            forward_work_units = forward_work_units
                .checked_add(pass_work)
                .ok_or(InferenceError::ArithmeticOverflow)?;
            let inference_work_bound_units = self
                .load_work_units
                .checked_add(tokenizer_work_limit_units)
                .and_then(|work| work.checked_add(forward_work_units))
                .ok_or(InferenceError::ArithmeticOverflow)?;
            if inference_work_bound_units > self.limits.total_work_units {
                return Err(InferenceError::WorkLimit {
                    requested: inference_work_bound_units,
                    limit: self.limits.total_work_units,
                });
            }
            let logits = output.logits();
            let start = logits
                .numel()
                .checked_sub(vocabulary)
                .ok_or(InferenceError::InvalidRequest("empty_scoring_logits"))?;
            let values = &logits.data()[start..];
            let mut rng = SplitMix64::new(0);
            let predicted = choose_token(values, DecodingStrategy::Greedy, &mut rng)?;
            let nll = next_token_nll(values, expected)?;
            examples.push(ScoredNextToken {
                expected_token_id: expected,
                predicted_token_id: predicted,
                negative_log_likelihood: nll,
                context_tokens: context.len(),
                forward_work_units: pass_work,
            });
            drop(output);
            let pass_memory = self
                .model
                .parameters()
                .peak_accounted_bytes()
                .checked_add(INFERENCE_TEMPORARY_MEMORY_BOUND)
                .and_then(|bytes| bytes.checked_add(self.tokenizer_retained_bytes))
                .and_then(|bytes| bytes.checked_add(context_bytes))
                .and_then(|bytes| {
                    examples
                        .capacity()
                        .checked_mul(std::mem::size_of::<ScoredNextToken>())
                        .and_then(|result_bytes| bytes.checked_add(result_bytes))
                })
                .ok_or(InferenceError::ArithmeticOverflow)?;
            owned_memory_peak_bytes = owned_memory_peak_bytes.max(pass_memory);
            if owned_memory_peak_bytes > self.limits.owned_memory_bytes {
                return Err(InferenceError::MemoryLimit {
                    requested: owned_memory_peak_bytes,
                    limit: self.limits.owned_memory_bytes,
                });
            }
        }
        let elapsed = started.elapsed();
        if self.load_elapsed + elapsed > self.limits.runtime {
            return Err(InferenceError::RuntimeLimit {
                limit: self.limits.runtime,
            });
        }
        Ok(TokenScoringResult {
            examples,
            load_work_units: self.load_work_units,
            tokenizer_work_limit_units,
            forward_work_units,
            inference_work_bound_units: self
                .load_work_units
                .checked_add(tokenizer_work_limit_units)
                .and_then(|work| work.checked_add(forward_work_units))
                .ok_or(InferenceError::ArithmeticOverflow)?,
            owned_memory_peak_bytes,
            process_vm_hwm_bytes: process_vm_hwm_bytes(),
            elapsed,
        })
    }

    fn validate_tokenizer(&self, tokenizer: &Tokenizer) -> Result<(), InferenceError> {
        let artifact = TokenizerArtifact::serialize(tokenizer, TokenizerLimits::MAX)?;
        let actual: [u8; 32] = Sha256::digest(&artifact).into();
        if actual != self.tokenizer_sha256 {
            return Err(InferenceError::InvalidRequest(
                "tokenizer_identity_mismatch",
            ));
        }
        Ok(())
    }
}

fn checkpoint_file_size(root: &Path) -> Result<u64, InferenceError> {
    let path = root.join("checkpoint.xyckpt");
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| InferenceError::Checkpoint(TrainingError::Io(error.kind())))?;
    if !metadata.is_file()
        || metadata.file_type().is_symlink()
        || metadata.len() == 0
        || metadata.len() > 16 * 1024 * 1024
    {
        return Err(InferenceError::Checkpoint(TrainingError::Checkpoint(
            "invalid_file_size_or_type",
        )));
    }
    Ok(metadata.len())
}

fn parameter_identity_sha256(values: &[Vec<f32>]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for tensor in values {
        for value in tensor {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    hash.finalize().into()
}

fn validate_strategy(strategy: DecodingStrategy, vocabulary: usize) -> Result<(), InferenceError> {
    match strategy {
        DecodingStrategy::Greedy => Ok(()),
        DecodingStrategy::Sample { temperature, top_k }
            if temperature.is_finite() && temperature > 0.0 && top_k <= vocabulary =>
        {
            Ok(())
        }
        DecodingStrategy::Sample { .. } => {
            Err(InferenceError::InvalidRequest("sampling_configuration"))
        }
    }
}

fn choose_token(
    logits: &[f32],
    strategy: DecodingStrategy,
    rng: &mut SplitMix64,
) -> Result<u32, InferenceError> {
    if logits.is_empty() {
        return Err(InferenceError::InvalidRequest("empty_logits"));
    }
    for (token, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(InferenceError::NonFiniteLogit { token });
        }
    }
    match strategy {
        DecodingStrategy::Greedy => {
            let mut best = None;
            for (index, value) in logits.iter().enumerate() {
                if is_forbidden_generation_token(index as u32) {
                    continue;
                }
                if best.is_none_or(|previous| *value > logits[previous]) {
                    best = Some(index);
                }
            }
            best.map(|token| token as u32)
                .ok_or(InferenceError::InvalidRequest("no_sampleable_tokens"))
        }
        DecodingStrategy::Sample { temperature, top_k } => {
            let temperature = f64::from(temperature);
            let mut candidates: Vec<(usize, f64)> = logits
                .iter()
                .enumerate()
                .filter(|(token, _)| !is_forbidden_generation_token(*token as u32))
                .map(|(token, logit)| (token, f64::from(*logit) / temperature))
                .collect();
            if candidates.is_empty() {
                return Err(InferenceError::InvalidRequest("no_sampleable_tokens"));
            }
            candidates.sort_unstable_by(|left, right| {
                right
                    .1
                    .total_cmp(&left.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            if top_k != 0 {
                candidates.truncate(top_k);
            }
            let maximum = candidates[0].1;
            let mut total = 0.0_f64;
            let mut weights = Vec::new();
            weights
                .try_reserve_exact(candidates.len())
                .map_err(|_| InferenceError::InvalidRequest("sampling_allocation"))?;
            for (_, logit) in &candidates {
                let weight = (*logit - maximum).exp();
                if !weight.is_finite() || weight < 0.0 {
                    return Err(InferenceError::InvalidProbabilityMass);
                }
                total += weight;
                weights.push(weight);
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(InferenceError::InvalidProbabilityMass);
            }
            let draw = rng.uniform() * total;
            let mut cumulative = 0.0_f64;
            for (index, weight) in weights.iter().enumerate() {
                cumulative += *weight;
                if draw < cumulative {
                    return Ok(candidates[index].0 as u32);
                }
            }
            Ok(candidates.last().expect("nonempty logits").0 as u32)
        }
    }
}

fn is_forbidden_generation_token(token: u32) -> bool {
    token == SpecialToken::Bos.id()
        || token == SpecialToken::Pad.id()
        || token == SpecialToken::DocSep.id()
}

fn next_token_nll(logits: &[f32], expected: u32) -> Result<f64, InferenceError> {
    if logits.is_empty() {
        return Err(InferenceError::InvalidRequest("empty_logits"));
    }
    let expected = usize::try_from(expected)
        .ok()
        .filter(|&index| index < logits.len())
        .ok_or(InferenceError::InvalidRequest(
            "expected_token_out_of_range",
        ))?;
    for (token, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(InferenceError::NonFiniteLogit { token });
        }
    }
    let maximum = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let partition = logits
        .iter()
        .map(|value| (f64::from(*value) - maximum).exp())
        .sum::<f64>();
    if !partition.is_finite() || partition <= 0.0 {
        return Err(InferenceError::InvalidProbabilityMass);
    }
    let nll = (maximum - f64::from(logits[expected])) + partition.ln();
    if !nll.is_finite() || nll < 0.0 {
        return Err(InferenceError::InvalidProbabilityMass);
    }
    Ok(nll)
}

fn append_generated_token(
    generated: &mut Vec<u32>,
    token: u32,
    vocabulary: usize,
) -> Result<Option<FinishReason>, InferenceError> {
    if token >= vocabulary as u32
        || token == SpecialToken::Bos.id()
        || token == SpecialToken::Pad.id()
        || token == SpecialToken::DocSep.id()
    {
        return Err(InferenceError::InvalidToken {
            position: generated.len(),
            token,
        });
    }
    generated.push(token);
    Ok((token == SpecialToken::Eos.id()).then_some(FinishReason::EndOfSequence))
}

#[derive(Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^= value >> 31;
        ((value >> 11) as f64 + 0.5).min(9_007_199_254_740_991.) / 9_007_199_254_740_992.
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, os::unix::fs::PermissionsExt, path::PathBuf, sync::atomic::AtomicU64};

    use xynoos_autograd::{AdamW, AdamWConfig, ResourceLimits};
    use xynoos_tokenizer::{TokenizerArtifact, TokenizerLimits};

    use super::*;
    use crate::{
        CheckpointCounters, CheckpointSnapshot, LinearWarmupDecay, RunLimits, TrainingMemoryPlan,
    };

    const SOURCE: &str = "26777fa95383600c003ff094216d3d1c310b051c";

    fn root() -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "xyinfer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    fn tokenizer() -> Tokenizer {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../xynoos-data/tests/fixtures/task004.json"
        ))
        .unwrap();
        TokenizerArtifact::read(
            fixture["artifact"].as_str().unwrap().as_bytes(),
            TokenizerLimits::MAX,
        )
        .unwrap()
    }

    fn config() -> TrainingConfig {
        let limits = RunLimits::new(
            1,
            2,
            10_000,
            10_000,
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
            LinearWarmupDecay::new(2, 0, 1e-4, 1e-5).unwrap(),
            limits,
            TrainingMemoryPlan::candidate(4 * 1024 * 1024, ResourceLimits::MAX_BYTES).unwrap(),
            ResourceLimits::default(),
            Some(1.0),
            107,
        )
        .unwrap()
    }

    fn identity(tokenizer: &Tokenizer) -> RunIdentity {
        let bytes = TokenizerArtifact::serialize(tokenizer, TokenizerLimits::MAX).unwrap();
        RunIdentity::new(
            SOURCE.to_owned(),
            true,
            "synthetic-inference-control".to_owned(),
            [0x10; 32],
            [0x11; 32],
            [0x12; 32],
            [0x13; 32],
            "synthetic-software-control-v1".to_owned(),
            tokenizer.algorithm().to_owned(),
            Sha256::digest(bytes).into(),
            292,
            [0x14; 32],
            [0x15; 32],
        )
    }

    fn limits(max_work: u64) -> InferenceLimits {
        InferenceLimits::new(
            MAX_INFERENCE_CONTEXT,
            128,
            max_work,
            64 * 1024 * 1024,
            Duration::from_secs(30),
        )
        .unwrap()
    }

    #[test]
    fn next_token_nll_is_stable_under_large_common_offsets() {
        let equal_logits = vec![1.0e20_f32; 292];
        let expected = (292.0_f64).ln();
        assert!((next_token_nll(&equal_logits, 7).unwrap() - expected).abs() < 1e-12);

        let logits = [-2.0_f32, 0.0, 3.0, 1.0];
        let shifted = [1022.0_f32, 1024.0, 1027.0, 1025.0];
        let baseline = next_token_nll(&logits, 1).unwrap();
        let offset = next_token_nll(&shifted, 1).unwrap();
        assert!((baseline - offset).abs() < 1e-12);
    }

    #[test]
    fn synthetic_checkpoint_loads_own_weights_and_generates_repeatably() {
        let tokenizer = tokenizer();
        let config = config();
        let identity = identity(&tokenizer);
        let model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            &tokenizer,
            107,
            ResourceLimits::default(),
        )
        .unwrap();
        let optimizer = AdamW::new(model.parameters(), config.optimizer()).unwrap();
        let values: Vec<Vec<f32>> = model
            .inventory()
            .map(|(_, id)| model.parameters().value(id).unwrap().data().to_vec())
            .collect();
        let expected_parameter_digest = parameter_identity_sha256(&values);
        let snapshot = CheckpointSnapshot::new(
            &identity,
            config,
            &model,
            &optimizer,
            CheckpointCounters::default(),
            xynoos_data::Tail::Drop,
        )
        .unwrap();
        let root = root();
        CheckpointCodec::write_atomic(&root, &snapshot).unwrap();

        let insufficient_memory = InferenceLimits::new(
            MAX_INFERENCE_CONTEXT,
            4,
            8_000_000_000,
            16 * 1024 * 1024,
            Duration::from_secs(30),
        )
        .unwrap();
        assert!(matches!(
            NativeInferenceModel::load_checkpoint(
                &root,
                &identity,
                config,
                &tokenizer,
                insufficient_memory,
            ),
            Err(InferenceError::MemoryLimit { .. })
        ));

        let loaded = NativeInferenceModel::load_checkpoint(
            &root,
            &identity,
            config,
            &tokenizer,
            limits(8_000_000_000),
        )
        .unwrap();
        assert_eq!(loaded.checkpoint_optimizer_step(), 0);
        assert_eq!(loaded.parameter_sha256(), expected_parameter_digest);
        assert_eq!(
            loaded.checkpoint_bytes(),
            root.join("checkpoint.xyckpt").metadata().unwrap().len()
        );
        let request = GenerationRequest::new(3, 17, DecodingStrategy::Greedy).unwrap();
        let first = loaded
            .generate(&tokenizer, "small control", request)
            .unwrap();
        let second = loaded
            .generate(&tokenizer, "small control", request)
            .unwrap();
        assert_eq!(first.generated_token_ids, second.generated_token_ids);
        assert_eq!(first.prompt_token_ids, second.prompt_token_ids);
        assert_eq!(first.finish_reason, FinishReason::MaxTokens);
        assert_eq!(first.forward_passes, 3);
        assert_eq!(first.forward_work_units, second.forward_work_units);
        let scoring_context = loaded.tokenize_prompt(&tokenizer, "small control").unwrap();
        let reference_forward = loaded.model.forward_tokens(&scoring_context).unwrap();
        let reference_logits = reference_forward.logits();
        let start = reference_logits.numel() - Config::RESEARCH_CANDIDATE.vocabulary;
        let mut rng = SplitMix64::new(0);
        let reference_prediction = choose_token(
            &reference_logits.data()[start..],
            DecodingStrategy::Greedy,
            &mut rng,
        )
        .unwrap();
        let expected_token_id = b'a' as u32;
        let values = &reference_logits.data()[start..];
        let maximum = values
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let reference_nll = maximum
            + values
                .iter()
                .map(|value| (f64::from(*value) - maximum).exp())
                .sum::<f64>()
                .ln()
            - f64::from(values[expected_token_id as usize]);
        drop(reference_forward);
        let scoring = loaded
            .score_next_tokens(std::slice::from_ref(&scoring_context), &[expected_token_id])
            .unwrap();
        assert_eq!(scoring.examples.len(), 1);
        assert_eq!(scoring.examples[0].expected_token_id, expected_token_id);
        assert_eq!(scoring.examples[0].predicted_token_id, reference_prediction);
        assert!((scoring.examples[0].negative_log_likelihood - reference_nll).abs() < 1e-12);
        assert_eq!(
            scoring.forward_work_units,
            scoring.examples[0].forward_work_units
        );
        assert_eq!(
            scoring.inference_work_bound_units,
            scoring.load_work_units
                + scoring.tokenizer_work_limit_units
                + scoring.forward_work_units
        );
        assert!(scoring.owned_memory_peak_bytes <= loaded.limits().owned_memory_bytes());
        assert!(scoring.process_vm_hwm_bytes.is_some());
        assert_eq!(
            first.inference_work_bound_units,
            first.load_work_units + first.tokenizer_work_limit_units + first.forward_work_units
        );
        assert!(first.owned_memory_peak_bytes <= loaded.limits().owned_memory_bytes());
        assert!(first.process_vm_hwm_bytes.is_some());
        let low_work_limits = InferenceLimits::new(
            MAX_INFERENCE_CONTEXT,
            1,
            100_000_000,
            64 * 1024 * 1024,
            Duration::from_secs(30),
        )
        .unwrap();
        let low_work_model = NativeInferenceModel::load_checkpoint(
            &root,
            &identity,
            config,
            &tokenizer,
            low_work_limits,
        )
        .unwrap();
        assert!(matches!(
            low_work_model.generate(
                &tokenizer,
                "small control",
                GenerationRequest::new(1, 17, DecodingStrategy::Greedy).unwrap(),
            ),
            Err(InferenceError::WorkLimit {
                limit: 100_000_000,
                ..
            })
        ));
        assert!(matches!(
            low_work_model.score_next_tokens(&[scoring_context], &[expected_token_id]),
            Err(InferenceError::WorkLimit {
                limit: 100_000_000,
                ..
            })
        ));
        let too_long = "ÿ".repeat(24);
        assert!(matches!(
            loaded.generate(
                &tokenizer,
                &too_long,
                GenerationRequest::new(1, 17, DecodingStrategy::Greedy).unwrap()
            ),
            Err(InferenceError::ContextLimit {
                limit: MAX_INFERENCE_CONTEXT,
                ..
            })
        ));
        let mut corrupted = fs::read(root.join("checkpoint.xyckpt")).unwrap();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 1;
        fs::write(root.join("checkpoint.xyckpt"), corrupted).unwrap();
        assert!(matches!(
            NativeInferenceModel::load_checkpoint(
                &root,
                &identity,
                config,
                &tokenizer,
                limits(8_000_000_000),
            ),
            Err(InferenceError::Checkpoint(_))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inference_context_work_ceiling_boundary_is_admitted() {
        let tokenizer = tokenizer();
        let config = config();
        let identity = identity(&tokenizer);
        let model = Transformer::new(
            Config::RESEARCH_CANDIDATE,
            &tokenizer,
            107,
            ResourceLimits::default(),
        )
        .unwrap();
        let optimizer = AdamW::new(model.parameters(), config.optimizer()).unwrap();
        let snapshot = CheckpointSnapshot::new(
            &identity,
            config,
            &model,
            &optimizer,
            CheckpointCounters::default(),
            xynoos_data::Tail::Drop,
        )
        .unwrap();
        let root = root();
        CheckpointCodec::write_atomic(&root, &snapshot).unwrap();
        let loaded = NativeInferenceModel::load_checkpoint(
            &root,
            &identity,
            config,
            &tokenizer,
            limits(8_000_000_000),
        )
        .unwrap();
        let maximum_admitted_prefix = vec![SpecialToken::Bos.id(); MAX_INFERENCE_CONTEXT - 1];
        let boundary = loaded
            .model
            .forward_tokens(&maximum_admitted_prefix)
            .unwrap();
        assert!(boundary.metrics().unwrap().forward_work <= 100_000_000);
        drop(boundary);
        assert!(matches!(
            loaded
                .model
                .forward_tokens(&[SpecialToken::Bos.id(); MAX_INFERENCE_CONTEXT]),
            Err(xynoos_transformer::Error::Autograd(
                AutogradError::WorkLimit { .. }
            ))
        ));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn native_generation_stops_when_checkpoint_weights_select_eos() {
        let tokenizer = tokenizer();
        let config = config();
        let identity = identity(&tokenizer);
        let model = Transformer::from_coordinates(
            Config::RESEARCH_CANDIDATE,
            &tokenizer,
            ResourceLimits::default(),
            |spec, index| match spec.to_string().as_str() {
                "embedding" => {
                    let token = index / Config::RESEARCH_CANDIDATE.width;
                    let channel = index % Config::RESEARCH_CANDIDATE.width;
                    if channel != 0 {
                        0.0
                    } else if token == SpecialToken::Eos.id() as usize {
                        10.0
                    } else if token <= SpecialToken::Bos.id() as usize {
                        1.0
                    } else {
                        0.0
                    }
                }
                "final_gain" => 1.0,
                _ => 0.0,
            },
        )
        .unwrap();
        let optimizer = AdamW::new(model.parameters(), config.optimizer()).unwrap();
        let snapshot = CheckpointSnapshot::new(
            &identity,
            config,
            &model,
            &optimizer,
            CheckpointCounters::default(),
            xynoos_data::Tail::Drop,
        )
        .unwrap();
        let root = root();
        CheckpointCodec::write_atomic(&root, &snapshot).unwrap();
        let loaded = NativeInferenceModel::load_checkpoint(
            &root,
            &identity,
            config,
            &tokenizer,
            limits(8_000_000_000),
        )
        .unwrap();
        let result = loaded
            .generate(
                &tokenizer,
                "",
                GenerationRequest::new(3, 1, DecodingStrategy::Greedy).unwrap(),
            )
            .unwrap();
        assert_eq!(result.generated_token_ids, [SpecialToken::Eos.id()]);
        assert_eq!(result.finish_reason, FinishReason::EndOfSequence);
        assert_eq!(result.forward_passes, 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sampling_fixtures_and_invalid_generation_inputs_are_stable() {
        let strategy = DecodingStrategy::Sample {
            temperature: 1.0,
            top_k: 2,
        };
        let mut first_rng = SplitMix64::new(42);
        let mut second_rng = SplitMix64::new(42);
        let logits = [1.0, 2.0, 3.0];
        assert_eq!(
            choose_token(&logits, strategy, &mut first_rng).unwrap(),
            1,
            "stdlib oracle: seed 42 gives u=0.74156487877182342, above top-token mass 0.7310585786300049, selecting token 1"
        );
        assert_eq!(choose_token(&logits, strategy, &mut second_rng).unwrap(), 1);
        let mut greedy_rng = SplitMix64::new(0);
        assert_eq!(
            choose_token(&[5.0, 5.0, -2.0], DecodingStrategy::Greedy, &mut greedy_rng).unwrap(),
            0
        );
        let mut reserved_logits = vec![-20.0_f32; 292];
        reserved_logits[SpecialToken::Bos.id() as usize] = 100.0;
        reserved_logits[SpecialToken::Pad.id() as usize] = 99.0;
        reserved_logits[SpecialToken::DocSep.id() as usize] = 98.0;
        reserved_logits[SpecialToken::Eos.id() as usize] = 4.0;
        reserved_logits[7] = 3.0;
        assert_eq!(
            choose_token(&reserved_logits, DecodingStrategy::Greedy, &mut greedy_rng).unwrap(),
            SpecialToken::Eos.id(),
            "EOS remains eligible while BOS, PAD, and DOC_SEP are masked"
        );
        assert_eq!(
            choose_token(
                &reserved_logits,
                DecodingStrategy::Sample {
                    temperature: 1.0,
                    top_k: 1,
                },
                &mut greedy_rng,
            )
            .unwrap(),
            SpecialToken::Eos.id(),
            "top-k is selected after invalid tokens are excluded"
        );
        assert!(matches!(
            choose_token(
                &[0.0, f32::INFINITY],
                DecodingStrategy::Greedy,
                &mut greedy_rng
            ),
            Err(InferenceError::NonFiniteLogit { token: 1 })
        ));
        assert_eq!(
            GenerationRequest::new(
                1,
                1,
                DecodingStrategy::Sample {
                    temperature: f32::NAN,
                    top_k: 1,
                }
            ),
            Err(InferenceError::InvalidRequest("sampling_configuration"))
        );
        assert_eq!(
            GenerationRequest::new(
                1,
                1,
                DecodingStrategy::Sample {
                    temperature: 1.0,
                    top_k: 293,
                }
            ),
            Err(InferenceError::InvalidRequest("sampling_configuration"))
        );
        assert_eq!(
            InferenceLimits::new(129, 1, 100, 1024, Duration::from_secs(1)),
            Err(InferenceError::InvalidLimits)
        );
        assert_eq!(
            InferenceLimits::new(49, 1, 100, 1024, Duration::from_secs(1)),
            Err(InferenceError::InvalidLimits)
        );

        let mut generated = Vec::new();
        assert_eq!(
            append_generated_token(&mut generated, SpecialToken::Eos.id(), 292).unwrap(),
            Some(FinishReason::EndOfSequence)
        );
        assert_eq!(generated, [SpecialToken::Eos.id()]);
        assert!(matches!(
            append_generated_token(&mut Vec::new(), SpecialToken::Pad.id(), 292),
            Err(InferenceError::InvalidToken { .. })
        ));
    }
}
