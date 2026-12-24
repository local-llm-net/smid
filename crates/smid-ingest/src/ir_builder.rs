//! Build Smid IR for decoder-only transformer checkpoints.

use smid_ir::{
    ir::{IrModule, Node, NodeId},
    ops::{
        Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, Gather, LastDimSlice,
        LinearRopeScaling, Llama3RopeScaling, LongRopeScaling, MatMul, Norm, Op, Reduce, ReduceOp,
        RopeScaling, RotaryPositionEmbedding,
    },
    TensorId,
};

use crate::checkpoint::TensorMeta;

/// Detected model architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// Llama-family (Llama, Llama 2, Llama 3, CodeLlama).
    Llama,
    /// Dense Mistral-family (Mistral 7B).
    Mistral,
    /// Dense Qwen-family (Qwen 2, Qwen 2.5, Qwen 3).
    Qwen,
    /// Phi-family (Phi 3).
    Phi,
    /// Gemma-family (Gemma 1, Gemma 2, and text-only Gemma 3).
    Gemma,
    /// DeepSeek dense path (MoE is out of scope).
    DeepSeek,
}

/// Unified model configuration.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Decoder architecture family.
    pub architecture: Architecture,
    /// Number of tokenizer vocabulary entries.
    pub vocab_size: u32,
    /// Width of the model residual stream.
    pub hidden_size: u32,
    /// Number of decoder transformer layers.
    pub num_layers: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Number of key/value attention heads.
    pub num_kv_heads: u32,
    /// Width of each attention head. This is explicit because Gemma 2's
    /// `head_dim` is not `hidden_size / num_heads`.
    pub head_dim: u32,
    /// Width of the gated MLP projection.
    pub intermediate_size: u32,
    /// Maximum sequence length declared by the checkpoint.
    pub max_position_embeddings: u32,
    /// Epsilon used by RMS normalization.
    pub rms_norm_eps: f32,
    /// Mistral: sliding window attention size (0 = full attention).
    pub sliding_window: u32,
    /// Gemma: every Nth layer is full attention; zero disables the policy.
    pub full_attention_interval: u32,
    /// Scale applied to Q·K attention scores before softmax.
    pub attention_score_scale: f32,
    /// Optional tanh cap applied to scaled attention logits (`0` = disabled).
    pub attention_score_softcap: f32,
    /// Optional tanh cap applied to final vocabulary logits (`0` = disabled).
    pub final_logit_softcap: f32,
    /// Whether Q/K/V linear projections include learned bias vectors.
    pub attention_bias: bool,
    /// Whether Q and K projections are RMS-normalized independently per
    /// attention head before RoPE (dense Qwen 3 and Gemma 3 text).
    pub attention_qk_norm: bool,
    /// Qwen: RoPE theta base.
    pub rope_theta: f32,
    /// Optional checkpoint-defined RoPE frequency scaling.
    pub rope_scaling: RopeScaling,
    /// Optional RoPE theta used on full-attention layers.
    pub full_attention_rope_theta: Option<f32>,
    /// RoPE scaling used on full-attention layers.
    pub full_attention_rope_scaling: RopeScaling,
    /// When true, the LM head shares weights with the token embedding
    /// table (Llama-3 doesn't, SmolLM2/Phi/Gemma do). At weight-load
    /// time the IR builder rewrites the LM-head MatMul to point at
    /// `model.embed_tokens.weight` rather than the absent
    /// `lm_head.weight`.
    pub tie_word_embeddings: bool,
}

/// Failure to resolve a checkpoint into a supported executable model layout.
#[derive(Debug, thiserror::Error)]
pub enum ModelConfigError {
    /// A required tensor or dimension could not be inferred.
    #[error("unable to infer required model field `{field}` from checkpoint metadata")]
    MissingField {
        /// Name of the field that could not be resolved.
        field: &'static str,
    },
    /// The checkpoint declares a model family without an executable lowering.
    #[error(
        "unsupported model_type `{model_type}`: no verified executable lowering exists; \
         refusing to compile it as Llama"
    )]
    UnsupportedModelType {
        /// Raw Hugging Face `model_type` value.
        model_type: String,
    },
    /// A config file exists but does not declare its architecture.
    #[error(
        "config.json is missing string field `model_type`; refusing to guess an executable architecture"
    )]
    MissingModelType,
    /// The lowering references a checkpoint tensor that is absent.
    #[error("checkpoint is missing required tensor `{name}` for the selected architecture")]
    MissingTensor {
        /// Exact checkpoint tensor name required by the lowering.
        name: String,
    },
    /// The checkpoint contains a feature the selected lowering cannot execute.
    #[error("unsupported checkpoint feature `{feature}` in tensor `{tensor}`")]
    UnsupportedFeature {
        /// Capability that requires a different lowering.
        feature: &'static str,
        /// Tensor that proves the capability is present.
        tensor: String,
    },
    /// A required tensor exists but has an incompatible element count.
    #[error("tensor `{name}` has {found} elements, expected {expected}")]
    TensorSize {
        /// Exact checkpoint tensor name.
        name: String,
        /// Required element count.
        expected: u64,
        /// Observed element count.
        found: u64,
    },
    /// A recognized architecture requests an unimplemented config feature.
    #[error("unsupported model configuration `{feature}`")]
    UnsupportedConfig {
        /// Config capability requiring additional executable semantics.
        feature: String,
    },
}

fn parse_rope_scaling(
    architecture: Architecture,
    config_json: Option<&serde_json::Value>,
    head_dim: u32,
    max_position_embeddings: u32,
    rope_theta: f32,
) -> Result<RopeScaling, ModelConfigError> {
    let Some(value) = config_json.and_then(|config| config.get("rope_scaling")) else {
        return Ok(RopeScaling::None);
    };
    if value.is_null() {
        return Ok(RopeScaling::None);
    }
    let object = value
        .as_object()
        .ok_or_else(|| ModelConfigError::UnsupportedConfig {
            feature: "Phi RoPE scaling must be an object".into(),
        })?;
    let rope_type = object
        .get("rope_type")
        .or_else(|| object.get("type"))
        .and_then(|value| value.as_str())
        .ok_or_else(|| ModelConfigError::UnsupportedConfig {
            feature: "Phi RoPE scaling is missing string field `rope_type` or `type`".into(),
        })?;
    if object
        .get("rope_type")
        .and_then(|value| value.as_str())
        .zip(object.get("type").and_then(|value| value.as_str()))
        .is_some_and(|(modern, legacy)| modern != legacy)
    {
        return Err(ModelConfigError::UnsupportedConfig {
            feature: "Phi RoPE scaling has conflicting `rope_type` and `type` values".into(),
        });
    }
    if architecture == Architecture::Gemma && rope_type == "linear" {
        let factor = object
            .get("factor")
            .and_then(|value| value.as_f64())
            .filter(|value| value.is_finite() && *value >= 1.0)
            .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                feature: "linear RoPE requires finite numeric `factor` of at least one".into(),
            })? as f32;
        return Ok(RopeScaling::Linear(LinearRopeScaling { factor }));
    }
    if architecture == Architecture::Llama && rope_type == "llama3" {
        let number = |name: &'static str| -> Result<f64, ModelConfigError> {
            object
                .get(name)
                .and_then(|value| value.as_f64())
                .filter(|value| value.is_finite())
                .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                    feature: format!("Llama3 RoPE requires finite numeric field `{name}`"),
                })
        };
        let factor = number("factor")?;
        let low_freq_factor = number("low_freq_factor")?;
        let high_freq_factor = number("high_freq_factor")?;
        let original_max_position_embeddings = config_json
            .and_then(|config| config.get("original_max_position_embeddings"))
            .or_else(|| object.get("original_max_position_embeddings"))
            .and_then(|value| value.as_u64())
            .and_then(|value| u32::try_from(value).ok())
            .filter(|&value| value > 1)
            .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                feature: "Llama3 RoPE requires original_max_position_embeddings greater than one"
                    .into(),
            })?;
        if factor < 1.0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "Llama3 RoPE `factor` must be at least one".into(),
            });
        }
        if low_freq_factor <= 0.0 || high_freq_factor <= low_freq_factor {
            return Err(ModelConfigError::UnsupportedConfig {
                feature:
                    "Llama3 RoPE requires high_freq_factor greater than positive low_freq_factor"
                        .into(),
            });
        }
        if original_max_position_embeddings >= max_position_embeddings {
            return Err(ModelConfigError::UnsupportedConfig {
                feature:
                    "Llama3 RoPE original context length must be below max_position_embeddings"
                        .into(),
            });
        }
        if head_dim % 2 != 0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "Llama3 RoPE requires an even head_dim".into(),
            });
        }

        let old_context = original_max_position_embeddings as f64;
        let low_freq_wavelength = old_context / low_freq_factor;
        let high_freq_wavelength = old_context / high_freq_factor;
        let factors = (0..head_dim / 2)
            .map(|pair| {
                let base_frequency =
                    1.0 / (rope_theta as f64).powf(2.0 * pair as f64 / head_dim as f64);
                let wavelength = std::f64::consts::TAU / base_frequency;
                let divisor = if wavelength < high_freq_wavelength {
                    1.0
                } else if wavelength > low_freq_wavelength {
                    factor
                } else {
                    let smooth = (old_context / wavelength - low_freq_factor)
                        / (high_freq_factor - low_freq_factor);
                    1.0 / ((1.0 - smooth) / factor + smooth)
                };
                divisor as f32
            })
            .collect();
        return Ok(RopeScaling::Llama3(Llama3RopeScaling { factors }));
    }

    if architecture != Architecture::Phi || rope_type != "longrope" {
        return Err(ModelConfigError::UnsupportedConfig {
            feature: format!("{architecture:?} RoPE scaling type `{rope_type}`"),
        });
    }
    if head_dim % 2 != 0 {
        return Err(ModelConfigError::UnsupportedConfig {
            feature: "Phi LongRoPE requires an even head_dim".into(),
        });
    }

    let original_max_position_embeddings = config_json
        .and_then(|config| config.get("original_max_position_embeddings"))
        .or_else(|| object.get("original_max_position_embeddings"))
        .and_then(|value| value.as_u64())
        .and_then(|value| u32::try_from(value).ok())
        .filter(|&value| value > 1)
        .ok_or_else(|| ModelConfigError::UnsupportedConfig {
            feature: "Phi LongRoPE requires original_max_position_embeddings greater than one"
                .into(),
        })?;

    let factor_count = (head_dim / 2) as usize;
    let parse_factors = |name: &'static str| -> Result<Vec<f32>, ModelConfigError> {
        let factors = object
            .get(name)
            .and_then(|value| value.as_array())
            .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                feature: format!("Phi LongRoPE requires array field `{name}`"),
            })?;
        if factors.len() != factor_count {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: format!(
                    "Phi LongRoPE `{name}` has {} entries; expected {factor_count}",
                    factors.len()
                ),
            });
        }
        factors
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let factor = value.as_f64().map(|value| value as f32).ok_or_else(|| {
                    ModelConfigError::UnsupportedConfig {
                        feature: format!("Phi LongRoPE `{name}[{index}]` must be numeric"),
                    }
                })?;
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(ModelConfigError::UnsupportedConfig {
                        feature: format!(
                            "Phi LongRoPE `{name}[{index}]` must be finite and greater than zero"
                        ),
                    });
                }
                Ok(factor)
            })
            .collect()
    };
    let short_factors = parse_factors("short_factor")?;
    let long_factors = parse_factors("long_factor")?;

    let extension_factor = match object.get("factor") {
        Some(value) => value.as_f64().map(|value| value as f32).ok_or_else(|| {
            ModelConfigError::UnsupportedConfig {
                feature: "Phi LongRoPE `factor` must be numeric".into(),
            }
        })?,
        None => max_position_embeddings as f32 / original_max_position_embeddings as f32,
    };
    if !extension_factor.is_finite() || extension_factor <= 0.0 {
        return Err(ModelConfigError::UnsupportedConfig {
            feature: "Phi LongRoPE `factor` must be finite and greater than zero".into(),
        });
    }
    let attention_factor = if let Some(value) = object.get("attention_factor") {
        value
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                feature: "Phi LongRoPE `attention_factor` must be finite and greater than zero"
                    .into(),
            })?
    } else if extension_factor <= 1.0 {
        1.0
    } else {
        (1.0 + extension_factor.ln() / (original_max_position_embeddings as f32).ln()).sqrt()
    };

    Ok(RopeScaling::LongRope(LongRopeScaling {
        original_max_position_embeddings,
        short_factors,
        long_factors,
        attention_factor,
    }))
}

fn parse_gemma_rope_entry(
    value: &serde_json::Value,
    label: &str,
) -> Result<(f32, RopeScaling), ModelConfigError> {
    let object = value
        .as_object()
        .ok_or_else(|| ModelConfigError::UnsupportedConfig {
            feature: format!("Gemma `{label}` rope_parameters must be an object"),
        })?;
    let theta = object
        .get("rope_theta")
        .and_then(|value| value.as_f64())
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| ModelConfigError::UnsupportedConfig {
            feature: format!("Gemma `{label}` RoPE requires positive finite `rope_theta`"),
        })?;
    let rope_type = object
        .get("rope_type")
        .and_then(|value| value.as_str())
        .unwrap_or("default");
    let scaling = match rope_type {
        "default" => RopeScaling::None,
        "linear" if label == "full_attention" => {
            let factor = object
                .get("factor")
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .filter(|value| value.is_finite() && *value >= 1.0)
                .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                    feature: "Gemma full-attention linear RoPE requires factor of at least one"
                        .into(),
                })?;
            RopeScaling::Linear(LinearRopeScaling { factor })
        }
        other => {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: format!("Gemma `{label}` RoPE type `{other}`"),
            });
        }
    };
    Ok((theta, scaling))
}

impl ModelConfig {
    /// Infer config from checkpoint metadata and optional config.json.
    pub fn from_meta(
        metas: &[TensorMeta],
        config_json: Option<&serde_json::Value>,
    ) -> Result<Self, ModelConfigError> {
        // Resolve an explicitly declared family before inspecting tensors.
        // Unknown and MoE families must never silently become Llama-shaped IR.
        let model_type = config_json
            .and_then(|config| config.get("model_type"))
            .and_then(|value| value.as_str());
        let is_gemma1 = model_type == Some("gemma");
        let is_gemma2 = model_type == Some("gemma2");
        let is_gemma3 = model_type == Some("gemma3_text");
        let attention_qk_norm = model_type == Some("qwen3") || is_gemma3;
        let architecture = match model_type {
            Some("mistral") => Architecture::Mistral,
            Some("qwen2" | "qwen2_5" | "qwen3") => Architecture::Qwen,
            Some("llama") => Architecture::Llama,
            Some("phi3") => Architecture::Phi,
            Some("gemma" | "gemma2" | "gemma3_text") => Architecture::Gemma,
            Some("deepseek") => Architecture::DeepSeek,
            Some(model_type) => {
                return Err(ModelConfigError::UnsupportedModelType {
                    model_type: model_type.to_owned(),
                });
            }
            None if config_json.is_none() => {
                // Metadata-only legacy checkpoints use the canonical separate
                // Q/K/V + gated-MLP names and remain Llama-compatible.
                Architecture::Llama
            }
            None => return Err(ModelConfigError::MissingModelType),
        };
        let embed = metas
            .iter()
            .find(|m| m.name.contains("embed_tokens.weight"))
            .ok_or(ModelConfigError::MissingField {
                field: "embed_tokens.weight",
            })?;
        let hidden_size = embed
            .shape
            .last()
            .copied()
            .ok_or(ModelConfigError::MissingField {
                field: "hidden_size",
            })?;
        let vocab_size = embed
            .shape
            .first()
            .copied()
            .ok_or(ModelConfigError::MissingField {
                field: "vocab_size",
            })?;

        // `intermediate_size` is the MLP expansion dim — not anything you
        // can read off `lm_head` (whose shape is `(vocab_size,
        // hidden_size)`). Prefer config.json's `intermediate_size`; if
        // absent, infer from any `mlp.gate_proj.weight` (rows). Final
        // fallback is `hidden_size`, which keeps backward compat for the
        // most degenerate cases.
        let intermediate_size = if let Some(n) = config_json
            .and_then(|c| c.get("intermediate_size"))
            .and_then(|v| v.as_u64())
        {
            n as u32
        } else if let Some(gate) = metas
            .iter()
            .find(|m| m.name.contains("mlp.gate_proj.weight"))
        {
            gate.shape.first().copied().unwrap_or(hidden_size)
        } else {
            hidden_size
        };

        let num_layers = metas
            .iter()
            .filter(|m| m.name.starts_with("model.layers."))
            .map(|m| {
                let parts: Vec<&str> = m.name.split('.').collect();
                if parts.len() >= 3 {
                    parts[2].parse::<u32>().unwrap_or(0)
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0)
            + 1;

        if let Some(declared_layers) = config_json
            .and_then(|config| config.get("num_hidden_layers"))
            .and_then(|value| value.as_u64())
        {
            if declared_layers != u64::from(num_layers) {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: format!(
                        "num_hidden_layers ({declared_layers}) does not match checkpoint layer count ({num_layers})"
                    ),
                });
            }
        }

        let q_proj = metas
            .iter()
            .find(|m| {
                m.name.contains("self_attn.q_proj.weight")
                    || (architecture == Architecture::Phi
                        && m.name.contains("self_attn.qkv_proj.weight"))
            })
            .ok_or(ModelConfigError::MissingField {
                field: "self_attn.q_proj.weight or self_attn.qkv_proj.weight",
            })?;
        // Prefer config.json's num_attention_heads when present — it's
        // authoritative. Falls back to shape-division for legacy
        // checkpoints that ship without a config.json.
        let num_heads = if let Some(n) = config_json
            .and_then(|c| c.get("num_attention_heads"))
            .and_then(|v| v.as_u64())
        {
            n as u32
        } else if architecture == Architecture::Phi {
            return Err(ModelConfigError::MissingField {
                field: "num_attention_heads",
            });
        } else if q_proj.shape.len() >= 2 {
            q_proj.shape[0] / hidden_size
        } else {
            32
        };

        if num_heads == 0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "num_attention_heads must be greater than zero".into(),
            });
        }
        let num_kv_heads = config_json
            .and_then(|c| c.get("num_key_value_heads"))
            .and_then(|v| v.as_u64())
            .unwrap_or(u64::from(num_heads));
        if num_kv_heads == 0
            || num_kv_heads > u64::from(num_heads)
            || u64::from(num_heads) % num_kv_heads != 0
        {
            return Err(ModelConfigError::UnsupportedConfig {
                feature:
                    "num_key_value_heads must be greater than zero and divide num_attention_heads"
                        .into(),
            });
        }
        let num_kv_heads = num_kv_heads as u32;
        let head_dim = config_json
            .and_then(|c| c.get("head_dim"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(hidden_size / num_heads);
        if head_dim == 0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "head_dim must be greater than zero".into(),
            });
        }
        if let Some(value) = config_json
            .and_then(|config| config.get("partial_rotary_factor"))
            .or_else(|| {
                config_json
                    .and_then(|config| config.get("rope_scaling"))
                    .and_then(|scaling| scaling.get("partial_rotary_factor"))
            })
            .or_else(|| {
                config_json
                    .and_then(|config| config.get("rope_parameters"))
                    .and_then(|parameters| parameters.get("partial_rotary_factor"))
            })
        {
            let factor = value
                .as_f64()
                .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                    feature: "partial_rotary_factor must be numeric".into(),
                })?;
            if !factor.is_finite() || factor != 1.0 {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "partial rotary embeddings".into(),
                });
            }
        }
        if config_json
            .and_then(|config| config.get("rope_interleaved"))
            .and_then(|value| value.as_bool())
            .unwrap_or(false)
        {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "interleaved rotary embeddings".into(),
            });
        }

        let declared_sliding_window = config_json
            .and_then(|c| c.get("sliding_window"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(0);
        let use_sliding_window = if architecture == Architecture::Qwen {
            match config_json.and_then(|config| config.get("use_sliding_window")) {
                Some(value) => {
                    value
                        .as_bool()
                        .ok_or_else(|| ModelConfigError::UnsupportedConfig {
                            feature: "use_sliding_window must be boolean".into(),
                        })?
                }
                None => false,
            }
        } else {
            false
        };
        // Qwen 2/2.5 checkpoints commonly retain a numeric
        // `sliding_window` hint while explicitly disabling the feature.
        // Hugging Face normalizes that combination to `None`; do the same
        // before it can reach IR or telemetry.
        let sliding_window =
            if architecture == Architecture::Qwen && !attention_qk_norm && !use_sliding_window {
                0
            } else {
                declared_sliding_window
            };
        let full_attention_interval = if is_gemma3 {
            config_json
                .and_then(|config| {
                    config
                        .get("sliding_window_pattern")
                        .or_else(|| config.get("_sliding_window_pattern"))
                })
                .and_then(|value| value.as_u64())
                .and_then(|value| u32::try_from(value).ok())
                .filter(|&value| value > 0)
                .unwrap_or(6)
        } else if is_gemma2 {
            2
        } else {
            0
        };

        let query_pre_attn_scalar = config_json
            .and_then(|c| c.get("query_pre_attn_scalar"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(head_dim as f32);
        if !query_pre_attn_scalar.is_finite() || query_pre_attn_scalar <= 0.0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "query_pre_attn_scalar must be finite and greater than zero".into(),
            });
        }
        let attention_score_scale = query_pre_attn_scalar.sqrt().recip();
        let attention_score_softcap = config_json
            .and_then(|c| c.get("attn_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(0.0);
        let final_logit_softcap = config_json
            .and_then(|c| c.get("final_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(0.0);
        for (name, value) in [
            ("attn_logit_softcapping", attention_score_softcap),
            ("final_logit_softcapping", final_logit_softcap),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: format!("{name} must be finite and non-negative"),
                });
            }
        }
        if is_gemma1 {
            if sliding_window != 0 {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Gemma 1 sliding-window attention".into(),
                });
            }
            if query_pre_attn_scalar != head_dim as f32 {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Gemma 1 custom query_pre_attn_scalar".into(),
                });
            }
            if attention_score_softcap != 0.0 || final_logit_softcap != 0.0 {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Gemma 1 logit softcapping".into(),
                });
            }
        }

        if architecture == Architecture::Gemma {
            let activation = config_json
                .and_then(|c| c.get("hidden_activation").or_else(|| c.get("hidden_act")))
                .and_then(|v| v.as_str())
                .unwrap_or("gelu_pytorch_tanh");
            if activation != "gelu_pytorch_tanh" {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: format!(
                        "Gemma hidden activation `{activation}` (expected gelu_pytorch_tanh)"
                    ),
                });
            }
            if config_json
                .and_then(|c| c.get("use_bidirectional_attention"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Gemma bidirectional attention".into(),
                });
            }
            if let Some(layer_types) = config_json
                .and_then(|c| c.get("layer_types"))
                .and_then(|v| v.as_array())
            {
                let canonical = layer_types.len() == num_layers as usize
                    && layer_types.iter().enumerate().all(|(index, value)| {
                        let expected = if full_attention_interval == 0
                            || (index + 1) % full_attention_interval as usize == 0
                        {
                            "full_attention"
                        } else {
                            "sliding_attention"
                        };
                        value.as_str() == Some(expected)
                    });
                if !canonical {
                    return Err(ModelConfigError::UnsupportedConfig {
                        feature: "non-canonical Gemma layer_types policy".into(),
                    });
                }
            }
        } else if architecture == Architecture::Qwen && !attention_qk_norm {
            let has_unsupported_layer_policy = config_json
                .and_then(|config| config.get("layer_types"))
                .and_then(|value| value.as_array())
                .is_some_and(|layers| {
                    layers.len() != num_layers as usize
                        || layers
                            .iter()
                            .any(|layer| layer.as_str() != Some("full_attention"))
                });
            if use_sliding_window || has_unsupported_layer_policy {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Qwen 2 sliding attention".into(),
                });
            }
        } else if attention_qk_norm {
            let has_unsupported_layer_policy = config_json
                .and_then(|config| config.get("layer_types"))
                .and_then(|value| value.as_array())
                .is_some_and(|layers| {
                    layers.len() != num_layers as usize
                        || layers
                            .iter()
                            .any(|layer| layer.as_str() != Some("full_attention"))
                });
            if use_sliding_window || has_unsupported_layer_policy {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Qwen 3 sliding attention".into(),
                });
            }
            if config_json
                .and_then(|config| config.get("rope_parameters"))
                .is_some_and(|value| !value.is_null())
            {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: "Qwen 3 rope_parameters".into(),
                });
            }
            let activation = config_json
                .and_then(|config| {
                    config
                        .get("hidden_activation")
                        .or_else(|| config.get("hidden_act"))
                })
                .and_then(|value| value.as_str())
                .unwrap_or("silu");
            if activation != "silu" {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: format!("Qwen 3 hidden activation `{activation}` (expected silu)"),
                });
            }
        } else if let Some(activation) = config_json
            .and_then(|config| {
                config
                    .get("hidden_activation")
                    .or_else(|| config.get("hidden_act"))
            })
            .and_then(|value| value.as_str())
        {
            if activation != "silu" {
                return Err(ModelConfigError::UnsupportedConfig {
                    feature: format!(
                        "{architecture:?} hidden activation `{activation}` (expected silu)"
                    ),
                });
            }
        }

        let declared_attention_bias = config_json
            .and_then(|c| c.get("attention_bias"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| {
                metas
                    .iter()
                    .any(|meta| meta.name.ends_with("self_attn.q_proj.bias"))
            });
        if declared_attention_bias && (architecture != Architecture::Qwen || attention_qk_norm) {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "attention projection bias outside the verified Qwen 2 lowering".into(),
            });
        }
        let attention_bias =
            architecture == Architecture::Qwen && !attention_qk_norm && declared_attention_bias;

        let declared_rope_theta = config_json
            .and_then(|c| c.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(if is_gemma3 { 1_000_000.0 } else { 10_000.0 });
        if !declared_rope_theta.is_finite() || declared_rope_theta <= 0.0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "rope_theta must be finite and greater than zero".into(),
            });
        }

        let max_position_embeddings = config_json
            .and_then(|c| c.get("max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(8192);
        if max_position_embeddings == 0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "max_position_embeddings must be greater than zero".into(),
            });
        }
        let declared_rope_scaling = parse_rope_scaling(
            architecture,
            config_json,
            head_dim,
            max_position_embeddings,
            declared_rope_theta,
        )?;
        if architecture == Architecture::Gemma
            && !is_gemma3
            && !matches!(declared_rope_scaling, RopeScaling::None)
        {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: format!(
                    "{} rope_scaling (only default RoPE is verified)",
                    if is_gemma1 { "Gemma 1" } else { "Gemma 2" }
                ),
            });
        }
        let (rope_theta, rope_scaling, full_attention_rope_theta, full_attention_rope_scaling) =
            if is_gemma3 {
                let legacy_local_theta = config_json
                    .and_then(|config| config.get("rope_local_base_freq"))
                    .and_then(|value| value.as_f64())
                    .map(|value| value as f32)
                    .unwrap_or(10_000.0);
                if !legacy_local_theta.is_finite() || legacy_local_theta <= 0.0 {
                    return Err(ModelConfigError::UnsupportedConfig {
                        feature: "Gemma 3 rope_local_base_freq must be positive and finite".into(),
                    });
                }
                if let Some(parameters) = config_json
                    .and_then(|config| config.get("rope_parameters"))
                    .filter(|value| !value.is_null())
                {
                    if !matches!(declared_rope_scaling, RopeScaling::None) {
                        return Err(ModelConfigError::UnsupportedConfig {
                            feature:
                                "Gemma 3 cannot combine rope_parameters with legacy rope_scaling"
                                    .into(),
                        });
                    }
                    let object = parameters.as_object().ok_or_else(|| {
                        ModelConfigError::UnsupportedConfig {
                            feature: "Gemma 3 rope_parameters must map layer types".into(),
                        }
                    })?;
                    let (local_theta, local_scaling) = parse_gemma_rope_entry(
                        object.get("sliding_attention").ok_or_else(|| {
                            ModelConfigError::UnsupportedConfig {
                                feature: "Gemma 3 rope_parameters is missing `sliding_attention`"
                                    .into(),
                            }
                        })?,
                        "sliding_attention",
                    )?;
                    let (full_theta, full_scaling) = parse_gemma_rope_entry(
                        object.get("full_attention").ok_or_else(|| {
                            ModelConfigError::UnsupportedConfig {
                                feature: "Gemma 3 rope_parameters is missing `full_attention`"
                                    .into(),
                            }
                        })?,
                        "full_attention",
                    )?;
                    (local_theta, local_scaling, Some(full_theta), full_scaling)
                } else {
                    (
                        legacy_local_theta,
                        RopeScaling::None,
                        Some(declared_rope_theta),
                        declared_rope_scaling,
                    )
                }
            } else if architecture == Architecture::Gemma {
                if let Some(parameters) = config_json
                    .and_then(|config| config.get("rope_parameters"))
                    .filter(|value| !value.is_null())
                {
                    let (theta, scaling) = parse_gemma_rope_entry(parameters, "default attention")?;
                    if !matches!(scaling, RopeScaling::None) {
                        return Err(ModelConfigError::UnsupportedConfig {
                            feature: format!(
                                "{} rope_parameters (only default RoPE is verified)",
                                if is_gemma1 { "Gemma 1" } else { "Gemma 2" }
                            ),
                        });
                    }
                    if config_json
                        .and_then(|config| config.get("rope_theta"))
                        .is_some()
                        && theta != declared_rope_theta
                    {
                        return Err(ModelConfigError::UnsupportedConfig {
                            feature: "conflicting Gemma rope_theta and rope_parameters".into(),
                        });
                    }
                    (theta, RopeScaling::None, None, RopeScaling::None)
                } else {
                    (
                        declared_rope_theta,
                        RopeScaling::None,
                        None,
                        RopeScaling::None,
                    )
                }
            } else {
                (
                    declared_rope_theta,
                    declared_rope_scaling,
                    None,
                    RopeScaling::None,
                )
            };

        let rms_norm_eps = config_json
            .and_then(|c| c.get("rms_norm_eps"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1e-5);
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(ModelConfigError::UnsupportedConfig {
                feature: "rms_norm_eps must be finite and greater than zero".into(),
            });
        }

        // If config.json doesn't declare `tie_word_embeddings`, fall back
        // to "does `lm_head.weight` exist as a distinct tensor in the
        // checkpoint?". Models that ship without a config.json but with
        // an explicit lm_head tensor (older Llama checkpoints) take the
        // untied path.
        let tie_word_embeddings = config_json
            .and_then(|c| c.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| !metas.iter().any(|m| m.name.contains("lm_head.weight")));

        Ok(ModelConfig {
            architecture,
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_position_embeddings,
            rms_norm_eps,
            sliding_window,
            full_attention_interval,
            attention_score_scale,
            attention_score_softcap,
            final_logit_softcap,
            attention_bias,
            attention_qk_norm,
            rope_theta,
            rope_scaling,
            full_attention_rope_theta,
            full_attention_rope_scaling,
            tie_word_embeddings,
        })
    }
}

/// Prove that every checkpoint-dependent operand emitted by the current
/// architecture lowering exists and that no known unsupported feature would be
/// silently discarded.
pub fn validate_model_weights(
    config: &ModelConfig,
    metas: &[TensorMeta],
) -> Result<(), ModelConfigError> {
    let names = metas
        .iter()
        .map(|meta| meta.name.as_str())
        .collect::<std::collections::HashSet<_>>();

    if let Some(meta) = metas.iter().find(|meta| {
        meta.name.ends_with(".bias")
            && !(config.attention_bias
                && (meta.name.ends_with("self_attn.q_proj.bias")
                    || meta.name.ends_with("self_attn.k_proj.bias")
                    || meta.name.ends_with("self_attn.v_proj.bias")))
    }) {
        return Err(ModelConfigError::UnsupportedFeature {
            feature: "linear/norm bias (bias-aware lowering is not implemented)",
            tensor: meta.name.clone(),
        });
    }
    if let Some(meta) = metas.iter().find(|meta| {
        meta.name.contains(".experts.")
            || meta.name.contains(".block_sparse_moe.")
            || meta.name.contains(".mlp.experts")
    }) {
        return Err(ModelConfigError::UnsupportedFeature {
            feature: "mixture-of-experts routing",
            tensor: meta.name.clone(),
        });
    }

    let mut required = vec![
        "model.embed_tokens.weight".to_owned(),
        "model.norm.weight".to_owned(),
    ];
    if !config.tie_word_embeddings {
        required.push("lm_head.weight".to_owned());
    }
    for layer in 0..config.num_layers {
        let prefix = format!("model.layers.{layer}");
        required.extend([
            format!("{prefix}.input_layernorm.weight"),
            format!("{prefix}.self_attn.o_proj.weight"),
            format!("{prefix}.post_attention_layernorm.weight"),
        ]);
        if gemma_uses_post_norms(config) {
            required.extend([
                format!("{prefix}.pre_feedforward_layernorm.weight"),
                format!("{prefix}.post_feedforward_layernorm.weight"),
            ]);
        }
        if config.architecture == Architecture::Phi {
            required.extend([
                format!("{prefix}.self_attn.qkv_proj.weight"),
                format!("{prefix}.mlp.gate_up_proj.weight"),
                format!("{prefix}.mlp.down_proj.weight"),
            ]);
        } else {
            required.extend([
                format!("{prefix}.self_attn.q_proj.weight"),
                format!("{prefix}.self_attn.k_proj.weight"),
                format!("{prefix}.self_attn.v_proj.weight"),
                format!("{prefix}.mlp.gate_proj.weight"),
                format!("{prefix}.mlp.up_proj.weight"),
                format!("{prefix}.mlp.down_proj.weight"),
            ]);
            if config.attention_qk_norm {
                required.extend([
                    format!("{prefix}.self_attn.q_norm.weight"),
                    format!("{prefix}.self_attn.k_norm.weight"),
                ]);
            }
            if config.attention_bias {
                required.extend([
                    format!("{prefix}.self_attn.q_proj.bias"),
                    format!("{prefix}.self_attn.k_proj.bias"),
                    format!("{prefix}.self_attn.v_proj.bias"),
                ]);
            }
        }
    }

    if let Some(name) = required
        .into_iter()
        .find(|name| !names.contains(name.as_str()))
    {
        return Err(ModelConfigError::MissingTensor { name });
    }
    if config.architecture == Architecture::Phi {
        let q_dim = config.num_heads * config.head_dim;
        let qkv_dim = q_dim + 2 * config.num_kv_heads * config.head_dim;
        for layer in 0..config.num_layers {
            for (name, expected) in [
                (
                    format!("model.layers.{layer}.self_attn.qkv_proj.weight"),
                    qkv_dim as u64 * config.hidden_size as u64,
                ),
                (
                    format!("model.layers.{layer}.mlp.gate_up_proj.weight"),
                    2 * config.intermediate_size as u64 * config.hidden_size as u64,
                ),
                (
                    format!("model.layers.{layer}.mlp.down_proj.weight"),
                    config.hidden_size as u64 * config.intermediate_size as u64,
                ),
            ] {
                let meta = metas
                    .iter()
                    .find(|meta| meta.name == name)
                    .expect("required Phi tensor existence checked above");
                let found = meta.shape.iter().map(|&dim| dim as u64).product();
                if found != expected {
                    return Err(ModelConfigError::TensorSize {
                        name,
                        expected,
                        found,
                    });
                }
            }
        }
    }
    if config.architecture == Architecture::Gemma {
        let q_dim = config.num_heads as u64 * config.head_dim as u64;
        let kv_dim = config.num_kv_heads as u64 * config.head_dim as u64;
        for layer in 0..config.num_layers {
            for (name, expected) in [
                (
                    format!("model.layers.{layer}.self_attn.q_proj.weight"),
                    q_dim * config.hidden_size as u64,
                ),
                (
                    format!("model.layers.{layer}.self_attn.k_proj.weight"),
                    kv_dim * config.hidden_size as u64,
                ),
                (
                    format!("model.layers.{layer}.self_attn.v_proj.weight"),
                    kv_dim * config.hidden_size as u64,
                ),
                (
                    format!("model.layers.{layer}.self_attn.o_proj.weight"),
                    config.hidden_size as u64 * q_dim,
                ),
            ] {
                let meta = metas
                    .iter()
                    .find(|meta| meta.name == name)
                    .expect("required Gemma tensor existence checked above");
                let found = meta.shape.iter().map(|&dim| dim as u64).product();
                if found != expected {
                    return Err(ModelConfigError::TensorSize {
                        name,
                        expected,
                        found,
                    });
                }
            }
        }
    }
    if config.attention_qk_norm {
        for layer in 0..config.num_layers {
            for suffix in ["q_norm.weight", "k_norm.weight"] {
                let name = format!("model.layers.{layer}.self_attn.{suffix}");
                let meta = metas
                    .iter()
                    .find(|meta| meta.name == name)
                    .expect("required Qwen 3 norm existence checked above");
                let found = meta.shape.iter().map(|&dim| dim as u64).product();
                if found != config.head_dim as u64 {
                    return Err(ModelConfigError::TensorSize {
                        name,
                        expected: config.head_dim as u64,
                        found,
                    });
                }
            }
        }
    }
    if config.attention_bias {
        for (suffix, expected) in [
            ("q_proj.bias", config.num_heads * config.head_dim),
            ("k_proj.bias", config.num_kv_heads * config.head_dim),
            ("v_proj.bias", config.num_kv_heads * config.head_dim),
        ] {
            for layer in 0..config.num_layers {
                let name = format!("model.layers.{layer}.self_attn.{suffix}");
                let meta = metas
                    .iter()
                    .find(|meta| meta.name == name)
                    .expect("required bias existence checked above");
                let found = meta.shape.iter().map(|&dim| dim as u64).product();
                if found != expected as u64 {
                    return Err(ModelConfigError::TensorSize {
                        name,
                        expected: expected as u64,
                        found,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Legacy alias for LlamaConfig.
#[deprecated(note = "use ModelConfig instead")]
pub type LlamaConfig = ModelConfig;

/// Build a simplified decoder-only IR module.
///
/// Real checkpoint metadata is validated before graph construction. Passing an
/// empty metadata slice is reserved for synthetic/tests that only need graph
/// structure.
pub fn build_model_ir(
    config: &ModelConfig,
    metas: &[TensorMeta],
) -> Result<IrModule, ModelConfigError> {
    if !metas.is_empty() {
        validate_model_weights(config, metas)?;
    }

    let mut nodes = Vec::new();
    let mut next_id = 0u32;
    let mut next_tensor = 0u32;

    let mut make_tensor = || {
        let id = TensorId(next_tensor);
        next_tensor += 1;
        id
    };

    let mut make_node = |op: Op, inputs: Vec<TensorId>, outputs: Vec<TensorId>| {
        let id = NodeId(next_id);
        next_id += 1;
        nodes.push(Node {
            id,
            op,
            inputs,
            outputs,
        });
    };

    // Module input: token IDs
    let input_tokens = make_tensor();
    let inputs = vec![input_tokens];

    // Embedding lookup
    let embed_out = make_tensor();
    make_node(
        Op::Gather(Gather {
            vocab_size: config.vocab_size,
            embedding_dim: config.hidden_size,
        }),
        vec![input_tokens],
        vec![embed_out],
    );

    let mut current = embed_out;
    if config.architecture == Architecture::Gemma {
        let embed_scale = if config.attention_qk_norm {
            // Gemma 3 explicitly downcasts sqrt(hidden_size) to BF16 before
            // multiplying embeddings (for example sqrt(3072) becomes 55.5).
            half::bf16::from_f32((config.hidden_size as f32).sqrt()).to_f32()
        } else {
            (config.hidden_size as f32).sqrt()
        };
        let scaled = make_tensor();
        make_node(
            Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Scale(embed_scale),
            }),
            vec![current],
            vec![scaled],
        );
        current = scaled;
    }

    // Transformer blocks
    for layer in 0..config.num_layers {
        let block_out =
            build_transformer_block(config, layer, &mut make_tensor, &mut make_node, current);
        current = block_out;
    }

    // Final RMSNorm
    let norm_out = make_tensor();
    make_node(
        Op::Norm(Norm {
            normalized_shape: vec![config.hidden_size],
            has_gamma: true,
            has_beta: false,
            gamma_name: Some("model.norm.weight".into()),
            epsilon: config.rms_norm_eps,
            gamma_offset: if config.architecture == Architecture::Gemma {
                1.0
            } else {
                0.0
            },
        }),
        vec![current],
        vec![norm_out],
    );

    // LM head. When the checkpoint ties input/output embeddings, the
    // lm_head matmul reads `model.embed_tokens.weight` — there is no
    // distinct `lm_head.weight` tensor to load.
    let lm_head_weight = if config.tie_word_embeddings {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let logits = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.vocab_size,
            k: config.hidden_size,
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some(lm_head_weight.into()),
        }),
        vec![norm_out],
        vec![logits],
    );
    let logits_for_sampling = if config.final_logit_softcap > 0.0 {
        let capped = make_tensor();
        make_node(
            Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::SoftCap(config.final_logit_softcap),
            }),
            vec![logits],
            vec![capped],
        );
        capped
    } else {
        logits
    };

    // Argmax for greedy sampling
    let sample_out = make_tensor();
    make_node(
        Op::Reduce(Reduce {
            dim: 1,
            op: ReduceOp::Argmax,
        }),
        vec![logits_for_sampling],
        vec![sample_out],
    );

    let outputs = vec![sample_out];

    Ok(IrModule {
        nodes,
        inputs,
        outputs,
    })
}

fn build_transformer_block(
    config: &ModelConfig,
    layer: u32,
    make_tensor: &mut dyn FnMut() -> TensorId,
    make_node: &mut dyn FnMut(Op, Vec<TensorId>, Vec<TensorId>),
    input: TensorId,
) -> TensorId {
    let gemma_post_norms = gemma_uses_post_norms(config);
    let head_dim = config.head_dim;
    let q_dim = config.num_heads * head_dim;
    let is_full_attention = config.architecture == Architecture::Gemma
        && config.full_attention_interval > 0
        && (layer + 1) % config.full_attention_interval == 0;
    let (layer_rope_theta, layer_rope_scaling) = if is_full_attention {
        (
            config
                .full_attention_rope_theta
                .unwrap_or(config.rope_theta),
            &config.full_attention_rope_scaling,
        )
    } else {
        (config.rope_theta, &config.rope_scaling)
    };

    // Pre-attention RMSNorm
    let norm1_out = make_tensor();
    make_node(
        Op::Norm(Norm {
            normalized_shape: vec![config.hidden_size],
            has_gamma: true,
            has_beta: false,
            gamma_name: Some(format!("model.layers.{}.input_layernorm.weight", layer)),
            epsilon: config.rms_norm_eps,
            gamma_offset: if config.architecture == Architecture::Gemma {
                1.0
            } else {
                0.0
            },
        }),
        vec![input],
        vec![norm1_out],
    );

    let k_dim = config.num_kv_heads * head_dim;
    let (mut q_out, mut k_out, v_out) = if config.architecture == Architecture::Phi {
        let qkv_dim = q_dim + 2 * k_dim;
        let fused = make_tensor();
        make_node(
            Op::MatMul(MatMul {
                m: 1,
                n: qkv_dim,
                k: config.hidden_size,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(format!("model.layers.{layer}.self_attn.qkv_proj.weight")),
            }),
            vec![norm1_out],
            vec![fused],
        );
        let mut slice = |offset: u32, len: u32| {
            let output = make_tensor();
            make_node(
                Op::LastDimSlice(LastDimSlice {
                    input_dim: qkv_dim,
                    offset,
                    len,
                }),
                vec![fused],
                vec![output],
            );
            output
        };
        (
            slice(0, q_dim),
            slice(q_dim, k_dim),
            slice(q_dim + k_dim, k_dim),
        )
    } else {
        let mut project = |name: &str, dim: u32| {
            let projected = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: dim,
                    k: config.hidden_size,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{layer}.self_attn.{name}_proj.weight")),
                }),
                vec![norm1_out],
                vec![projected],
            );
            if config.attention_bias {
                let biased = make_tensor();
                make_node(
                    Op::BiasAdd(BiasAdd {
                        dim,
                        bias_name: format!("model.layers.{layer}.self_attn.{name}_proj.bias"),
                    }),
                    vec![projected],
                    vec![biased],
                );
                biased
            } else {
                projected
            }
        };
        (
            project("q", q_dim),
            project("k", k_dim),
            project("v", k_dim),
        )
    };

    if config.attention_qk_norm {
        let mut normalize = |input, name: &str| {
            let normalized = make_tensor();
            make_node(
                Op::Norm(Norm {
                    normalized_shape: vec![head_dim],
                    has_gamma: true,
                    has_beta: false,
                    gamma_name: Some(format!("model.layers.{layer}.self_attn.{name}_norm.weight")),
                    epsilon: config.rms_norm_eps,
                    gamma_offset: 0.0,
                }),
                vec![input],
                vec![normalized],
            );
            normalized
        };
        q_out = normalize(q_out, "q");
        k_out = normalize(k_out, "k");
    }

    // RoPE on Q
    let q_rope = make_tensor();
    make_node(
        Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: config.num_heads,
            head_dim,
            rope_theta: layer_rope_theta,
            max_position_embeddings: config.max_position_embeddings,
            scaling: layer_rope_scaling.clone(),
        }),
        vec![q_out],
        vec![q_rope],
    );

    // RoPE on K
    let k_rope = make_tensor();
    make_node(
        Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: config.num_kv_heads,
            head_dim,
            rope_theta: layer_rope_theta,
            max_position_embeddings: config.max_position_embeddings,
            scaling: layer_rope_scaling.clone(),
        }),
        vec![k_out],
        vec![k_rope],
    );

    // Multi-head attention with the per-request KV cache. This single
    // op replaces the previous (MatMul scores, Softmax, MatMul attn)
    // triple — that triple was computing head-to-head similarity, not
    // real attention, because it treated Q as `(num_heads, head_dim)`
    // and K as `(num_kv_heads, head_dim)` and produced a
    // `(num_heads, num_kv_heads)` score matrix. The runtime now handles
    // attention internally: appends the current step's K,V to the
    // layer cache, computes scaled (and optionally soft-capped) per-head
    // Q · K_history^T scores,
    // softmaxes over the sequence axis, and multiplies by V_history.
    let attn_out = make_tensor();
    make_node(
        Op::Attention(Attention {
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim,
            cache_id: layer,
            // Mistral applies the configured local window uniformly. Other
            // families either use full attention or need a richer per-layer
            // policy (Gemma 2 alternates local/global; Gemma 3 uses a
            // checkpoint-defined interval).
            window_size: if config.architecture == Architecture::Mistral
                || (config.architecture == Architecture::Gemma && !is_full_attention)
            {
                config.sliding_window
            } else {
                0
            },
            score_scale: config.attention_score_scale,
            score_softcap: config.attention_score_softcap,
        }),
        vec![q_rope, k_rope, v_out],
        vec![attn_out],
    );

    // O projection
    let o_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.hidden_size,
            k: q_dim,
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some(format!("model.layers.{}.self_attn.o_proj.weight", layer)),
        }),
        vec![attn_out],
        vec![o_out],
    );

    // Gemma 2/3 post-normalize the attention branch before the residual add.
    // Gemma 1 has the canonical two-norm pre-norm block and adds O directly.
    let attention_branch = if gemma_post_norms {
        let normalized = make_tensor();
        make_node(
            Op::Norm(Norm {
                normalized_shape: vec![config.hidden_size],
                has_gamma: true,
                has_beta: false,
                gamma_name: Some(format!(
                    "model.layers.{layer}.post_attention_layernorm.weight"
                )),
                epsilon: config.rms_norm_eps,
                gamma_offset: 1.0,
            }),
            vec![o_out],
            vec![normalized],
        );
        normalized
    } else {
        o_out
    };

    // Residual 1
    let res1 = make_tensor();
    make_node(
        Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Add,
        }),
        vec![input, attention_branch],
        vec![res1],
    );

    // Pre-MLP RMSNorm. Gemma 2/3 use a distinct pre-feedforward weight;
    // Gemma 1 and other supported families use post_attention_layernorm.
    let norm2_out = make_tensor();
    make_node(
        Op::Norm(Norm {
            normalized_shape: vec![config.hidden_size],
            has_gamma: true,
            has_beta: false,
            gamma_name: Some(if gemma_post_norms {
                format!("model.layers.{layer}.pre_feedforward_layernorm.weight")
            } else {
                format!("model.layers.{layer}.post_attention_layernorm.weight")
            }),
            epsilon: config.rms_norm_eps,
            gamma_offset: if config.architecture == Architecture::Gemma {
                1.0
            } else {
                0.0
            },
        }),
        vec![res1],
        vec![norm2_out],
    );

    // MLP block: architecture-specific.
    let down = build_mlp_block(config, layer, make_tensor, make_node, norm2_out);
    let mlp_branch = if gemma_post_norms {
        let normalized = make_tensor();
        make_node(
            Op::Norm(Norm {
                normalized_shape: vec![config.hidden_size],
                has_gamma: true,
                has_beta: false,
                gamma_name: Some(format!(
                    "model.layers.{layer}.post_feedforward_layernorm.weight"
                )),
                epsilon: config.rms_norm_eps,
                gamma_offset: 1.0,
            }),
            vec![down],
            vec![normalized],
        );
        normalized
    } else {
        down
    };

    // Residual 2
    let res2 = make_tensor();
    make_node(
        Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Add,
        }),
        vec![res1, mlp_branch],
        vec![res2],
    );

    res2
}

fn gemma_uses_post_norms(config: &ModelConfig) -> bool {
    config.architecture == Architecture::Gemma && config.full_attention_interval > 0
}

fn build_mlp_block(
    config: &ModelConfig,
    layer: u32,
    make_tensor: &mut dyn FnMut() -> TensorId,
    make_node: &mut dyn FnMut(Op, Vec<TensorId>, Vec<TensorId>),
    input: TensorId,
) -> TensorId {
    match config.architecture {
        Architecture::Phi => {
            let fused_dim = 2 * config.intermediate_size;
            let gate_up = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: fused_dim,
                    k: config.hidden_size,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{layer}.mlp.gate_up_proj.weight")),
                }),
                vec![input],
                vec![gate_up],
            );
            let gate = make_tensor();
            make_node(
                Op::LastDimSlice(LastDimSlice {
                    input_dim: fused_dim,
                    offset: 0,
                    len: config.intermediate_size,
                }),
                vec![gate_up],
                vec![gate],
            );
            let up = make_tensor();
            make_node(
                Op::LastDimSlice(LastDimSlice {
                    input_dim: fused_dim,
                    offset: config.intermediate_size,
                    len: config.intermediate_size,
                }),
                vec![gate_up],
                vec![up],
            );
            let activated = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Silu,
                }),
                vec![gate],
                vec![activated],
            );
            let gated = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Mul,
                }),
                vec![activated, up],
                vec![gated],
            );
            let output = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.hidden_size,
                    k: config.intermediate_size,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{layer}.mlp.down_proj.weight")),
                }),
                vec![gated],
                vec![output],
            );
            output
        }
        _ => {
            // Gated MLP (Llama / Mistral / Qwen / Gemma / DeepSeek dense).
            // gate_proj expands, up_proj expands, SiLU(gate) * up, down_proj projects back.
            let gate_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.intermediate_size,
                    k: config.hidden_size,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.gate_proj.weight", layer)),
                }),
                vec![input],
                vec![gate_out],
            );

            let silu_out = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: if config.architecture == Architecture::Gemma {
                        ElementwiseExpr::Gelu
                    } else {
                        ElementwiseExpr::Silu
                    },
                }),
                vec![gate_out],
                vec![silu_out],
            );

            // `up_proj` is independent of the gate projection. Schedule it
            // after the gate activation so the adjacent
            // gate_proj→SiLU/GELU pair forms the executable fused epilogue
            // used by the CUDA runtime. Arithmetic dependencies and tensor
            // values are unchanged; only the topological order differs.
            let up_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.intermediate_size,
                    k: config.hidden_size,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.up_proj.weight", layer)),
                }),
                vec![input],
                vec![up_out],
            );

            let mul_out = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Mul,
                }),
                vec![silu_out, up_out],
                vec![mul_out],
            );

            let down_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.hidden_size,
                    k: config.intermediate_size,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.down_proj.weight", layer)),
                }),
                vec![mul_out],
                vec![down_out],
            );

            down_out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::TensorMeta;

    fn mock_meta(name: &str, shape: Vec<u32>) -> TensorMeta {
        TensorMeta {
            name: name.into(),
            shape,
            dtype: safetensors::Dtype::F16,
            file: std::path::PathBuf::from("model.safetensors"),
        }
    }

    #[test]
    fn infer_config_from_meta() {
        let metas = vec![
            mock_meta("model.embed_tokens.weight", vec![32000, 4096]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![4096, 4096]),
            mock_meta("model.layers.1.self_attn.q_proj.weight", vec![4096, 4096]),
            mock_meta("lm_head.weight", vec![32000, 4096]),
        ];
        let config = ModelConfig::from_meta(&metas, None).unwrap();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.num_heads, 1); // 4096 / 4096 = 1
    }

    fn head_validation_metas() -> Vec<TensorMeta> {
        vec![
            mock_meta("model.embed_tokens.weight", vec![100, 96]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![96, 96]),
            mock_meta("model.layers.1.self_attn.q_proj.weight", vec![96, 96]),
        ]
    }

    #[test]
    fn rejects_zero_kv_heads() {
        let config = serde_json::json!({"model_type": "llama", "num_attention_heads": 12, "num_key_value_heads": 0});
        assert!(matches!(
            ModelConfig::from_meta(&head_validation_metas(), Some(&config)),
            Err(ModelConfigError::UnsupportedConfig { .. })
        ));
    }

    #[test]
    fn rejects_non_divisor_kv_heads() {
        let config = serde_json::json!({"model_type": "llama", "num_attention_heads": 12, "num_key_value_heads": 5});
        assert!(matches!(
            ModelConfig::from_meta(&head_validation_metas(), Some(&config)),
            Err(ModelConfigError::UnsupportedConfig { .. })
        ));
    }

    #[test]
    fn rejects_kv_heads_larger_than_attention_heads() {
        for kv_heads in [24, u64::from(u32::MAX) + 3] {
            let config = serde_json::json!({"model_type": "llama", "num_attention_heads": 12, "num_key_value_heads": kv_heads});
            assert!(matches!(
                ModelConfig::from_meta(&head_validation_metas(), Some(&config)),
                Err(ModelConfigError::UnsupportedConfig { .. })
            ));
        }
    }

    #[test]
    fn rejects_num_hidden_layers_mismatch() {
        for declared_layers in [0, 1, 3, u64::from(u32::MAX) + 3] {
            let config = serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": 12,
                "num_hidden_layers": declared_layers,
            });
            assert!(
                matches!(
                    ModelConfig::from_meta(&head_validation_metas(), Some(&config)),
                    Err(ModelConfigError::UnsupportedConfig { .. })
                ),
                "accepted num_hidden_layers={declared_layers}"
            );
        }
    }

    #[test]
    fn accepts_matching_layers_and_valid_head_counts() {
        for (heads, kv_heads) in [(12, 12), (12, 1), (32, 8), (8, 2)] {
            let config = serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "num_hidden_layers": 2,
            });
            let inferred = ModelConfig::from_meta(&head_validation_metas(), Some(&config)).unwrap();
            assert_eq!(inferred.num_heads, heads);
            assert_eq!(inferred.num_kv_heads, kv_heads);
            assert_eq!(inferred.num_layers, 2);
        }
        let config = serde_json::json!({"model_type": "llama", "num_attention_heads": 12});
        let inferred = ModelConfig::from_meta(&head_validation_metas(), Some(&config)).unwrap();
        assert_eq!(inferred.num_kv_heads, 12);
        assert_eq!(inferred.num_layers, 2);
    }

    #[test]
    fn build_llama_ir_validates() {
        let config = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 8,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            full_attention_interval: 2,
            attention_score_scale: 8.0f32.sqrt().recip(),
            attention_score_softcap: 0.0,
            final_logit_softcap: 0.0,
            attention_bias: false,
            attention_qk_norm: false,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            full_attention_rope_theta: None,
            full_attention_rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]).unwrap();
        module.validate_ssa().unwrap();
        assert!(!module.nodes.is_empty());
    }

    #[test]
    fn layer_count_matches_config() {
        let config = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 8,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            full_attention_interval: 2,
            attention_score_scale: 8.0f32.sqrt().recip(),
            attention_score_softcap: 0.0,
            final_logit_softcap: 0.0,
            attention_bias: false,
            attention_qk_norm: false,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            full_attention_rope_theta: None,
            full_attention_rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]).unwrap();
        let matmul_count = module
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::MatMul(_)))
            .count();
        // Each layer: Q, K, V, O, gate, up, down = 7 matmuls (the
        // scores/attn_out triple collapsed into a single
        // `Op::Attention` op when the KV cache landed).
        // Plus: lm_head = 1.
        // Total = 3 * 7 + 1 = 22.
        assert_eq!(matmul_count, 22);
        let attn_count = module
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Attention(_)))
            .count();
        assert_eq!(attn_count, 3);
    }

    fn minimal_metas() -> Vec<TensorMeta> {
        vec![
            mock_meta("model.embed_tokens.weight", vec![1000, 64]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![64, 64]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![128, 64]),
            mock_meta("lm_head.weight", vec![1000, 64]),
        ]
    }

    fn complete_llama_metas() -> Vec<TensorMeta> {
        [
            ("model.embed_tokens.weight", vec![1000, 64]),
            ("model.norm.weight", vec![64]),
            ("lm_head.weight", vec![1000, 64]),
            ("model.layers.0.input_layernorm.weight", vec![64]),
            ("model.layers.0.self_attn.q_proj.weight", vec![64, 64]),
            ("model.layers.0.self_attn.k_proj.weight", vec![64, 64]),
            ("model.layers.0.self_attn.v_proj.weight", vec![64, 64]),
            ("model.layers.0.self_attn.o_proj.weight", vec![64, 64]),
            ("model.layers.0.post_attention_layernorm.weight", vec![64]),
            ("model.layers.0.mlp.gate_proj.weight", vec![128, 64]),
            ("model.layers.0.mlp.up_proj.weight", vec![128, 64]),
            ("model.layers.0.mlp.down_proj.weight", vec![64, 128]),
        ]
        .into_iter()
        .map(|(name, shape)| mock_meta(name, shape))
        .collect()
    }

    #[test]
    fn executable_layout_requires_every_emitted_weight() {
        let metas = complete_llama_metas();
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "tie_word_embeddings": false
            })),
        )
        .unwrap();
        validate_model_weights(&config, &metas).unwrap();

        let incomplete = metas
            .iter()
            .filter(|meta| meta.name != "model.layers.0.self_attn.v_proj.weight")
            .cloned()
            .collect::<Vec<_>>();
        let error = validate_model_weights(&config, &incomplete).unwrap_err();
        assert!(error
            .to_string()
            .contains("model.layers.0.self_attn.v_proj.weight"));
    }

    #[test]
    fn executable_layout_rejects_discarded_bias_and_moe_weights() {
        let mut metas = complete_llama_metas();
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "tie_word_embeddings": false
            })),
        )
        .unwrap();

        metas.push(mock_meta("model.layers.0.self_attn.q_proj.bias", vec![64]));
        let error = validate_model_weights(&config, &metas).unwrap_err();
        assert!(error.to_string().contains("bias-aware lowering"));

        metas.pop();
        metas.push(mock_meta(
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            vec![128, 64],
        ));
        let error = validate_model_weights(&config, &metas).unwrap_err();
        assert!(error.to_string().contains("mixture-of-experts routing"));
    }

    #[test]
    fn qwen_attention_biases_are_executable_ir_operands() {
        let mut metas = complete_llama_metas();
        metas.extend([
            mock_meta("model.layers.0.self_attn.q_proj.bias", vec![64]),
            mock_meta("model.layers.0.self_attn.k_proj.bias", vec![64]),
            mock_meta("model.layers.0.self_attn.v_proj.bias", vec![64]),
        ]);
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "qwen2",
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "attention_bias": true,
                "tie_word_embeddings": false
            })),
        )
        .unwrap();
        assert!(config.attention_bias);
        let module = build_model_ir(&config, &metas).unwrap();
        let bias_nodes = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::BiasAdd(bias) => Some((bias.bias_name.as_str(), bias.dim)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            bias_nodes,
            vec![
                ("model.layers.0.self_attn.q_proj.bias", 64),
                ("model.layers.0.self_attn.k_proj.bias", 64),
                ("model.layers.0.self_attn.v_proj.bias", 64),
            ]
        );
    }

    #[test]
    fn qwen25_disabled_sliding_hint_lowers_full_attention() {
        let metas = complete_llama_metas();
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "qwen2",
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "max_position_embeddings": 32_768,
                "sliding_window": 131_072,
                "max_window_layers": 28,
                "use_sliding_window": false,
                "tie_word_embeddings": false
            })),
        )
        .unwrap();
        assert_eq!(config.sliding_window, 0);

        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        let windows = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention.window_size),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(windows, vec![0]);
    }

    #[test]
    fn qwen2_sliding_attention_fails_closed() {
        let metas = minimal_metas();
        for (field, value) in [
            ("use_sliding_window", serde_json::json!(true)),
            ("layer_types", serde_json::json!(["sliding_attention"])),
        ] {
            let mut config = serde_json::json!({
                "model_type": "qwen2",
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "sliding_window": 4096
            });
            config[field] = value;
            let error = ModelConfig::from_meta(&metas, Some(&config))
                .unwrap_err()
                .to_string();
            assert!(error.contains("Qwen 2 sliding attention"), "{error}");
        }

        let malformed = serde_json::json!({
            "model_type": "qwen2",
            "num_attention_heads": 4,
            "intermediate_size": 128,
            "use_sliding_window": "false"
        });
        let error = ModelConfig::from_meta(&metas, Some(&malformed))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("use_sliding_window must be boolean"),
            "{error}"
        );
    }

    #[test]
    fn qwen3_executes_per_head_qk_norm_before_rope() {
        let mut metas = complete_llama_metas();
        metas.extend([
            mock_meta("model.layers.0.self_attn.q_norm.weight", vec![16]),
            mock_meta("model.layers.0.self_attn.k_norm.weight", vec![16]),
        ]);
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "qwen3",
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "intermediate_size": 128,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "rope_theta": 1_000_000,
                "max_position_embeddings": 40_960,
                "attention_bias": false,
                "use_sliding_window": false,
                "layer_types": ["full_attention"],
                "tie_word_embeddings": false
            })),
        )
        .unwrap();
        assert_eq!(config.architecture, Architecture::Qwen);
        assert!(config.attention_qk_norm);
        assert!(!config.attention_bias);
        validate_model_weights(&config, &metas).unwrap();

        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        for projection in ["q", "k"] {
            let projection_node = module
                .nodes
                .iter()
                .find(|node| {
                    matches!(
                        &node.op,
                        Op::MatMul(matmul)
                            if matmul.weight_name.as_deref()
                                == Some(
                                    format!(
                                        "model.layers.0.self_attn.{projection}_proj.weight"
                                    )
                                    .as_str()
                                )
                    )
                })
                .unwrap();
            let norm_node = module
                .nodes
                .iter()
                .find(|node| {
                    matches!(
                        &node.op,
                        Op::Norm(norm)
                            if norm.gamma_name.as_deref()
                                == Some(
                                    format!(
                                        "model.layers.0.self_attn.{projection}_norm.weight"
                                    )
                                    .as_str()
                                )
                    )
                })
                .unwrap();
            assert_eq!(norm_node.inputs, projection_node.outputs);
            let norm = match &norm_node.op {
                Op::Norm(norm) => norm,
                _ => unreachable!(),
            };
            assert_eq!(norm.normalized_shape, vec![16]);
            assert_eq!(norm.epsilon, 1e-6);
            assert_eq!(norm.gamma_offset, 0.0);
            let rope_node = module
                .nodes
                .iter()
                .find(|node| {
                    matches!(node.op, Op::RotaryPositionEmbedding(_))
                        && node.inputs == norm_node.outputs
                })
                .expect("Q/K norm output must feed RoPE");
            assert_eq!(rope_node.inputs, norm_node.outputs);
        }
    }

    #[test]
    fn qwen3_qk_norm_weights_are_required_and_shape_checked() {
        let mut metas = complete_llama_metas();
        metas.extend([
            mock_meta("model.layers.0.self_attn.q_norm.weight", vec![16]),
            mock_meta("model.layers.0.self_attn.k_norm.weight", vec![16]),
        ]);
        let config_json = serde_json::json!({
            "model_type": "qwen3",
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 16,
            "intermediate_size": 128,
            "tie_word_embeddings": false
        });
        let config = ModelConfig::from_meta(&metas, Some(&config_json)).unwrap();

        let missing = metas
            .iter()
            .filter(|meta| meta.name != "model.layers.0.self_attn.k_norm.weight")
            .cloned()
            .collect::<Vec<_>>();
        let error = validate_model_weights(&config, &missing)
            .unwrap_err()
            .to_string();
        assert!(error.contains("self_attn.k_norm.weight"));

        let mut wrong_shape = metas;
        wrong_shape
            .iter_mut()
            .find(|meta| meta.name == "model.layers.0.self_attn.q_norm.weight")
            .unwrap()
            .shape = vec![64];
        let error = validate_model_weights(&config, &wrong_shape)
            .unwrap_err()
            .to_string();
        assert!(error.contains("q_norm.weight"));
        assert!(error.contains("64 elements, expected 16"));
    }

    #[test]
    fn qwen3_unsupported_variants_fail_closed() {
        let metas = minimal_metas();
        for (field, value, expected) in [
            (
                "use_sliding_window",
                serde_json::json!(true),
                "sliding attention",
            ),
            (
                "layer_types",
                serde_json::json!(["sliding_attention"]),
                "sliding attention",
            ),
            (
                "rope_parameters",
                serde_json::json!({"rope_type": "default"}),
                "rope_parameters",
            ),
            ("attention_bias", serde_json::json!(true), "projection bias"),
            ("hidden_act", serde_json::json!("gelu"), "hidden activation"),
        ] {
            let mut config = serde_json::json!({
                "model_type": "qwen3",
                "num_attention_heads": 4,
                "head_dim": 16,
                "intermediate_size": 128,
            });
            config[field] = value;
            let error = ModelConfig::from_meta(&metas, Some(&config))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(expected),
                "{field} returned unexpected error: {error}"
            );
        }

        let error = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "qwen3_moe",
                "num_attention_heads": 4,
            })),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("qwen3_moe"));
        assert!(error.contains("refusing to compile it as Llama"));
    }

    /// `model_type` strings in config.json must route to the right
    /// `Architecture` enum variant. Smoke-tests every supported family so
    /// a future rename can't silently drop one.
    #[test]
    fn architecture_routes_from_model_type() {
        let metas = minimal_metas();
        for (model_type, want) in [
            ("llama", Architecture::Llama),
            ("mistral", Architecture::Mistral),
            ("qwen2", Architecture::Qwen),
            ("qwen2_5", Architecture::Qwen),
            ("qwen3", Architecture::Qwen),
            ("phi3", Architecture::Phi),
            ("gemma", Architecture::Gemma),
            ("gemma2", Architecture::Gemma),
            ("gemma3_text", Architecture::Gemma),
            ("deepseek", Architecture::DeepSeek),
        ] {
            let cfg_json = serde_json::json!({
                "model_type": model_type,
                "intermediate_size": 128,
                "num_attention_heads": 4,
            });
            let config = ModelConfig::from_meta(&metas, Some(&cfg_json))
                .unwrap_or_else(|error| panic!("from_meta failed for {model_type}: {error}"));
            assert_eq!(
                config.architecture, want,
                "model_type={model_type} got {:?}",
                config.architecture
            );
            assert_eq!(
                config.attention_qk_norm,
                model_type == "qwen3" || model_type == "gemma3_text",
                "model_type={model_type} Q/K norm policy"
            );
        }
    }

    /// Metadata-only legacy checkpoints keep the canonical Llama fallback,
    /// while explicit unknown and MoE model types fail closed.
    #[test]
    fn architecture_resolution_fails_closed_for_explicit_unknowns() {
        let metas = minimal_metas();
        let config = ModelConfig::from_meta(&metas, None).unwrap();
        assert_eq!(config.architecture, Architecture::Llama);

        for model_type in ["nonsense", "mixtral", "deepseek_v3", "phi"] {
            let cfg_json = serde_json::json!({"model_type": model_type});
            let error = ModelConfig::from_meta(&metas, Some(&cfg_json)).unwrap_err();
            assert!(
                error.to_string().contains(model_type),
                "error must identify rejected model_type: {error}"
            );
            assert!(error
                .to_string()
                .contains("refusing to compile it as Llama"));
        }

        let error = ModelConfig::from_meta(&metas, Some(&serde_json::json!({}))).unwrap_err();
        assert!(error
            .to_string()
            .contains("missing string field `model_type`"));
    }

    /// `intermediate_size` must come from config.json when present, not
    /// from `lm_head.shape[0]` (which is actually `vocab_size`). Regression
    /// for the bug where vocab_size=256 and intermediate_size=128 produced
    /// a "data length 8192 does not match shape 64×256" at compile time.
    #[test]
    fn intermediate_size_prefers_config_over_lm_head() {
        let metas = minimal_metas();
        let cfg_json = serde_json::json!({
            "model_type": "llama",
            "intermediate_size": 128,
            "num_attention_heads": 4,
        });
        let config = ModelConfig::from_meta(&metas, Some(&cfg_json)).unwrap();
        assert_eq!(config.intermediate_size, 128);
        assert_eq!(config.vocab_size, 1000);
    }

    /// When config.json is silent, fall back to the `gate_proj` weight
    /// shape (rows = intermediate_size). Covers checkpoints that ship
    /// without a config.json.
    #[test]
    fn intermediate_size_infers_from_gate_proj() {
        let metas = minimal_metas();
        let config = ModelConfig::from_meta(&metas, None).unwrap();
        assert_eq!(config.intermediate_size, 128);
    }

    /// Phi-3 stores both QKV and gate/up projections as fused tensors.
    #[test]
    fn phi_emits_fused_checkpoint_layout_and_slices() {
        let config = ModelConfig {
            architecture: Architecture::Phi,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 8,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            full_attention_interval: 2,
            attention_score_scale: 8.0f32.sqrt().recip(),
            attention_score_softcap: 0.0,
            final_logit_softcap: 0.0,
            attention_bias: false,
            attention_qk_norm: false,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            full_attention_rope_theta: None,
            full_attention_rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]).unwrap();
        module.validate_ssa().unwrap();
        let names: Vec<String> = module
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                Op::MatMul(m) => m.weight_name.clone(),
                _ => None,
            })
            .collect();
        assert!(
            names
                .iter()
                .any(|n| n.ends_with("self_attn.qkv_proj.weight")),
            "expected qkv_proj in phi IR, got {:?}",
            names
        );
        assert!(
            names.iter().any(|n| n.ends_with("mlp.gate_up_proj.weight")),
            "expected gate_up_proj in phi IR, got {:?}",
            names
        );
        assert!(
            names.iter().any(|n| n.ends_with("mlp.down_proj.weight")),
            "expected down_proj in phi IR, got {:?}",
            names
        );
        assert_eq!(
            module
                .nodes
                .iter()
                .filter(|node| matches!(node.op, Op::LastDimSlice(_)))
                .count(),
            5
        );
    }

    #[test]
    fn phi_checkpoint_fixture_validates_fused_tensor_shapes() {
        let metas = [
            ("model.embed_tokens.weight", vec![1000, 64]),
            ("model.norm.weight", vec![64]),
            ("model.layers.0.input_layernorm.weight", vec![64]),
            ("model.layers.0.self_attn.qkv_proj.weight", vec![128, 64]),
            ("model.layers.0.self_attn.o_proj.weight", vec![64, 64]),
            ("model.layers.0.post_attention_layernorm.weight", vec![64]),
            ("model.layers.0.mlp.gate_up_proj.weight", vec![256, 64]),
            ("model.layers.0.mlp.down_proj.weight", vec![64, 128]),
        ]
        .into_iter()
        .map(|(name, shape)| mock_meta(name, shape))
        .collect::<Vec<_>>();
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "phi3",
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 128,
                "tie_word_embeddings": true
            })),
        )
        .unwrap();
        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        assert_eq!(config.architecture, Architecture::Phi);

        let longrope = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "phi3",
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 128,
                "max_position_embeddings": 8192,
                "original_max_position_embeddings": 4096,
                "rope_scaling": {
                    "type": "longrope",
                    "short_factor": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    "long_factor": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
                }
            })),
        )
        .unwrap();
        let expected_attention_factor = (1.0f32 + 2.0f32.ln() / 4096.0f32.ln()).sqrt();
        match &longrope.rope_scaling {
            RopeScaling::LongRope(LongRopeScaling {
                original_max_position_embeddings,
                short_factors,
                long_factors,
                attention_factor,
            }) => {
                assert_eq!(*original_max_position_embeddings, 4096);
                assert_eq!(short_factors, &vec![1.0; 8]);
                assert_eq!(long_factors, &vec![2.0; 8]);
                assert!((attention_factor - expected_attention_factor).abs() < 1e-6);
            }
            _ => panic!("expected LongRoPE config"),
        }
        let module = build_model_ir(&longrope, &metas).unwrap();
        assert!(module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::RotaryPositionEmbedding(rope) => Some(&rope.scaling),
                _ => None,
            })
            .all(|scaling| matches!(scaling, RopeScaling::LongRope(_))));

        let error = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "phi3",
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 128,
                "max_position_embeddings": 8192,
                "original_max_position_embeddings": 4096,
                "rope_scaling": {
                    "rope_type": "longrope",
                    "short_factor": [1.0],
                    "long_factor": [2.0]
                }
            })),
        )
        .unwrap_err();
        assert!(error.to_string().contains("expected 8"));
    }

    #[test]
    fn phi4_canonical_dense_config_uses_verified_fused_lowering() {
        let metas = [
            ("model.embed_tokens.weight", vec![1000, 64]),
            ("model.norm.weight", vec![64]),
            ("lm_head.weight", vec![1000, 64]),
            ("model.layers.0.input_layernorm.weight", vec![64]),
            ("model.layers.0.self_attn.qkv_proj.weight", vec![96, 64]),
            ("model.layers.0.self_attn.o_proj.weight", vec![64, 64]),
            ("model.layers.0.post_attention_layernorm.weight", vec![64]),
            ("model.layers.0.mlp.gate_up_proj.weight", vec![448, 64]),
            ("model.layers.0.mlp.down_proj.weight", vec![64, 224]),
        ]
        .into_iter()
        .map(|(name, shape)| mock_meta(name, shape))
        .collect::<Vec<_>>();
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "_name_or_path": "microsoft/phi-4",
                "architectures": ["Phi3ForCausalLM"],
                "model_type": "phi3",
                "hidden_size": 64,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "intermediate_size": 224,
                "max_position_embeddings": 16_384,
                "original_max_position_embeddings": 16_384,
                "rope_scaling": null,
                "rope_theta": 250_000,
                "hidden_act": "silu",
                "attention_bias": false,
                "tie_word_embeddings": false
            })),
        )
        .unwrap();
        assert_eq!(config.architecture, Architecture::Phi);
        assert_eq!(config.rope_theta, 250_000.0);
        assert_eq!(config.max_position_embeddings, 16_384);
        assert!(matches!(config.rope_scaling, RopeScaling::None));
        assert!(!config.tie_word_embeddings);

        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        let weighted = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::MatMul(matmul) => matmul.weight_name.as_deref(),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(weighted
            .iter()
            .any(|name| name.ends_with("self_attn.qkv_proj.weight")));
        assert!(weighted
            .iter()
            .any(|name| name.ends_with("mlp.gate_up_proj.weight")));
        assert!(weighted.contains(&"lm_head.weight"));
    }

    #[test]
    fn unsupported_rope_scaling_fails_closed_for_every_family() {
        let metas = minimal_metas();
        for model_type in ["llama", "mistral", "qwen2", "gemma2", "deepseek"] {
            let error = ModelConfig::from_meta(
                &metas,
                Some(&serde_json::json!({
                    "model_type": model_type,
                    "num_attention_heads": 4,
                    "intermediate_size": 128,
                    "rope_scaling": {"rope_type": "llama3", "factor": 8.0}
                })),
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("RoPE"),
                "{model_type} silently accepted scaling: {error}"
            );
        }
    }

    #[test]
    fn llama3_rope_scaling_lowers_piecewise_wavelength_factors() {
        let metas = minimal_metas();
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 128,
                "max_position_embeddings": 131072,
                "rope_theta": 500000.0,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192
                }
            })),
        )
        .unwrap();
        let RopeScaling::Llama3(llama3) = &config.rope_scaling else {
            panic!("expected Llama3 RoPE scaling");
        };
        assert_eq!(llama3.factors.len(), (config.head_dim / 2) as usize);
        assert_eq!(llama3.factors[0], 1.0);
        assert_eq!(*llama3.factors.last().unwrap(), 8.0);
        assert!(
            llama3
                .factors
                .iter()
                .any(|factor| *factor > 1.0 && *factor < 8.0),
            "expected a smoothly interpolated medium-frequency factor"
        );

        let module = build_model_ir(&config, &[]).unwrap();
        assert!(module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::RotaryPositionEmbedding(rope) => Some(&rope.scaling),
                _ => None,
            })
            .all(|scaling| matches!(scaling, RopeScaling::Llama3(_))));

        let compact_config = serde_json::json!({
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 4.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 2.0,
                "original_max_position_embeddings": 16
            }
        });
        let RopeScaling::Llama3(compact_scaling) =
            parse_rope_scaling(Architecture::Llama, Some(&compact_config), 8, 64, 10.0).unwrap()
        else {
            panic!("expected compact Llama3 scaling");
        };
        let expected = [1.0, 1.742_182_1, 4.0, 4.0];
        for (actual, expected) in compact_scaling.factors.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn unsupported_partial_or_interleaved_rope_fails_closed() {
        let metas = minimal_metas();
        for (field, value, expected) in [
            (
                "partial_rotary_factor",
                serde_json::json!(0.5),
                "partial rotary",
            ),
            ("rope_interleaved", serde_json::json!(true), "interleaved"),
        ] {
            let mut config = serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": 4,
                "intermediate_size": 128
            });
            config[field] = value;
            let error = ModelConfig::from_meta(&metas, Some(&config)).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn lowering_assumptions_fail_closed_on_incompatible_config() {
        let metas = minimal_metas();
        for (field, value, expected) in [
            ("hidden_act", serde_json::json!("gelu"), "hidden activation"),
            ("rope_theta", serde_json::json!(0), "rope_theta"),
            (
                "max_position_embeddings",
                serde_json::json!(0),
                "max_position_embeddings",
            ),
            ("rms_norm_eps", serde_json::json!(0), "rms_norm_eps"),
        ] {
            let mut config = serde_json::json!({
                "model_type": "llama",
                "num_attention_heads": 4,
                "intermediate_size": 128
            });
            config[field] = value;
            let error = ModelConfig::from_meta(&metas, Some(&config)).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "{field} returned unexpected error: {error}"
            );
        }
    }

    #[test]
    fn gemma1_executes_canonical_two_norm_block_and_default_rope() {
        let metas = vec![
            mock_meta("model.embed_tokens.weight", vec![20, 12]),
            mock_meta("model.norm.weight", vec![12]),
            mock_meta("model.layers.0.input_layernorm.weight", vec![12]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![8, 12]),
            mock_meta("model.layers.0.self_attn.k_proj.weight", vec![4, 12]),
            mock_meta("model.layers.0.self_attn.v_proj.weight", vec![4, 12]),
            mock_meta("model.layers.0.self_attn.o_proj.weight", vec![12, 8]),
            mock_meta("model.layers.0.post_attention_layernorm.weight", vec![12]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![16, 12]),
            mock_meta("model.layers.0.mlp.up_proj.weight", vec![16, 12]),
            mock_meta("model.layers.0.mlp.down_proj.weight", vec![12, 16]),
        ];
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "gemma",
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "intermediate_size": 16,
                "hidden_act": "gelu_pytorch_tanh",
                "max_position_embeddings": 8192,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": true,
                "attention_bias": false,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10_000.0
                }
            })),
        )
        .unwrap();
        assert_eq!(config.architecture, Architecture::Gemma);
        assert_eq!(config.full_attention_interval, 0);
        assert_eq!(config.rope_theta, 10_000.0);
        assert!(matches!(config.rope_scaling, RopeScaling::None));
        assert_eq!(config.attention_score_scale, 0.5);

        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        let attention = module
            .nodes
            .iter()
            .find_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .unwrap();
        assert_eq!(attention.window_size, 0);
        assert_eq!(attention.score_scale, 0.5);
        assert_eq!(attention.score_softcap, 0.0);

        let norms = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::Norm(norm) => Some(norm),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(norms.len(), 3);
        assert!(norms
            .iter()
            .all(|norm| norm.gamma_offset == 1.0 && norm.epsilon == 1e-6));
        assert!(norms.iter().any(|norm| {
            norm.gamma_name.as_deref() == Some("model.layers.0.post_attention_layernorm.weight")
        }));
        assert!(!norms.iter().any(|norm| {
            norm.gamma_name.as_deref().is_some_and(|name| {
                name.contains("pre_feedforward") || name.contains("post_feedforward")
            })
        }));

        let embed_scale = module
            .nodes
            .iter()
            .find_map(|node| match node.op {
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Scale(scale),
                }) => Some(scale),
                _ => None,
            })
            .unwrap();
        assert_eq!(embed_scale, 12.0f32.sqrt());
        assert_eq!(
            module
                .nodes
                .iter()
                .filter(|node| matches!(
                    node.op,
                    Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Gelu
                    })
                ))
                .count(),
            1
        );
        assert!(module.nodes.iter().any(|node| matches!(
            &node.op,
            Op::MatMul(MatMul {
                weight_name: Some(name),
                ..
            }) if name == "model.embed_tokens.weight"
        )));
    }

    #[test]
    fn gemma1_rejects_noncanonical_attention_and_rope_policies() {
        let metas = minimal_metas();
        for (field, value, expected) in [
            (
                "layer_types",
                serde_json::json!(["sliding_attention"]),
                "layer_types",
            ),
            (
                "use_bidirectional_attention",
                serde_json::json!(true),
                "bidirectional",
            ),
            ("sliding_window", serde_json::json!(4096), "sliding-window"),
            (
                "query_pre_attn_scalar",
                serde_json::json!(8),
                "query_pre_attn_scalar",
            ),
            (
                "attn_logit_softcapping",
                serde_json::json!(50),
                "softcapping",
            ),
            (
                "rope_parameters",
                serde_json::json!({
                    "rope_type": "linear",
                    "rope_theta": 10_000.0,
                    "factor": 2.0
                }),
                "RoPE type",
            ),
            (
                "rope_parameters",
                serde_json::json!({
                    "rope_type": "default",
                    "rope_theta": 10_000.0,
                    "partial_rotary_factor": 0.5
                }),
                "partial rotary",
            ),
        ] {
            let mut config = serde_json::json!({
                "model_type": "gemma",
                "num_attention_heads": 4,
                "intermediate_size": 128,
            });
            config[field] = value;
            let error = ModelConfig::from_meta(&metas, Some(&config))
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{field}: {error}");
        }
    }

    #[test]
    fn gemma2_executes_explicit_heads_softcaps_norms_and_layer_policy() {
        let mut metas = vec![
            mock_meta("model.embed_tokens.weight", vec![20, 12]),
            mock_meta("model.norm.weight", vec![12]),
        ];
        for layer in 0..2 {
            let prefix = format!("model.layers.{layer}");
            metas.extend([
                mock_meta(&format!("{prefix}.input_layernorm.weight"), vec![12]),
                mock_meta(&format!("{prefix}.self_attn.q_proj.weight"), vec![8, 12]),
                mock_meta(&format!("{prefix}.self_attn.k_proj.weight"), vec![4, 12]),
                mock_meta(&format!("{prefix}.self_attn.v_proj.weight"), vec![4, 12]),
                mock_meta(&format!("{prefix}.self_attn.o_proj.weight"), vec![12, 8]),
                mock_meta(
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    vec![12],
                ),
                mock_meta(
                    &format!("{prefix}.pre_feedforward_layernorm.weight"),
                    vec![12],
                ),
                mock_meta(&format!("{prefix}.mlp.gate_proj.weight"), vec![16, 12]),
                mock_meta(&format!("{prefix}.mlp.up_proj.weight"), vec![16, 12]),
                mock_meta(&format!("{prefix}.mlp.down_proj.weight"), vec![12, 16]),
                mock_meta(
                    &format!("{prefix}.post_feedforward_layernorm.weight"),
                    vec![12],
                ),
            ]);
        }
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "gemma2",
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "intermediate_size": 16,
                "hidden_activation": "gelu_pytorch_tanh",
                "sliding_window": 4,
                "query_pre_attn_scalar": 16,
                "attn_logit_softcapping": 50.0,
                "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": true,
                "layer_types": ["sliding_attention", "full_attention"]
            })),
        )
        .unwrap();
        assert_eq!(config.head_dim, 4);
        assert_eq!(config.attention_score_scale, 0.25);

        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        let attention = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(attention.len(), 2);
        assert_eq!(attention[0].window_size, 4);
        assert_eq!(attention[1].window_size, 0);
        assert!(attention
            .iter()
            .all(|op| op.head_dim == 4 && op.score_scale == 0.25 && op.score_softcap == 50.0));

        let q_projection = module
            .nodes
            .iter()
            .find_map(|node| match &node.op {
                Op::MatMul(matmul)
                    if matmul
                        .weight_name
                        .as_deref()
                        .is_some_and(|name| name.ends_with("self_attn.q_proj.weight")) =>
                {
                    Some(matmul)
                }
                _ => None,
            })
            .unwrap();
        assert_eq!((q_projection.n, q_projection.k), (8, 12));
        let norms = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::Norm(norm) => Some(norm),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(norms.len(), 9);
        assert!(norms
            .iter()
            .all(|norm| norm.gamma_offset == 1.0 && norm.epsilon == 1e-6));
        for suffix in [
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            assert!(norms.iter().any(|norm| {
                norm.gamma_name
                    .as_deref()
                    .is_some_and(|name| name.ends_with(suffix))
            }));
        }
        assert!(module.nodes.iter().any(|node| {
            matches!(
                node.op,
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Scale(_)
                })
            )
        }));
        assert!(module.nodes.iter().any(|node| {
            matches!(
                node.op,
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::SoftCap(30.0)
                })
            )
        }));
        assert_eq!(
            module
                .nodes
                .iter()
                .filter(|node| matches!(
                    node.op,
                    Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Gelu
                    })
                ))
                .count(),
            2
        );
    }

    #[test]
    fn gemma3_text_executes_six_layer_policy_qk_norm_and_per_layer_rope() {
        let mut metas = vec![
            mock_meta("model.embed_tokens.weight", vec![20, 12]),
            mock_meta("model.norm.weight", vec![12]),
        ];
        for layer in 0..6 {
            let prefix = format!("model.layers.{layer}");
            metas.extend([
                mock_meta(&format!("{prefix}.input_layernorm.weight"), vec![12]),
                mock_meta(&format!("{prefix}.self_attn.q_proj.weight"), vec![8, 12]),
                mock_meta(&format!("{prefix}.self_attn.k_proj.weight"), vec![4, 12]),
                mock_meta(&format!("{prefix}.self_attn.v_proj.weight"), vec![4, 12]),
                mock_meta(&format!("{prefix}.self_attn.o_proj.weight"), vec![12, 8]),
                mock_meta(&format!("{prefix}.self_attn.q_norm.weight"), vec![4]),
                mock_meta(&format!("{prefix}.self_attn.k_norm.weight"), vec![4]),
                mock_meta(
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    vec![12],
                ),
                mock_meta(
                    &format!("{prefix}.pre_feedforward_layernorm.weight"),
                    vec![12],
                ),
                mock_meta(&format!("{prefix}.mlp.gate_proj.weight"), vec![16, 12]),
                mock_meta(&format!("{prefix}.mlp.up_proj.weight"), vec![16, 12]),
                mock_meta(&format!("{prefix}.mlp.down_proj.weight"), vec![12, 16]),
                mock_meta(
                    &format!("{prefix}.post_feedforward_layernorm.weight"),
                    vec![12],
                ),
            ]);
        }
        let config = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "gemma3_text",
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "intermediate_size": 16,
                "hidden_activation": "gelu_pytorch_tanh",
                "sliding_window": 512,
                "sliding_window_pattern": 6,
                "query_pre_attn_scalar": 16,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": true,
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention"
                ],
                "rope_parameters": {
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 10_000.0
                    },
                    "full_attention": {
                        "rope_type": "linear",
                        "rope_theta": 1_000_000.0,
                        "factor": 8.0
                    }
                }
            })),
        )
        .unwrap();
        assert!(config.attention_qk_norm);
        assert_eq!(config.full_attention_interval, 6);
        assert_eq!(config.rope_theta, 10_000.0);
        assert_eq!(config.full_attention_rope_theta, Some(1_000_000.0));
        assert!(matches!(
            config.full_attention_rope_scaling,
            RopeScaling::Linear(LinearRopeScaling { factor: 8.0 })
        ));

        let module = build_model_ir(&config, &metas).unwrap();
        module.validate_ssa().unwrap();
        let attention = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(attention.len(), 6);
        assert!(attention[..5]
            .iter()
            .all(|attention| attention.window_size == 512));
        assert_eq!(attention[5].window_size, 0);

        let ropes = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::RotaryPositionEmbedding(rope) => Some(rope),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(ropes.len(), 12);
        assert!(ropes[..10]
            .iter()
            .all(|rope| rope.rope_theta == 10_000.0 && matches!(rope.scaling, RopeScaling::None)));
        assert!(ropes[10..].iter().all(|rope| {
            rope.rope_theta == 1_000_000.0
                && matches!(
                    rope.scaling,
                    RopeScaling::Linear(LinearRopeScaling { factor: 8.0 })
                )
        }));

        let qk_norms = module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Op::Norm(norm)
                    if norm.gamma_name.as_deref().is_some_and(|name| {
                        name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight")
                    }) =>
                {
                    Some(norm)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(qk_norms.len(), 12);
        assert!(qk_norms
            .iter()
            .all(|norm| norm.normalized_shape == vec![4] && norm.gamma_offset == 0.0));

        let embed_scale = module
            .nodes
            .iter()
            .find_map(|node| match node.op {
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Scale(scale),
                }) => Some(scale),
                _ => None,
            })
            .unwrap();
        assert_eq!(embed_scale, half::bf16::from_f32(12.0f32.sqrt()).to_f32());
    }

    #[test]
    fn gemma3_multimodal_and_noncanonical_text_configs_fail_closed() {
        let metas = minimal_metas();
        let multimodal = ModelConfig::from_meta(
            &metas,
            Some(&serde_json::json!({
                "model_type": "gemma3",
                "text_config": {"model_type": "gemma3_text"}
            })),
        )
        .unwrap_err()
        .to_string();
        assert!(multimodal.contains("gemma3"));
        assert!(multimodal.contains("refusing to compile it as Llama"));

        for (field, value, expected) in [
            (
                "use_bidirectional_attention",
                serde_json::json!(true),
                "bidirectional attention",
            ),
            (
                "layer_types",
                serde_json::json!(["full_attention"]),
                "layer_types policy",
            ),
        ] {
            let mut config = serde_json::json!({
                "model_type": "gemma3_text",
                "num_attention_heads": 4,
                "head_dim": 16,
                "intermediate_size": 128,
                "sliding_window_pattern": 6
            });
            config[field] = value;
            let error = ModelConfig::from_meta(&metas, Some(&config))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(expected),
                "{field} returned unexpected error: {error}"
            );
        }
    }

    #[test]
    fn gemma3_legacy_rope_fields_map_to_local_and_global_schedules() {
        let config = ModelConfig::from_meta(
            &minimal_metas(),
            Some(&serde_json::json!({
                "model_type": "gemma3_text",
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "intermediate_size": 128,
                "rope_local_base_freq": 10_000,
                "rope_theta": 1_000_000,
                "rope_scaling": null,
                "sliding_window": 512,
                "sliding_window_pattern": 6
            })),
        )
        .unwrap();
        assert_eq!(config.rope_theta, 10_000.0);
        assert!(matches!(config.rope_scaling, RopeScaling::None));
        assert_eq!(config.full_attention_rope_theta, Some(1_000_000.0));
        assert!(matches!(
            config.full_attention_rope_scaling,
            RopeScaling::None
        ));
        assert_eq!(config.full_attention_interval, 6);
    }

    /// Llama / Mistral / Qwen / Gemma share the gated MLP path. Verify
    /// each emits gate_proj + up_proj + down_proj.
    #[test]
    fn gated_archs_emit_gate_up_down() {
        for arch in [
            Architecture::Llama,
            Architecture::Mistral,
            Architecture::Qwen,
            Architecture::Gemma,
        ] {
            let config = ModelConfig {
                architecture: arch,
                vocab_size: 100,
                hidden_size: 32,
                num_layers: 1,
                num_heads: 4,
                num_kv_heads: 4,
                head_dim: 8,
                intermediate_size: 64,
                max_position_embeddings: 128,
                rms_norm_eps: 1e-5,
                sliding_window: 0,
                full_attention_interval: 2,
                attention_score_scale: 8.0f32.sqrt().recip(),
                attention_score_softcap: 0.0,
                final_logit_softcap: 0.0,
                attention_bias: false,
                attention_qk_norm: false,
                rope_theta: 10000.0,
                rope_scaling: RopeScaling::None,
                full_attention_rope_theta: None,
                full_attention_rope_scaling: RopeScaling::None,
                tie_word_embeddings: false,
            };
            let module = build_model_ir(&config, &[]).unwrap();
            module.validate_ssa().unwrap();
            let names: Vec<String> = module
                .nodes
                .iter()
                .filter_map(|n| match &n.op {
                    Op::MatMul(m) => m.weight_name.clone(),
                    _ => None,
                })
                .collect();
            for needle in [
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                assert!(
                    names.iter().any(|n| n.ends_with(needle)),
                    "{:?}: expected {} in IR, got {:?}",
                    arch,
                    needle,
                    names
                );
            }
            let gate_activation_is_adjacent = module.nodes.windows(2).any(|pair| {
                let (Op::MatMul(gate), Op::Elementwise(activation)) = (&pair[0].op, &pair[1].op)
                else {
                    return false;
                };
                gate.weight_name
                    .as_deref()
                    .is_some_and(|name| name.ends_with("mlp.gate_proj.weight"))
                    && matches!(
                        activation.expr,
                        ElementwiseExpr::Silu | ElementwiseExpr::Gelu
                    )
                    && pair[0].outputs.first() == pair[1].inputs.first()
            });
            assert!(
                gate_activation_is_adjacent,
                "{arch:?}: gate projection must be adjacent to its activation for executable fusion"
            );
            let shared_qkv_is_adjacent = module.nodes.windows(3).any(|triple| {
                let [Op::MatMul(q), Op::MatMul(k), Op::MatMul(v)] =
                    [&triple[0].op, &triple[1].op, &triple[2].op]
                else {
                    return false;
                };
                let names = [
                    q.weight_name.as_deref(),
                    k.weight_name.as_deref(),
                    v.weight_name.as_deref(),
                ];
                names[0].is_some_and(|name| name.ends_with("self_attn.q_proj.weight"))
                    && names[1].is_some_and(|name| name.ends_with("self_attn.k_proj.weight"))
                    && names[2].is_some_and(|name| name.ends_with("self_attn.v_proj.weight"))
                    && triple[0].inputs == triple[1].inputs
                    && triple[1].inputs == triple[2].inputs
            });
            assert!(
                shared_qkv_is_adjacent,
                "{arch:?}: unbiased Q/K/V projections must remain adjacent with one shared activation"
            );
            let up_mul_is_adjacent = module.nodes.windows(2).any(|pair| {
                let (Op::MatMul(up), Op::Elementwise(mul)) = (&pair[0].op, &pair[1].op) else {
                    return false;
                };
                up.weight_name
                    .as_deref()
                    .is_some_and(|name| name.ends_with("mlp.up_proj.weight"))
                    && matches!(mul.expr, ElementwiseExpr::Mul)
                    && pair[0]
                        .outputs
                        .first()
                        .is_some_and(|output| pair[1].inputs.contains(output))
                    && pair[1].inputs.len() == 2
            });
            assert!(
                up_mul_is_adjacent,
                "{arch:?}: up projection must be adjacent to gated multiplication for executable fusion"
            );
            let projection_residuals = module
                .nodes
                .windows(2)
                .filter(|pair| {
                    let (Op::MatMul(projection), Op::Elementwise(add)) = (&pair[0].op, &pair[1].op)
                    else {
                        return false;
                    };
                    projection.weight_name.as_deref().is_some_and(|name| {
                        name.ends_with("self_attn.o_proj.weight")
                            || name.ends_with("mlp.down_proj.weight")
                    }) && matches!(add.expr, ElementwiseExpr::Add)
                        && pair[0]
                            .outputs
                            .first()
                            .is_some_and(|output| pair[1].inputs.contains(output))
                })
                .count();
            let expected_residual_fusions = if gemma_uses_post_norms(&config) { 0 } else { 2 };
            assert_eq!(
                projection_residuals, expected_residual_fusions,
                "{arch:?}: projection/residual adjacency must follow the architecture's post-norm topology"
            );
        }
    }

    /// SmolLM2/Phi/Gemma checkpoints tie the LM head to the embedding
    /// table — there is no `lm_head.weight` tensor. The IR's LM-head
    /// matmul must then read `model.embed_tokens.weight`.
    #[test]
    fn tied_lm_head_reads_embed_tokens() {
        let cfg_tied = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 8,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            full_attention_interval: 2,
            attention_score_scale: 8.0f32.sqrt().recip(),
            attention_score_softcap: 0.0,
            final_logit_softcap: 0.0,
            attention_bias: false,
            attention_qk_norm: false,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            full_attention_rope_theta: None,
            full_attention_rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
        };
        let module = build_model_ir(&cfg_tied, &[]).unwrap();
        let lm_head_weight = module
            .nodes
            .iter()
            .rev()
            .find_map(|n| match &n.op {
                Op::MatMul(m) if m.n == cfg_tied.vocab_size => m.weight_name.clone(),
                _ => None,
            })
            .expect("expected an LM-head MatMul");
        assert_eq!(lm_head_weight, "model.embed_tokens.weight");

        let mut cfg_untied = cfg_tied.clone();
        cfg_untied.tie_word_embeddings = false;
        let module = build_model_ir(&cfg_untied, &[]).unwrap();
        let lm_head_weight = module
            .nodes
            .iter()
            .rev()
            .find_map(|n| match &n.op {
                Op::MatMul(m) if m.n == cfg_untied.vocab_size => m.weight_name.clone(),
                _ => None,
            })
            .expect("expected an LM-head MatMul");
        assert_eq!(lm_head_weight, "lm_head.weight");
    }

    /// `tie_word_embeddings` defaults to "missing lm_head.weight" when
    /// config.json doesn't say. Belt-and-braces for older checkpoints.
    #[test]
    fn tie_default_inferred_from_metas() {
        let metas_untied = vec![
            mock_meta("model.embed_tokens.weight", vec![100, 32]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![32, 32]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![64, 32]),
            mock_meta("lm_head.weight", vec![100, 32]),
        ];
        let cfg = ModelConfig::from_meta(&metas_untied, None).unwrap();
        assert!(!cfg.tie_word_embeddings);

        let metas_tied = vec![
            mock_meta("model.embed_tokens.weight", vec![100, 32]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![32, 32]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![64, 32]),
        ];
        let cfg = ModelConfig::from_meta(&metas_tied, None).unwrap();
        assert!(cfg.tie_word_embeddings);
    }

    /// GQA (`num_kv_heads < num_heads`, as in Mistral / Llama-3 / Qwen2)
    /// should produce K/V projections sized to `num_kv_heads * head_dim`,
    /// not `num_heads * head_dim`. The compile path relies on this for
    /// the K/V weight shape match.
    #[test]
    fn gqa_kv_projection_uses_kv_heads() {
        let config = ModelConfig {
            architecture: Architecture::Mistral,
            vocab_size: 100,
            hidden_size: 64,
            num_layers: 1,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 128,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 4096,
            full_attention_interval: 2,
            attention_score_scale: 8.0f32.sqrt().recip(),
            attention_score_softcap: 0.0,
            final_logit_softcap: 0.0,
            attention_bias: false,
            attention_qk_norm: false,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            full_attention_rope_theta: None,
            full_attention_rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
        };
        let head_dim = config.hidden_size / config.num_heads;
        let kv_dim = config.num_kv_heads * head_dim;
        let module = build_model_ir(&config, &[]).unwrap();
        let kv: Vec<&MatMul> = module
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                Op::MatMul(m) => m
                    .weight_name
                    .as_deref()
                    .filter(|s| s.contains("k_proj.weight") || s.contains("v_proj.weight"))
                    .map(|_| m),
                _ => None,
            })
            .collect();
        assert!(!kv.is_empty(), "no K/V projections found");
        for m in &kv {
            assert_eq!(
                m.n, kv_dim,
                "K/V projection should be sized to kv_dim={}, got {}",
                kv_dim, m.n
            );
        }
        let attention = module
            .nodes
            .iter()
            .find_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .expect("attention op");
        assert_eq!(
            attention.window_size, 4096,
            "Mistral must carry its local-attention window into executable IR"
        );
    }

    #[test]
    fn llama_does_not_inherit_sliding_window_config() {
        let config = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 64,
            num_layers: 1,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 128,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 4096,
            full_attention_interval: 2,
            attention_score_scale: 8.0f32.sqrt().recip(),
            attention_score_softcap: 0.0,
            final_logit_softcap: 0.0,
            attention_bias: false,
            attention_qk_norm: false,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            full_attention_rope_theta: None,
            full_attention_rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]).unwrap();
        let attention = module
            .nodes
            .iter()
            .find_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .expect("attention op");
        assert_eq!(attention.window_size, 0);
    }
}
