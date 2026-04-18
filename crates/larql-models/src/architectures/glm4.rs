//! GLM-4 architecture (GLM-Z1-9B and related models).
//!
//! Key differences from Llama:
//! - Fused gate+up projection: `mlp.gate_up_proj.weight` [2*intermediate, hidden]
//! - Attention Q/K/V bias terms
//! - Extra layer norms: `post_mlp_layernorm`, `post_self_attn_layernorm`

use crate::config::{ModelArchitecture, ModelConfig};

pub struct Glm4Arch {
    config: ModelConfig,
}

impl Glm4Arch {
    pub fn from_config(config: ModelConfig) -> Self {
        Self { config }
    }
}

impl ModelArchitecture for Glm4Arch {
    fn family(&self) -> &str {
        "glm4"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    // GLM4 fuses gate and up projections into a single tensor.
    fn ffn_fused_gate_up_key(&self, layer: usize) -> Option<String> {
        Some(format!(
            "{}mlp.gate_up_proj.weight",
            self.layer_prefix(layer)
        ))
    }

    // GLM4 has attention bias on Q, K, V projections.
    fn attn_q_bias_key(&self, layer: usize) -> Option<String> {
        Some(format!(
            "{}self_attn.q_proj.bias",
            self.layer_prefix(layer)
        ))
    }

    fn attn_k_bias_key(&self, layer: usize) -> Option<String> {
        Some(format!(
            "{}self_attn.k_proj.bias",
            self.layer_prefix(layer)
        ))
    }

    fn attn_v_bias_key(&self, layer: usize) -> Option<String> {
        Some(format!(
            "{}self_attn.v_proj.bias",
            self.layer_prefix(layer)
        ))
    }
}
