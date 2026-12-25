//! LoRA (Low-Rank Adaptation) support for ARIA Transformer
//! Allows efficient fine-tuning with ~1% trainable parameters
#![allow(dead_code)]

use cudarc::driver::CudaSlice;
use half::f16;

/// LoRA configuration
#[derive(Clone, Debug)]
pub struct LoraConfig {
    pub rank: usize,          // LoRA rank (typically 8-16)
    pub alpha: f32,           // scaling factor (usually = rank)
    pub enabled: bool,
}

impl LoraConfig {
    pub fn new(rank: usize, alpha: f32) -> Self {
        if rank == 0 {
            eprintln!("[lora] LoraConfig::new: rank 0 requested — adapters are empty and contribute nothing");
        }
        // A NaN or negative alpha propagates into every adapter output through
        // scale(); reject it here rather than poisoning the forward pass.
        let alpha = if alpha.is_finite() && alpha >= 0.0 {
            alpha
        } else {
            eprintln!("[lora] LoraConfig::new: alpha {alpha} is not finite and non-negative; using rank ({rank})");
            rank as f32
        };
        LoraConfig {
            rank,
            alpha,
            enabled: true,
        }
    }

    pub fn scale(&self) -> f32 {
        if self.rank > 0 {
            let s = self.alpha / self.rank as f32;
            // Struct literals bypass `new`, so guard here too: a NaN scale would
            // spread NaN through every adapter output with no diagnostic.
            if s.is_finite() { s } else { 1.0 }
        } else {
            1.0
        }
    }
}

/// LoRA adapters for a single Transformer layer
/// Structure: output = W(x) + scale * B(A(x))
/// where W is frozen (base model), A and B are trainable adapters
#[derive(Clone)]
pub struct LayerLoraAdapters {
    // Attention Q,K,V projection adapters
    pub a_qkv: CudaSlice<f16>,  // [rank, d_model]
    pub b_qkv: CudaSlice<f16>,  // [3*d_model, rank]
    pub m_a_qkv: CudaSlice<f32>,
    pub v_a_qkv: CudaSlice<f32>,
    pub m_b_qkv: CudaSlice<f32>,
    pub v_b_qkv: CudaSlice<f32>,

    // Attention output projection adapters
    pub a_out: CudaSlice<f16>,  // [rank, d_model]
    pub b_out: CudaSlice<f16>,  // [d_model, rank]
    pub m_a_out: CudaSlice<f32>,
    pub v_a_out: CudaSlice<f32>,
    pub m_b_out: CudaSlice<f32>,
    pub v_b_out: CudaSlice<f32>,

    // FFN first layer adapters
    pub a_ff1: CudaSlice<f16>,  // [rank, d_model]
    pub b_ff1: CudaSlice<f16>,  // [ffn_dim, rank]
    pub m_a_ff1: CudaSlice<f32>,
    pub v_a_ff1: CudaSlice<f32>,
    pub m_b_ff1: CudaSlice<f32>,
    pub v_b_ff1: CudaSlice<f32>,

    // FFN second layer adapters
    pub a_ff2: CudaSlice<f16>,  // [rank, ffn_dim]
    pub b_ff2: CudaSlice<f16>,  // [d_model, rank]
    pub m_a_ff2: CudaSlice<f32>,
    pub v_a_ff2: CudaSlice<f32>,
    pub m_b_ff2: CudaSlice<f32>,
    pub v_b_ff2: CudaSlice<f32>,
}

/// Complete LoRA model - adapters for all layers
pub struct ModelLoraAdapters {
    pub layers: Vec<LayerLoraAdapters>,
    pub config: LoraConfig,
}

impl ModelLoraAdapters {
    pub fn num_params(&self, d_model: usize, ffn_dim: usize) -> usize {
        let rank = self.config.rank;

        // Per-layer:
        // QKV: rank*d_model + 3*d_model*rank
        // Out: rank*d_model + d_model*rank
        // FF1: rank*d_model + ffn_dim*rank
        // FF2: rank*ffn_dim + d_model*rank
        // This must match the allocations in init_kaiming_zeros exactly.
        let per_layer = rank * d_model + 3 * d_model * rank  // a_qkv + b_qkv
                      + rank * d_model + d_model * rank      // a_out + b_out
                      + rank * d_model + rank * ffn_dim      // ff1
                      + rank * ffn_dim + rank * d_model;     // ff2

        per_layer * self.layers.len()
    }
}

impl LayerLoraAdapters {
    /// Initialize LoRA adapters: A matrices with Kaiming uniform, B matrices with zeros
    pub fn init_kaiming_zeros(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        d_model: usize,
        ffn_dim: usize,
        rank: usize,
    ) -> Self {
        use rand::Rng;

        let mut rng = rand::thread_rng();

        // Kaiming uniform: scale = sqrt(6 / fan_in)
        // fan_in == 0 would make this infinite and silently upload inf/NaN
        // adapters to the device, where every GEMM using them would produce NaN.
        let kaiming_scale = |fan_in: usize| -> f32 {
            if fan_in == 0 {
                eprintln!("[lora] init_kaiming_zeros: fan_in is zero, Kaiming bound is undefined; using 1.0");
                1.0
            } else {
                (6.0 / fan_in as f32).sqrt()
            }
        };

        if rank == 0 {
            eprintln!("[lora] init_kaiming_zeros: rank 0 requested — adapters will be empty");
        }

        // A matrices: Kaiming uniform initialization
        let a_qkv_data: Vec<f32> = (0..rank * d_model)
            .map(|_| rng.gen_range(-1.0..1.0) * kaiming_scale(d_model))
            .collect();
        let a_out_data: Vec<f32> = (0..rank * d_model)
            .map(|_| rng.gen_range(-1.0..1.0) * kaiming_scale(d_model))
            .collect();
        let a_ff1_data: Vec<f32> = (0..rank * d_model)
            .map(|_| rng.gen_range(-1.0..1.0) * kaiming_scale(d_model))
            .collect();
        let a_ff2_data: Vec<f32> = (0..rank * ffn_dim)
            .map(|_| rng.gen_range(-1.0..1.0) * kaiming_scale(ffn_dim))
            .collect();

        // B matrices: zero initialization
        let b_qkv_data = vec![0.0f32; 3 * d_model * rank];
        let b_out_data = vec![0.0f32; d_model * rank];
        let b_ff1_data = vec![0.0f32; ffn_dim * rank];
        let b_ff2_data = vec![0.0f32; d_model * rank];

        // Convert to f16 and upload to GPU.
        // half::f16::from_f32 saturates an oversized value to ±inf and keeps
        // NaN as-is; either one would be uploaded verbatim and turn the first
        // forward pass into NaN with no diagnostic. Clamp and report instead.
        let to_f16 = |v: &[f32]| -> Vec<f16> {
            let mut clamped = 0usize;
            let out: Vec<f16> = v.iter().map(|&x| {
                let mut y = if x.is_nan() { 0.0 } else { x };
                if y > f16::MAX.to_f32() { y = f16::MAX.to_f32(); }
                if y < f16::MIN.to_f32() { y = f16::MIN.to_f32(); }
                if y != x { clamped += 1; }
                f16::from_f32(y)
            }).collect();
            if clamped > 0 {
                eprintln!("[lora] init_kaiming_zeros: clamped {clamped} non-finite or out-of-range value(s) before f16 upload");
            }
            out
        };
        let upload = |data: Vec<f16>| stream.clone_htod(&data).unwrap();

        // Adam moments (FP32): initialize to zero
        let zeros_f32 = |n: usize| vec![0.0f32; n];
        let upload_f32 = |data: Vec<f32>| stream.clone_htod(&data).unwrap();

        Self {
            a_qkv: upload(to_f16(&a_qkv_data)),
            b_qkv: upload(to_f16(&b_qkv_data)),
            m_a_qkv: upload_f32(zeros_f32(rank * d_model)),
            v_a_qkv: upload_f32(zeros_f32(rank * d_model)),
            m_b_qkv: upload_f32(zeros_f32(3 * d_model * rank)),
            v_b_qkv: upload_f32(zeros_f32(3 * d_model * rank)),

            a_out: upload(to_f16(&a_out_data)),
            b_out: upload(to_f16(&b_out_data)),
            m_a_out: upload_f32(zeros_f32(rank * d_model)),
            v_a_out: upload_f32(zeros_f32(rank * d_model)),
            m_b_out: upload_f32(zeros_f32(d_model * rank)),
            v_b_out: upload_f32(zeros_f32(d_model * rank)),

            a_ff1: upload(to_f16(&a_ff1_data)),
            b_ff1: upload(to_f16(&b_ff1_data)),
            m_a_ff1: upload_f32(zeros_f32(rank * d_model)),
            v_a_ff1: upload_f32(zeros_f32(rank * d_model)),
            m_b_ff1: upload_f32(zeros_f32(ffn_dim * rank)),
            v_b_ff1: upload_f32(zeros_f32(ffn_dim * rank)),

            a_ff2: upload(to_f16(&a_ff2_data)),
            b_ff2: upload(to_f16(&b_ff2_data)),
            m_a_ff2: upload_f32(zeros_f32(rank * ffn_dim)),
            v_a_ff2: upload_f32(zeros_f32(rank * ffn_dim)),
            m_b_ff2: upload_f32(zeros_f32(d_model * rank)),
            v_b_ff2: upload_f32(zeros_f32(d_model * rank)),
        }
    }
}
