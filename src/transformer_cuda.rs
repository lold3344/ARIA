#![allow(clippy::too_many_arguments, unused_variables, dead_code)]

use std::sync::Arc;
use std::fs;
use std::time::Instant;
use memmap2::Mmap;

use cudarc::driver::{CudaStream, CudaSlice, CudaModule, LaunchConfig, PushKernelArg, CudaGraph};
use cudarc::nvrtc::Ptx;
use cudarc::cublas::{CudaBlas, GemmConfig, Gemm, sys::cublasOperation_t};
use half::f16;
use rand::Rng;
use rand::seq::SliceRandom;

use crate::tokenizer::Tokenizer;
use crate::lora::{LoraConfig, LayerLoraAdapters};
use cudarc::driver::CudaContext;

// ─────────────────────────────────────────────────────────────
//  INT4 Quantization: 4-bit weight compression
// ─────────────────────────────────────────────────────────────

/// Quantize FP16 weights to INT4 with per-row scale factors
fn quantize_f16_to_int4(weights_f16: &[f16]) -> (Vec<u8>, Vec<f32>) {
    let len = weights_f16.len();

    // Per-channel: one scale per row (assume row-major)
    // For simplicity, we'll use single global scale
    let mut max_abs: f32 = 0.0;
    for &w in weights_f16 {
        let abs_val = w.to_f32().abs();
        if abs_val > max_abs {
            max_abs = abs_val;
        }
    }

    // Scale to INT4 range [-8, 7]
    let scale = max_abs / 7.0;
    let inv_scale = if scale > 1e-6 { 1.0 / scale } else { 0.0 };

    // Quantize: 2 weights per byte (4 bits each)
    let mut quantized = vec![0u8; len.div_ceil(2)];
    for i in 0..len {
        let val = (weights_f16[i].to_f32() * inv_scale).round() as i8;
        let clamped = val.clamp(-8, 7) as u8 & 0x0F;

        if i % 2 == 0 {
            quantized[i / 2] = clamped;
        } else {
            quantized[i / 2] |= clamped << 4;
        }
    }

    (quantized, vec![scale])
}

/// Dequantize INT4 back to FP16
fn dequantize_int4_to_f16(quantized: &[u8], scale: &[f32], len: usize) -> Vec<f16> {
    let s = scale[0];
    let mut result = vec![f16::ZERO; len];

    for i in 0..len {
        let quantized_val = if i % 2 == 0 {
            (quantized[i / 2] & 0x0F) as i8
        } else {
            ((quantized[i / 2] >> 4) & 0x0F) as i8
        };

        // Sign-extend 4-bit to 8-bit
        let signed_val = if quantized_val > 7 {
            quantized_val - 16
        } else {
            quantized_val
        } as i32 as f32;

        result[i] = f16::from_f32(signed_val * s);
    }

    result
}

struct GpuContext {
    ctx:    Arc<cudarc::driver::CudaContext>,
    stream: Arc<CudaStream>,
    blas:   CudaBlas,
}
impl GpuContext {
    fn try_init() -> Option<Self> {
        let ctx    = CudaContext::new(0).ok()?;
        let stream = ctx.new_stream().ok()?;
        let blas = CudaBlas::new(stream.clone()).ok()?;
        // Force FP16 Tensor Cores — prevents cuBLAS from silently falling back to TF32
        unsafe {
            cudarc::cublas::sys::cublasSetMathMode(
                *blas.handle(),
                cudarc::cublas::sys::cublasMath_t::CUBLAS_TENSOR_OP_MATH,
            );
        }
        println!("[GPU] CUDA device 0 — cuBLAS ready (FP16 Tensor Cores forced)");
        Some(GpuContext { ctx, stream, blas })
    }
}

// ─────────────────────────────────────────────────────────────
//  Constants
// ─────────────────────────────────────────────────────────────
const LEARNING_RATE:       f32   = 3e-4;
pub const MAX_TOKENS_PER_SEQ:  usize = 256;
pub const MIN_TOKENS_PER_SEQ:  usize = 6;
const PRETRAIN_EPOCHS:     usize = 5;
const PRETRAIN_BATCH_SIZE: usize = 512;
const MAX_SEQS_PER_EPOCH:  usize = 25_000_000;
const MICRO_BATCH_N:       usize = 4; // sequences processed simultaneously

const KERNEL_NAMES: &[&str] = &[
    "add_bias",
    "scale_f16", "scale_f32",
    "norm_reduce", "norm_reduce_f16", "clip_if_needed", "clip_if_needed_f16",
    "zero_float",
    "layer_norm_fwd", "layer_norm_bwd",
    "gelu_fwd", "gelu_bwd",
    "causal_softmax_fwd", "attn_softmax_bwd",
    "f16_to_f32", "f32_to_f16",
    // GPU training v2
    "embedding_pos_fwd", "qkv_split_heads", "heads_merge", "heads_split", "qkv_grad_merge",
    "add_inplace", "copy_f16", "zero_f16", "zero_f32",
    "mha_scores", "mha_context", "mha_dv", "mha_dattn", "mha_dq", "mha_dk",
    "softmax_ce_masked", "bias_grad_f16_to_f32", "layer_norm_bwd_v2",
    "adam_update_f16_from_f32", "adam_update_f32_from_f32", "adam_update_f32_from_f16",
    "embedding_bwd_f32", "pos_grad_add_f32",
    "f32_to_f16_2d", "zero_scalar_f32", "zero_i32",
    "add_f16_to_f32",
    // LN backward optimized (no atomicAdd contention)
    "layer_norm_bwd_dx", "ln_param_grad", "gelu_bwd_overwrite",
    // micro-batch variants
    "embedding_pos_fwd_nb", "qkv_split_heads_nb", "heads_merge_nb",
    "heads_split_nb", "qkv_grad_merge_nb", "pos_grad_add_f32_nb",
];

// ─────────────────────────────────────────────────────────────
//  KV-cache for autoregressive inference
// ─────────────────────────────────────────────────────────────
#[derive(Clone)]
pub struct KVCache {
    // k[layer] = flat Vec<f32> of shape [seq_len, d_model]
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub seq_len: usize,
}

impl KVCache {
    fn new(num_layers: usize) -> Self {
        Self { k: vec![vec![]; num_layers], v: vec![vec![]; num_layers], seq_len: 0 }
    }
}

// ─────────────────────────────────────────────────────────────
//  GPU function handles
// ─────────────────────────────────────────────────────────────
struct TrFns {
    add_bias:         cudarc::driver::CudaFunction,
    adam_f16:         cudarc::driver::CudaFunction,
    norm_reduce_f16:  cudarc::driver::CudaFunction,
    norm_reduce_f32:  cudarc::driver::CudaFunction,
    clip_f16:         cudarc::driver::CudaFunction,
    scale_f16:        cudarc::driver::CudaFunction,
    scale_f32:        cudarc::driver::CudaFunction,
    reduce_sum:       cudarc::driver::CudaFunction,
    layer_norm_fwd:   cudarc::driver::CudaFunction,
    layer_norm_bwd:   cudarc::driver::CudaFunction,
    gelu_fwd:         cudarc::driver::CudaFunction,
    gelu_bwd:         cudarc::driver::CudaFunction,
    causal_sfx:       cudarc::driver::CudaFunction,
    attn_sfx_bwd:     cudarc::driver::CudaFunction,
    f16_to_f32:       cudarc::driver::CudaFunction,
    f32_to_f16:       cudarc::driver::CudaFunction,
    // GPU training v2
    emb_pos_fwd:      cudarc::driver::CudaFunction,
    qkv_split:        cudarc::driver::CudaFunction,
    heads_merge:      cudarc::driver::CudaFunction,
    heads_split:      cudarc::driver::CudaFunction,
    qkv_grad_merge:   cudarc::driver::CudaFunction,
    add_inplace:      cudarc::driver::CudaFunction,
    copy_f16:         cudarc::driver::CudaFunction,
    zero_f16:         cudarc::driver::CudaFunction,
    zero_f32:         cudarc::driver::CudaFunction,
    mha_scores:       cudarc::driver::CudaFunction,
    mha_context:      cudarc::driver::CudaFunction,
    mha_dv:           cudarc::driver::CudaFunction,
    mha_dattn:        cudarc::driver::CudaFunction,
    mha_dq:           cudarc::driver::CudaFunction,
    mha_dk:           cudarc::driver::CudaFunction,
    ce_masked:        cudarc::driver::CudaFunction,
    bias_grad:        cudarc::driver::CudaFunction,
    ln_bwd_v2:        cudarc::driver::CudaFunction,
    adam_f16_f32:    cudarc::driver::CudaFunction,
    adam_f32_f32:    cudarc::driver::CudaFunction,
    // f16 grad → f32 master weight. The four weight matrices of every layer
    // accumulate their gradients in f16 GEMM buffers, so they need this kernel.
    adam_f32_f16:    cudarc::driver::CudaFunction,
    zero_i32:        cudarc::driver::CudaFunction,
    emb_bwd_f32:      cudarc::driver::CudaFunction,
    pos_grad_f32:     cudarc::driver::CudaFunction,
    f32_to_f16_2d:    cudarc::driver::CudaFunction,
    zero_scalar_f32:  cudarc::driver::CudaFunction,
    add_f16_to_f32:   cudarc::driver::CudaFunction,
    // LN backward optimized
    ln_bwd_dx:        cudarc::driver::CudaFunction,
    ln_param_grad:    cudarc::driver::CudaFunction,
    gelu_bwd_ow:      cudarc::driver::CudaFunction,
    // micro-batch variants
    emb_pos_fwd_nb:   cudarc::driver::CudaFunction,
    qkv_split_nb:     cudarc::driver::CudaFunction,
    heads_merge_nb:   cudarc::driver::CudaFunction,
    heads_split_nb:   cudarc::driver::CudaFunction,
    qkv_grad_merge_nb: cudarc::driver::CudaFunction,
    pos_grad_f32_nb:  cudarc::driver::CudaFunction,
}

// ─────────────────────────────────────────────────────────────
//  GPU training v2: gradient buffers per layer
// ─────────────────────────────────────────────────────────────
struct GpuLayerGrad {
    g_w_qkv: CudaSlice<f16>, // [D, 3D] f16 — cuBLAS GEMM accumulation
    g_w_out: CudaSlice<f16>,
    g_w_ff1: CudaSlice<f16>,
    g_w_ff2: CudaSlice<f16>,
    g_b_qkv: CudaSlice<f32>, // [3D] f32 — bias_grad kernel
    g_b_out: CudaSlice<f32>,
    g_b_ff1: CudaSlice<f32>,
    g_b_ff2: CudaSlice<f32>,
    g_ln1_g: CudaSlice<f32>,
    g_ln1_b: CudaSlice<f32>,
    g_ln2_g: CudaSlice<f32>,
    g_ln2_b: CudaSlice<f32>,
}

// ─────────────────────────────────────────────────────────────
//  GPU training v2: per-layer activation cache for backward
// ─────────────────────────────────────────────────────────────
struct GpuLayerActs {
    x_pre:    CudaSlice<f16>, // [max_T, D]
    xn1:      CudaSlice<f16>,
    ln1_mean: CudaSlice<f32>, // [max_T]
    ln1_rstd: CudaSlice<f32>,
    qkv:      CudaSlice<f16>, // [max_T, 3D]
    q:        CudaSlice<f16>, // [H, max_T, dh]
    k:        CudaSlice<f16>,
    v:        CudaSlice<f16>,
    scores:   CudaSlice<f16>, // [H, max_T, max_T] — after causal softmax (unused with FA)
    ctx:      CudaSlice<f16>, // [H, max_T, dh]
    lse:      CudaSlice<f32>, // [H, max_T] Flash Attention log-sum-exp
    attn_out: CudaSlice<f16>, // [max_T, D]
    x_mid:    CudaSlice<f16>,
    xn2:      CudaSlice<f16>,
    ln2_mean: CudaSlice<f32>,
    ln2_rstd: CudaSlice<f32>,
    ff1:      CudaSlice<f16>, // [max_T, ff]
    ff1_act:  CudaSlice<f16>,
}

// ─────────────────────────────────────────────────────────────
//  Per-layer weights + Adam moments (all FP16/FP32 on GPU)
// ─────────────────────────────────────────────────────────────
struct TransformerLayer {
    // Attention
    w_qkv: CudaSlice<f16>,  // [d_model, 3*d_model]
    b_qkv: CudaSlice<f16>,  // [3*d_model]
    w_out: CudaSlice<f16>,  // [d_model, d_model]
    b_out: CudaSlice<f16>,  // [d_model]
    // FFN
    w_ff1: CudaSlice<f16>,  // [d_model, ffn_dim]
    b_ff1: CudaSlice<f16>,  // [ffn_dim]
    w_ff2: CudaSlice<f16>,  // [ffn_dim, d_model]
    b_ff2: CudaSlice<f16>,  // [d_model]
    // LayerNorm 1 & 2
    ln1_g: CudaSlice<f16>, ln1_b: CudaSlice<f16>,
    ln2_g: CudaSlice<f16>, ln2_b: CudaSlice<f16>,
    // Adam moments (f32 for numerical stability)
    m_w_qkv: CudaSlice<f32>, v_w_qkv: CudaSlice<f32>,
    m_b_qkv: CudaSlice<f32>, v_b_qkv: CudaSlice<f32>,
    m_w_out:  CudaSlice<f32>, v_w_out:  CudaSlice<f32>,
    m_b_out:  CudaSlice<f32>, v_b_out:  CudaSlice<f32>,
    m_w_ff1:  CudaSlice<f32>, v_w_ff1:  CudaSlice<f32>,
    m_b_ff1:  CudaSlice<f32>, v_b_ff1:  CudaSlice<f32>,
    m_w_ff2:  CudaSlice<f32>, v_w_ff2:  CudaSlice<f32>,
    m_b_ff2:  CudaSlice<f32>, v_b_ff2:  CudaSlice<f32>,
    m_ln1_g:  CudaSlice<f32>, v_ln1_g:  CudaSlice<f32>,
    m_ln1_b:  CudaSlice<f32>, v_ln1_b:  CudaSlice<f32>,
    m_ln2_g:  CudaSlice<f32>, v_ln2_g:  CudaSlice<f32>,
    m_ln2_b:  CudaSlice<f32>, v_ln2_b:  CudaSlice<f32>,
    // LoRA adapters (optional, only if training with LoRA)
    lora: Option<Box<LayerLoraAdapters>>,

    // FP32 master copies for mixed-precision training stability
    w_qkv_master: CudaSlice<f32>,
    b_qkv_master: CudaSlice<f32>,
    w_out_master: CudaSlice<f32>,
    b_out_master: CudaSlice<f32>,
    w_ff1_master: CudaSlice<f32>,
    b_ff1_master: CudaSlice<f32>,
    w_ff2_master: CudaSlice<f32>,
    b_ff2_master: CudaSlice<f32>,
    ln1_g_master: CudaSlice<f32>, ln1_b_master: CudaSlice<f32>,
    ln2_g_master: CudaSlice<f32>, ln2_b_master: CudaSlice<f32>,
}

// ─────────────────────────────────────────────────────────────
//  Main model struct
// ─────────────────────────────────────────────────────────────
pub struct TransformerModel {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    blas:   CudaBlas,
    fns:    TrFns,

    // Token + positional embeddings (weight-tied with output)
    embed:     CudaSlice<f16>,  // [vocab, d_model]
    pos_embed: CudaSlice<f16>,  // [max_seq_len, d_model]
    // FP32 master copies for mixed-precision training stability
    embed_master: CudaSlice<f32>,
    pos_embed_master: CudaSlice<f32>,
    m_embed:   CudaSlice<f32>, v_embed: CudaSlice<f32>,
    m_pos:     CudaSlice<f32>, v_pos:   CudaSlice<f32>,

    layers: Vec<TransformerLayer>,

    // Final LayerNorm
    ln_f_g: CudaSlice<f16>, ln_f_b: CudaSlice<f16>,
    ln_f_g_master: CudaSlice<f32>, ln_f_b_master: CudaSlice<f32>,
    m_ln_f_g: CudaSlice<f32>, v_ln_f_g: CudaSlice<f32>,
    m_ln_f_b: CudaSlice<f32>, v_ln_f_b: CudaSlice<f32>,

    // Dimensions
    pub vocab_size:  usize,
    pub d_model:     usize,
    pub num_heads:   usize,
    pub num_layers:  usize,
    pub ffn_dim:     usize,
    pub max_seq_len: usize,
    head_dim: usize,

    // LoRA configuration (used during forward when adapters are enabled)
    pub lora_config: Option<LoraConfig>,

    // v3.5.1+ restored feature toggles
    pub int4_quantized: bool,
    pub gradient_checkpointing: bool,
    pub lora_backward_enabled: bool,

    adam_step: i32,

    // GPU training v2 buffers (allocated in new())
    grads:      Vec<GpuLayerGrad>,
    acts:       Vec<GpuLayerActs>,
    g_embed:    CudaSlice<f32>,  // [vocab, D]
    g_pos:      CudaSlice<f32>,  // [max_seq_len, D]
    g_embed_head_f16: CudaSlice<f16>, // [vocab, D] — tied output-head grad (f16 GEMM target)
    g_ln_f_g:   CudaSlice<f32>,
    g_ln_f_b:   CudaSlice<f32>,
    // Working buffers
    x_buf:      CudaSlice<f16>,  // [max_T, D]
    x_norm_buf: CudaSlice<f16>,  // [max_T, D]
    lnf_mean:   CudaSlice<f32>,  // [max_T]
    lnf_rstd:   CudaSlice<f32>,
    logits_buf: CudaSlice<f16>,  // [max_T, vocab]
    d_logits:   CudaSlice<f16>,  // [max_T, vocab]
    loss_acc:   CudaSlice<f32>,  // [1]
    grad_norm_sq:    CudaSlice<f32>,  // [1] — accumulated ||g||^2 across all params
    nonfinite_count: CudaSlice<i32>,  // [1] — elements the optimizer skipped this step (F-12)
    partial_norm_buf: CudaSlice<f32>, // scratch for norm_reduce per-block partials
    ids_buf:    CudaSlice<i32>,  // [MICRO_BATCH_N * max_seq_len]
    tgt_buf:    CudaSlice<i32>,  // [MICRO_BATCH_N * max_seq_len]
    msk_buf:    CudaSlice<f32>,  // [MICRO_BATCH_N * max_seq_len]
    dx_buf:     CudaSlice<f16>,  // [max_T, D] backward pass
    tmp_buf:    CudaSlice<f16>,  // [max_T, max(3D,ff)] temp
    lora_tmp:   CudaSlice<f16>,  // [max_T, rank] LoRA intermediate (A(x))
    dq_buf:     CudaSlice<f16>,  // [NH, max_T, dh]
    dk_buf:     CudaSlice<f16>,  // [NH, max_T, dh] — kept for old path
    dv_buf:     CudaSlice<f16>,  // [NH, max_T, dh] — kept for old path
    dk_f32_buf: CudaSlice<f32>,  // [NH, max_T, dh] — flash attn backward accumulate
    dv_f32_buf: CudaSlice<f32>,  // [NH, max_T, dh] — flash attn backward accumulate
    lse_buf:    CudaSlice<f32>,  // [NH, max_T]      — log-sum-exp from flash fwd
    d_attn_buf: CudaSlice<f16>,  // [H, max_T, max_T] — kept for old path (can remove later)
    d_ctx_buf:  CudaSlice<f16>,  // [H, max_T, dh]

    cuda_graph: Option<CudaGraph>,  // captured fwd+bwd graph for full micro-batches

    // Debug: source info for the last training batch (used to diagnose inf gradients).
    #[cfg(feature = "train_debug")]
    last_batch_sources: Vec<SeqSourceInfo>,
    #[cfg(feature = "train_debug")]
    last_batch_files: Vec<String>,
}

// ─────────────────────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────────────────────
// True Gaussian (Box-Muller) for proper Xavier/He init.
fn randn_gaussian(n: usize, scale: f32) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1: f32 = rng.gen::<f32>().max(1e-7);
        let u2: f32 = rng.gen::<f32>();
        let r = (-2.0 * u1.ln()).sqrt() * scale;
        let z0 = r * (2.0 * std::f32::consts::PI * u2).cos();
        let z1 = r * (2.0 * std::f32::consts::PI * u2).sin();
        out.push(z0);
        if out.len() < n { out.push(z1); }
    }
    out
}

// Keep old name as alias where needed; prefer randn_gaussian.
fn randn_f16(n: usize, scale: f32) -> Vec<f32> {
    randn_gaussian(n, scale)
}

fn zeros_f32_v(n: usize) -> Vec<f32> { vec![0.0f32; n] }
fn ones_f32_v(n: usize)  -> Vec<f32> { vec![1.0f32; n] }

fn to_f16(v: &[f32]) -> Vec<f16> { v.iter().map(|&x| f16::from_f32(x)).collect() }
fn from_f16(v: &[f16]) -> Vec<f32> { v.iter().map(|x| x.to_f32()).collect() }

// Zero-init f16 / f32 GPU buffer helpers (used by constructors / free_training_buffers)
fn z16(stream: &Arc<CudaStream>, n: usize) -> CudaSlice<f16> {
    upload_f16(stream, &zeros_f32_v(n))
}
fn zf32(stream: &Arc<CudaStream>, n: usize) -> CudaSlice<f32> {
    upload_f32(stream, &zeros_f32_v(n))
}

fn upload_f16(stream: &Arc<CudaStream>, data: &[f32]) -> CudaSlice<f16> {
    let h = to_f16(data);
    stream.clone_htod(&h).unwrap()
}
fn upload_f32(stream: &Arc<CudaStream>, data: &[f32]) -> CudaSlice<f32> {
    stream.clone_htod(data).unwrap()
}
fn download_f16(stream: &Arc<CudaStream>, buf: &CudaSlice<f16>) -> Vec<f32> {
    stream.synchronize().unwrap();
    let h: Vec<f16> = stream.clone_dtoh(buf).unwrap();
    from_f16(&h)
}
fn download_f32(stream: &Arc<CudaStream>, buf: &CudaSlice<f32>) -> Vec<f32> {
    stream.synchronize().unwrap();
    stream.clone_dtoh(buf).unwrap()
}
// ─────────────────────────────────────────────────────────────
//  GGUF helpers
// ─────────────────────────────────────────────────────────────

fn gguf_write_str(w: &mut impl std::io::Write, s: &str) -> anyhow::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn read_gguf_str(r: &mut impl std::io::Read) -> anyhow::Result<String> {
    let mut b = [0u8; 8]; r.read_exact(&mut b)?;
    let len = u64::from_le_bytes(b) as usize;
    let mut buf = vec![0u8; len]; r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn write_gguf_file(
    path: &str,
    tensors: &[(String, Vec<u8>, u32)],
    vocab_size: usize, d_model: usize, num_heads: usize,
    num_layers: usize, ffn_dim: usize, max_seq_len: usize,
    adam_step: i32, is_checkpoint: bool,
    tokenizer_json: Option<&str>,
) -> anyhow::Result<()> {
    use std::io::{BufWriter, Write as IoWrite, Seek};

    let file = fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);

    let kv_u32: &[(&str, u32)] = &[
        ("aria.vocab_size",           vocab_size as u32),
        ("aria.embedding_length",     d_model as u32),
        ("aria.attention.head_count", num_heads as u32),
        ("aria.block_count",          num_layers as u32),
        ("aria.feed_forward_length",  ffn_dim as u32),
        ("aria.context_length",       max_seq_len as u32),
    ];
    // 2 fixed strings + n u32s + adam_step(i32) + is_checkpoint(bool) + optional tokenizer(string)
    let n_kv = 2 + kv_u32.len() + 2 + tokenizer_json.map(|_| 1).unwrap_or(0);

    w.write_all(b"GGUF")?;
    w.write_all(&3u32.to_le_bytes())?;
    w.write_all(&(tensors.len() as u64).to_le_bytes())?;
    w.write_all(&(n_kv as u64).to_le_bytes())?;

    // fixed string KVs
    for (k, v) in [("general.architecture", "aria"), ("general.name", "ARIA")] {
        gguf_write_str(&mut w, k)?;
        w.write_all(&8u32.to_le_bytes())?;
        gguf_write_str(&mut w, v)?;
    }
    for (k, v) in kv_u32 {
        gguf_write_str(&mut w, k)?;
        w.write_all(&5u32.to_le_bytes())?;
        w.write_all(&v.to_le_bytes())?;
    }
    gguf_write_str(&mut w, "aria.adam_step")?;
    w.write_all(&4u32.to_le_bytes())?;
    w.write_all(&adam_step.to_le_bytes())?;
    gguf_write_str(&mut w, "aria.is_checkpoint")?;
    w.write_all(&7u32.to_le_bytes())?;
    w.write_all(&[is_checkpoint as u8])?;
    if let Some(json) = tokenizer_json {
        gguf_write_str(&mut w, "tokenizer.aria.data")?;
        w.write_all(&8u32.to_le_bytes())?;
        gguf_write_str(&mut w, json)?;
    }

    // tensor descriptors (offsets filled after we know sizes)
    let mut offsets = vec![0u64; tensors.len()];
    let mut cur_off = 0u64;
    for (i, (_, data, _)) in tensors.iter().enumerate() {
        offsets[i] = cur_off;
        let padded = (data.len() as u64).div_ceil(32) * 32;
        cur_off += padded;
    }

    for (i, (name, data, dtype)) in tensors.iter().enumerate() {
        gguf_write_str(&mut w, name)?;
        w.write_all(&1u32.to_le_bytes())?;              // n_dims
        w.write_all(&(data.len() as u64).to_le_bytes())?; // dim[0] in bytes — caller knows element count
        w.write_all(&dtype.to_le_bytes())?;
        w.write_all(&offsets[i].to_le_bytes())?;
    }

    // pad header to 32-byte alignment
    let pos = w.stream_position()?;
    let pad = (32 - pos % 32) % 32;
    w.write_all(&vec![0u8; pad as usize])?;

    // tensor data
    for (_, data, _) in tensors {
        w.write_all(data)?;
        let pad = (32 - data.len() % 32) % 32;
        w.write_all(&vec![0u8; pad])?;
    }

    w.flush()?;
    Ok(())
}

// Q4_0: blocks of 32 floats → 1 f16 scale + 16 bytes nibbles = 18 bytes/block
fn quantize_q4_0(data: &[f32]) -> Vec<u8> {
    const BLOCK: usize = 32;
    let n_blocks = data.len().div_ceil(BLOCK);
    let mut out = Vec::with_capacity(n_blocks * 18);

    for b in 0..n_blocks {
        let start = b * BLOCK;
        let end   = (start + BLOCK).min(data.len());
        let block = &data[start..end];

        let abs_max = block.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let scale = if abs_max > 0.0 { abs_max / 7.0 } else { 1.0 };
        let scale_f16 = f16::from_f32(scale);
        out.extend_from_slice(&scale_f16.to_bits().to_le_bytes());

        // quantize 32 values (or fewer at end, pad with 0)
        let mut nibbles = [0u8; 16];
        for i in 0..BLOCK {
            let val = if i < block.len() { block[i] } else { 0.0 };
            let q = ((val / scale).round() as i32 + 8).clamp(0, 15) as u8;
            if i % 2 == 0 { nibbles[i / 2]  = q; }
            else           { nibbles[i / 2] |= q << 4; }
        }
        out.extend_from_slice(&nibbles);
    }
    out
}

fn cfg1d(n: usize) -> LaunchConfig {
    let t = 256usize;
    LaunchConfig { grid_dim: (n.div_ceil(t) as u32, 1, 1), block_dim: (t as u32, 1, 1), shared_mem_bytes: 0 }
}
fn cfg_warp(rows: usize) -> LaunchConfig {
    let rp = 32usize;
    LaunchConfig {
        grid_dim: (1, rows.div_ceil(rp) as u32, 1),
        block_dim: (32, rp as u32, 1),
        shared_mem_bytes: (4 * rp) as u32,
    }
}
fn cfg_ln(rows: usize) -> LaunchConfig {
    // One block per row, 32 threads (one warp)
    LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn cfg_attn_sfx(bh: usize, t: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (bh as u32, t as u32, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn cfg_reduce(n: usize) -> LaunchConfig {
    let t = 256usize;
    LaunchConfig {
        grid_dim: (n.div_ceil(t) as u32, 1, 1),
        block_dim: (t as u32, 1, 1),
        shared_mem_bytes: (t * 4) as u32,
    }
}

// cuBLAS GEMM helper (column-major, same convention as model_cuda.rs)
// C[m,n] = alpha * A[m,k] @ B[k,n] + beta * C[m,n]
fn gemm(blas: &CudaBlas,
        a: &CudaSlice<f16>, b: &CudaSlice<f16>, c: &mut CudaSlice<f16>,
        m: usize, k: usize, n: usize,
        transa: bool, transb: bool,
        alpha: f16, beta: f16) {
    use cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
    if !transa && !transb {
        unsafe { blas.gemm(GemmConfig::<f16> {
            transa: CUBLAS_OP_N, transb: CUBLAS_OP_N,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: n as i32, ldb: k as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    } else if transa && !transb {
        unsafe { blas.gemm(GemmConfig::<f16> {
            transa: CUBLAS_OP_N, transb: CUBLAS_OP_T,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: n as i32, ldb: m as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    } else {
        unsafe { blas.gemm(GemmConfig::<f16> {
            transa: CUBLAS_OP_T, transb: CUBLAS_OP_N,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: k as i32, ldb: k as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    }
}

// f32 GEMM helper — same row-major convention as gemm()
fn gemm_f32(blas: &CudaBlas,
            a: &CudaSlice<f32>, b: &CudaSlice<f32>, c: &mut CudaSlice<f32>,
            m: usize, k: usize, n: usize,
            transa: bool, transb: bool,
            alpha: f32, beta: f32) {
    use cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
    if !transa && !transb {
        unsafe { blas.gemm(GemmConfig::<f32> {
            transa: CUBLAS_OP_N, transb: CUBLAS_OP_N,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: n as i32, ldb: k as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    } else if transa && !transb {
        unsafe { blas.gemm(GemmConfig::<f32> {
            transa: CUBLAS_OP_N, transb: CUBLAS_OP_T,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: n as i32, ldb: m as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    } else if !transa && transb {
        unsafe { blas.gemm(GemmConfig::<f32> {
            transa: CUBLAS_OP_T, transb: CUBLAS_OP_N,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: k as i32, ldb: k as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    } else {
        unsafe { blas.gemm(GemmConfig::<f32> {
            transa: CUBLAS_OP_T, transb: CUBLAS_OP_T,
            m: n as i32, n: m as i32, k: k as i32,
            alpha, lda: k as i32, ldb: m as i32, beta, ldc: n as i32,
        }, b, a, c).unwrap(); }
    }
}

// cuBLAS strided-batched GEMM (row-major convention, same as gemm())
// Computes C[b,m,n] = A[b,m,k] @ B[b,k,n]  (transb=false)
//              or    = A[b,m,k] @ B[b,n,k]^T (transb=true)
fn gemm_batched_f16(blas: &CudaBlas,
                    a: &CudaSlice<f16>, b: &CudaSlice<f16>, c: &mut CudaSlice<f16>,
                    batch: usize, m: usize, k: usize, n: usize,
                    transb: bool,
                    alpha: f16, beta: f16) {
    use cudarc::cublas::sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
    use cudarc::cublas::{StridedBatchedConfig, GemmConfig, Gemm};
    // Row-major A[m,k] @ B[k,n] ≡ col-major (B^T)[n,k] @ (A^T)[k,m] → C^T[n,m]
    // Swap roles: cuBLAS "a" = our B, cuBLAS "b" = our A; swap m↔n
    let (transa_op, lda, stride_a) = if transb {
        // our B is [n,k] in row-major → col-major it's [k,n] → CUBLAS_OP_T; lda = k (rows in col-major)
        (CUBLAS_OP_T, k as i32, (n * k) as i64)
    } else {
        // our B is [k,n] in row-major → col-major it's [n,k], no transpose; lda = n
        (CUBLAS_OP_N, n as i32, (k * n) as i64)
    };
    let cfg = StridedBatchedConfig::<f16> {
        gemm: GemmConfig {
            transa: transa_op,
            transb: CUBLAS_OP_N,
            m: n as i32, n: m as i32, k: k as i32,
            alpha,
            lda,
            ldb: k as i32,
            beta,
            ldc: n as i32,
        },
        stride_a,
        stride_b: (m * k) as i64,
        stride_c: (m * n) as i64,
        batch_size: batch as i32,
    };
    unsafe { blas.gemm_strided_batched(cfg, b, a, c).unwrap(); }
}

// ─────────────────────────────────────────────────────────────
//  Constructor helpers
// ─────────────────────────────────────────────────────────────
fn make_layer(stream: &Arc<CudaStream>, d: usize, num_layers: usize, ff: usize) -> TransformerLayer {
    // Depth-dependent residual scaling: 1/sqrt(2*L) on output projections.
    let depth_scale = (1.0f64 / ((2.0f64 * num_layers as f64).sqrt())) as f32;
    let s_qkv = (1.0 / (d as f64).sqrt()) as f32;
    let s_out = (1.0 / (d as f64).sqrt()) as f32 * depth_scale;
    let s_ff1 = (1.0 / (d as f64).sqrt()) as f32;
    let s_ff2 = (1.0 / (ff as f64).sqrt()) as f32 * depth_scale;

    macro_rules! up16 { ($data:expr) => { upload_f16(stream, &$data) } }
    macro_rules! up32 { ($data:expr) => { upload_f32(stream, &$data) } }

    let w_qkv_data = randn_f16(d * 3 * d, s_qkv);
    let b_qkv_data = zeros_f32_v(3 * d);
    let w_out_data = randn_f16(d * d, s_out);
    let b_out_data = zeros_f32_v(d);
    let w_ff1_data = randn_f16(d * ff, s_ff1);
    let b_ff1_data = zeros_f32_v(ff);
    let w_ff2_data = randn_f16(ff * d, s_ff2);
    let b_ff2_data = zeros_f32_v(d);
    let ln1_g_data = ones_f32_v(d);  let ln1_b_data = zeros_f32_v(d);
    let ln2_g_data = ones_f32_v(d);  let ln2_b_data = zeros_f32_v(d);

    TransformerLayer {
        w_qkv: up16!(w_qkv_data.clone()),
        b_qkv: up16!(b_qkv_data.clone()),
        w_out: up16!(w_out_data.clone()),
        b_out: up16!(b_out_data.clone()),
        w_ff1: up16!(w_ff1_data.clone()),
        b_ff1: up16!(b_ff1_data.clone()),
        w_ff2: up16!(w_ff2_data.clone()),
        b_ff2: up16!(b_ff2_data.clone()),
        ln1_g: up16!(ln1_g_data.clone()),  ln1_b: up16!(ln1_b_data.clone()),
        ln2_g: up16!(ln2_g_data.clone()),  ln2_b: up16!(ln2_b_data.clone()),
        // FP32 master copies mirror initial weights
        w_qkv_master: up32!(w_qkv_data),
        b_qkv_master: up32!(b_qkv_data),
        w_out_master: up32!(w_out_data),
        b_out_master: up32!(b_out_data),
        w_ff1_master: up32!(w_ff1_data),
        b_ff1_master: up32!(b_ff1_data),
        w_ff2_master: up32!(w_ff2_data),
        b_ff2_master: up32!(b_ff2_data),
        ln1_g_master: up32!(ln1_g_data), ln1_b_master: up32!(ln1_b_data),
        ln2_g_master: up32!(ln2_g_data), ln2_b_master: up32!(ln2_b_data),
        m_w_qkv: zf32(stream, d * 3 * d), v_w_qkv: zf32(stream, d * 3 * d),
        m_b_qkv: zf32(stream, 3 * d),     v_b_qkv: zf32(stream, 3 * d),
        m_w_out:  zf32(stream, d * d),    v_w_out:  zf32(stream, d * d),
        m_b_out:  zf32(stream, d),        v_b_out:  zf32(stream, d),
        m_w_ff1:  zf32(stream, d * ff),   v_w_ff1:  zf32(stream, d * ff),
        m_b_ff1:  zf32(stream, ff),       v_b_ff1:  zf32(stream, ff),
        m_w_ff2:  zf32(stream, ff * d),   v_w_ff2:  zf32(stream, ff * d),
        m_b_ff2:  zf32(stream, d),        v_b_ff2:  zf32(stream, d),
        m_ln1_g:  zf32(stream, d),        v_ln1_g:  zf32(stream, d),
        m_ln1_b:  zf32(stream, d),        v_ln1_b:  zf32(stream, d),
        m_ln2_g:  zf32(stream, d),        v_ln2_g:  zf32(stream, d),
        m_ln2_b:  zf32(stream, d),        v_ln2_b:  zf32(stream, d),
        lora: None,
    }
}

// ─────────────────────────────────────────────────────────────
//  v3.5.1: Helper functions for quantization, gradient checkpointing, LoRA backward
// ─────────────────────────────────────────────────────────────

/// Compute LoRA gradient: d_A = d_temp^T @ x,  d_B = d_adapter^T @ temp
/// where temp = x @ A^T and adapter = temp @ B^T
fn compute_lora_gradients(
    d_adapter: &[f16],      // [seq, out_dim] gradient w.r.t adapter output
    x: &[f16],              // [seq, in_dim] input
    temp: &[f16],           // [seq, rank] intermediate A(x)
    rank: usize,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> (Vec<f16>, Vec<f16>) {
    let mut d_a = vec![f16::ZERO; rank * in_dim];
    let mut d_b = vec![f16::ZERO; out_dim * rank];

    // d_A = x^T @ d_temp  [in_dim, seq] @ [seq, rank] → [in_dim, rank]
    for i in 0..in_dim {
        for r in 0..rank {
            let mut sum = 0.0f32;
            for t in 0..seq_len {
                sum += x[t * in_dim + i].to_f32() * d_adapter[t * rank + r].to_f32();
            }
            d_a[r * in_dim + i] = f16::from_f32(sum);
        }
    }

    // d_B = d_adapter^T @ temp  [out_dim, seq] @ [seq, rank] → [out_dim, rank]
    for o in 0..out_dim {
        for r in 0..rank {
            let mut sum = 0.0f32;
            for t in 0..seq_len {
                sum += d_adapter[t * out_dim + o].to_f32() * temp[t * rank + r].to_f32();
            }
            d_b[r * out_dim + o] = f16::from_f32(sum);
        }
    }

    (d_a, d_b)
}

// ─────────────────────────────────────────────────────────────
//  impl TransformerModel
// ─────────────────────────────────────────────────────────────
impl TransformerModel {
    pub fn new(vocab_size: usize, d_model: usize, num_heads: usize,
               num_layers: usize, ffn_dim: usize, max_seq_len: usize) -> Self {
        let gpu    = GpuContext::try_init().expect("No CUDA GPU found");
        let stream = gpu.stream;
        let blas   = gpu.blas;
        let ctx    = gpu.ctx;

        let out_dir  = env!("OUT_DIR");
        let ptx_path = std::path::PathBuf::from(out_dir).join("kernels.ptx");
        let ptx    = Ptx::from_file(&ptx_path);
        let module = ctx.load_module(ptx)
            .unwrap_or_else(|_| panic!("Failed to load kernels.ptx from {:?}", ptx_path));

        macro_rules! fn_ { ($name:expr) => { module.load_function($name).unwrap() } }
        let fns = TrFns {
            add_bias:        fn_!("add_bias"),
            adam_f16:        fn_!("adam_update_f16"),
            norm_reduce_f16: fn_!("norm_reduce_f16"),
            norm_reduce_f32: fn_!("norm_reduce"),
            clip_f16:        fn_!("clip_if_needed_f16"),
            scale_f16:       fn_!("scale_f16"),
            scale_f32:       fn_!("scale_f32"),
            reduce_sum:      fn_!("reduce_sum"),
            layer_norm_fwd:  fn_!("layer_norm_fwd"),
            layer_norm_bwd:  fn_!("layer_norm_bwd"),
            gelu_fwd:        fn_!("gelu_fwd"),
            gelu_bwd:        fn_!("gelu_bwd"),
            causal_sfx:      fn_!("causal_softmax_fwd"),
            attn_sfx_bwd:    fn_!("attn_softmax_bwd"),
            f16_to_f32:      fn_!("f16_to_f32"),
            f32_to_f16:      fn_!("f32_to_f16"),
            emb_pos_fwd:     fn_!("embedding_pos_fwd"),
            qkv_split:       fn_!("qkv_split_heads"),
            heads_merge:     fn_!("heads_merge"),
            heads_split:     fn_!("heads_split"),
            qkv_grad_merge:  fn_!("qkv_grad_merge"),
            add_inplace:     fn_!("add_inplace"),
            copy_f16:        fn_!("copy_f16"),
            zero_f16:        fn_!("zero_f16"),
            zero_f32:        fn_!("zero_f32"),
            mha_scores:      fn_!("mha_scores"),
            mha_context:     fn_!("mha_context"),
            mha_dv:          fn_!("mha_dv"),
            mha_dattn:       fn_!("mha_dattn"),
            mha_dq:          fn_!("mha_dq"),
            mha_dk:          fn_!("mha_dk"),
            ce_masked:       fn_!("softmax_ce_masked"),
            bias_grad:       fn_!("bias_grad_f16_to_f32"),
            ln_bwd_v2:       fn_!("layer_norm_bwd_v2"),
            adam_f16_f32:    fn_!("adam_update_f16_from_f32"),
            adam_f32_f32:    fn_!("adam_update_f32_from_f32"),
            adam_f32_f16:    fn_!("adam_update_f32_from_f16"),
            zero_i32:        fn_!("zero_i32"),
            emb_bwd_f32:     fn_!("embedding_bwd_f32"),
            pos_grad_f32:    fn_!("pos_grad_add_f32"),
            f32_to_f16_2d:   fn_!("f32_to_f16_2d"),
            zero_scalar_f32: fn_!("zero_scalar_f32"),
            add_f16_to_f32:  fn_!("add_f16_to_f32"),
            ln_bwd_dx:       fn_!("layer_norm_bwd_dx"),
            ln_param_grad:   fn_!("ln_param_grad"),
            gelu_bwd_ow:     fn_!("gelu_bwd_overwrite"),
            emb_pos_fwd_nb:  fn_!("embedding_pos_fwd_nb"),
            qkv_split_nb:    fn_!("qkv_split_heads_nb"),
            heads_merge_nb:  fn_!("heads_merge_nb"),
            heads_split_nb:  fn_!("heads_split_nb"),
            qkv_grad_merge_nb: fn_!("qkv_grad_merge_nb"),
            pos_grad_f32_nb: fn_!("pos_grad_add_f32_nb"),
        };

        let head_dim = d_model / num_heads;
        let se = (2.0 / d_model as f64).sqrt() as f32;
        let sp = (1.0 / d_model as f64).sqrt() as f32;

        // Positional embedding: sinusoidal init
        let mut pos_data = vec![f16::ZERO; max_seq_len * d_model];
        for pos in 0..max_seq_len {
            for i in 0..d_model {
                let angle = pos as f32 / (10000f32).powf(2.0 * (i / 2) as f32 / d_model as f32);
                pos_data[pos * d_model + i] = f16::from_f32(if i % 2 == 0 { angle.sin() } else { angle.cos() });
            }
        }

        macro_rules! up16 { ($d:expr) => { upload_f16(&stream, &$d) } }
        macro_rules! up32 { ($d:expr) => { upload_f32(&stream, &$d) } }

        let embed_data     = randn_f16(vocab_size * d_model, se);
        let pos_embed_data = from_f16(&pos_data);
        let embed     = up16!(embed_data.clone());
        let pos_embed = up16!(pos_embed_data.clone());
        let embed_master     = up32!(embed_data);
        let pos_embed_master = up32!(pos_embed_data);

        let layers: Vec<TransformerLayer> = (0..num_layers)
            .map(|_| make_layer(&stream, d_model, num_layers, ffn_dim))
            .collect();

        // param count
        let p_embed = vocab_size * d_model;
        let p_pos   = max_seq_len * d_model;
        let p_layer = 3*d_model*d_model + 3*d_model   // qkv
                    + d_model*d_model + d_model          // out
                    + d_model*ffn_dim + ffn_dim           // ff1
                    + ffn_dim*d_model + d_model           // ff2
                    + 4 * d_model;                        // ln1 + ln2
        let total = p_embed + p_pos + num_layers * p_layer + 2 * d_model;

        println!("================================");
        println!("       ARIA  Transformer        ");
        println!("================================");
        println!("  Vocab:   {}", vocab_size);
        println!("  d_model: {}", d_model);
        println!("  Heads:   {}", num_heads);
        println!("  Layers:  {}", num_layers);
        println!("  FFN:     {}", ffn_dim);
        println!("  SeqLen:  {}", max_seq_len);
        println!("  Params:  ~{:.1}M", total as f32 / 1e6);
        println!("================================");

        let m_embed  = zf32(&stream, vocab_size * d_model);
        let v_embed  = zf32(&stream, vocab_size * d_model);
        let m_pos    = zf32(&stream, max_seq_len * d_model);
        let v_pos    = zf32(&stream, max_seq_len * d_model);
        let ln_f_g_data = ones_f32_v(d_model);
        let ln_f_b_data = zeros_f32_v(d_model);
        let ln_f_g   = up16!(ln_f_g_data.clone());
        let ln_f_b   = up16!(ln_f_b_data.clone());
        let ln_f_g_master = up32!(ln_f_g_data);
        let ln_f_b_master = up32!(ln_f_b_data);
        let m_ln_f_g = zf32(&stream, d_model); let v_ln_f_g = zf32(&stream, d_model);
        let m_ln_f_b = zf32(&stream, d_model); let v_ln_f_b = zf32(&stream, d_model);

        // ── GPU training v2 buffers ──────────────────────────────
        let mt = max_seq_len;  // Use full max_seq_len for buffer allocation
        let mbn = MICRO_BATCH_N;
        macro_rules! z16m { ($n:expr) => { z16(&stream, $n) } }
        macro_rules! zf32 { ($n:expr) => { zf32(&stream, $n) } }
        macro_rules! zi32 { ($n:expr) => { stream.clone_htod(&vec![0i32; $n]).unwrap() } }

        let grads: Vec<GpuLayerGrad> = (0..num_layers).map(|_| GpuLayerGrad {
            g_w_qkv: z16m!(d_model * 3 * d_model),
            g_w_out: z16m!(d_model * d_model),
            g_w_ff1: z16m!(d_model * ffn_dim),
            g_w_ff2: z16m!(ffn_dim * d_model),
            g_b_qkv: zf32!(3 * d_model),
            g_b_out: zf32!(d_model),
            g_b_ff1: zf32!(ffn_dim),
            g_b_ff2: zf32!(d_model),
            g_ln1_g: zf32!(d_model),
            g_ln1_b: zf32!(d_model),
            g_ln2_g: zf32!(d_model),
            g_ln2_b: zf32!(d_model),
        }).collect();

        // Activation buffers sized for micro-batch: N sequences in parallel
        let acts: Vec<GpuLayerActs> = (0..num_layers).map(|_| GpuLayerActs {
            x_pre:    z16m!(mbn * mt * d_model),
            xn1:      z16m!(mbn * mt * d_model),
            ln1_mean: zf32!(mbn * mt),
            ln1_rstd: zf32!(mbn * mt),
            qkv:      z16m!(mbn * mt * 3 * d_model),
            q:        z16m!(mbn * num_heads * mt * head_dim),
            k:        z16m!(mbn * num_heads * mt * head_dim),
            v:        z16m!(mbn * num_heads * mt * head_dim),
            scores:   z16m!(mbn * num_heads * mt * mt),
            ctx:      z16m!(mbn * num_heads * mt * head_dim),
            lse:      zf32!(mbn * num_heads * mt),
            attn_out: z16m!(mbn * mt * d_model),
            x_mid:    z16m!(mbn * mt * d_model),
            xn2:      z16m!(mbn * mt * d_model),
            ln2_mean: zf32!(mbn * mt),
            ln2_rstd: zf32!(mbn * mt),
            ff1:      z16m!(mbn * mt * ffn_dim),
            ff1_act:  z16m!(mbn * mt * ffn_dim),
        }).collect();

        let max_3d_ff = (3 * d_model).max(ffn_dim);
        Self {
            stream: stream.clone(), module, blas, fns,
            embed, pos_embed,
            embed_master, pos_embed_master,
            m_embed, v_embed, m_pos, v_pos,
            layers,
            ln_f_g, ln_f_b,
            ln_f_g_master, ln_f_b_master,
            m_ln_f_g, v_ln_f_g, m_ln_f_b, v_ln_f_b,
            vocab_size, d_model, num_heads, num_layers, ffn_dim, max_seq_len, head_dim,
            adam_step: 0,
            grads,
            acts,
            g_embed:      zf32!(vocab_size * d_model),
            g_pos:        zf32!(max_seq_len * d_model),
            g_embed_head_f16: z16m!(vocab_size * d_model),
            g_ln_f_g:     zf32!(d_model),
            g_ln_f_b:     zf32!(d_model),
            x_buf:        z16m!(mbn * mt * d_model),
            x_norm_buf:   z16m!(mbn * mt * d_model),
            lnf_mean:     zf32!(mbn * mt),
            lnf_rstd:     zf32!(mbn * mt),
            logits_buf:   z16m!(mbn * mt * vocab_size),
            d_logits:     z16m!(mbn * mt * vocab_size),
            loss_acc:     zf32!(1),
            grad_norm_sq: zf32!(1),
            nonfinite_count: zi32!(1),
            // Sized for the largest grad tensor (embedding = vocab*d_model).
            // norm_reduce writes one partial float per 256-thread block.
            partial_norm_buf: zf32!((vocab_size * d_model).div_ceil(256) + 16),
            ids_buf:      zi32!(mbn * mt),
            tgt_buf:      zi32!(mbn * mt),
            msk_buf:      zf32!(mbn * mt),
            dx_buf:       z16m!(mbn * mt * d_model),
            tmp_buf:      z16m!(mbn * mt * max_3d_ff),
            lora_tmp:     z16m!(mbn * mt * 16),  // [batch, seq, rank] — intermediate for LoRA
            dq_buf:       z16m!(mbn * num_heads * mt * head_dim),
            dk_buf:       z16m!(mbn * num_heads * mt * head_dim),
            dv_buf:       z16m!(mbn * num_heads * mt * head_dim),
            dk_f32_buf:   zf32!(mbn * num_heads * mt * head_dim),
            dv_f32_buf:   zf32!(mbn * num_heads * mt * head_dim),
            lse_buf:      zf32!(mbn * num_heads * mt),
            d_attn_buf:   z16m!(mbn * num_heads * mt * mt),
            d_ctx_buf:    z16m!(mbn * num_heads * mt * head_dim),
            cuda_graph:   None,
            lora_config:  None,
            int4_quantized: false,
            gradient_checkpointing: false,
            lora_backward_enabled: false,
            #[cfg(feature = "train_debug")]
            last_batch_sources: Vec::new(),
            #[cfg(feature = "train_debug")]
            last_batch_files: Vec::new(),
        }
    }

    // ─────────────────────────────────────────────────────────────
    //  CPU inference: forward through one layer
    //  x_in: [T, D] flat f32 → returns [T, D]
    // ─────────────────────────────────────────────────────────────
    fn cpu_layer_forward(&self, layer: &TransformerLayer, x: &[f32],
                          k_cache: &[f32], v_cache: &[f32],
                          t: usize, cache_t: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.d_model;
        let h = self.num_heads;
        let dh = self.head_dim;

        // Download weights
        let w_qkv = download_f16(&self.stream, &layer.w_qkv);
        let b_qkv = download_f16(&self.stream, &layer.b_qkv);
        let w_out = download_f16(&self.stream, &layer.w_out);
        let b_out = download_f16(&self.stream, &layer.b_out);
        let w_ff1 = download_f16(&self.stream, &layer.w_ff1);
        let b_ff1 = download_f16(&self.stream, &layer.b_ff1);
        let w_ff2 = download_f16(&self.stream, &layer.w_ff2);
        let b_ff2 = download_f16(&self.stream, &layer.b_ff2);
        let ln1_g = download_f16(&self.stream, &layer.ln1_g);
        let ln1_b = download_f16(&self.stream, &layer.ln1_b);
        let ln2_g = download_f16(&self.stream, &layer.ln2_g);
        let ln2_b = download_f16(&self.stream, &layer.ln2_b);

        let w_qkv_f: Vec<f32> = w_qkv;
        let b_qkv_f: Vec<f32> = b_qkv;
        let w_out_f: Vec<f32> = w_out;
        let b_out_f: Vec<f32> = b_out;
        let w_ff1_f: Vec<f32> = w_ff1;
        let b_ff1_f: Vec<f32> = b_ff1;
        let w_ff2_f: Vec<f32> = w_ff2;
        let b_ff2_f: Vec<f32> = b_ff2;
        let ln1_g_f: Vec<f32> = ln1_g;
        let ln1_b_f: Vec<f32> = ln1_b;
        let ln2_g_f: Vec<f32> = ln2_g;
        let ln2_b_f: Vec<f32> = ln2_b;

        // LayerNorm 1 on x [t, d]
        let xn1 = cpu_layernorm(x, &ln1_g_f, &ln1_b_f, t, d);

        // QKV projection: [t, d] @ [d, 3d] → [t, 3d]
        let qkv = cpu_matmul(&xn1, &w_qkv_f, t, d, 3*d);
        let qkv: Vec<f32> = qkv.iter().zip(b_qkv_f.iter().cycle()).map(|(a,b)| a+b).collect();

        // Split Q, K, V each [t, d]
        let mut q = vec![0f32; t * d];
        let mut k_new = vec![0f32; t * d];
        let mut v_new = vec![0f32; t * d];
        for i in 0..t {
            q[i*d..i*d+d].copy_from_slice(&qkv[i*3*d..i*3*d+d]);
            k_new[i*d..i*d+d].copy_from_slice(&qkv[i*3*d+d..i*3*d+2*d]);
            v_new[i*d..i*d+d].copy_from_slice(&qkv[i*3*d+2*d..i*3*d+3*d]);
        }

        // Append new K, V to cache
        let mut k_full = k_cache.to_vec();
        k_full.extend_from_slice(&k_new);
        let mut v_full = v_cache.to_vec();
        v_full.extend_from_slice(&v_new);
        let total_t = cache_t + t;

        // Scaled dot-product attention per head
        let scale = 1.0 / (dh as f32).sqrt();
        let mut attn_out = vec![0f32; t * d];
        for head in 0..h {
            // Compute attention for each query position
            for qi in 0..t {
                let q_vec: Vec<f32> = (0..dh).map(|j| q[qi*d + head*dh + j]).collect();
                let mut scores = vec![0f32; total_t];
                for ki in 0..total_t {
                    let k_vec: Vec<f32> = (0..dh).map(|j| k_full[ki*d + head*dh + j]).collect();
                    let dot: f32 = q_vec.iter().zip(k_vec.iter()).map(|(a,b)| a*b).sum();
                    // Causal mask: only attend to positions up to cache_t + qi
                    scores[ki] = if ki <= cache_t + qi { dot * scale } else { f32::NEG_INFINITY };
                }
                // Softmax
                let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| if s.is_finite() { (s - max_s).exp() } else { 0.0 }).collect();
                let sum_e: f32 = exps.iter().sum();
                let probs: Vec<f32> = exps.iter().map(|e| e / sum_e.max(1e-9)).collect();
                // Weighted sum of V
                for j in 0..dh {
                    let val: f32 = probs.iter().enumerate()
                        .map(|(ki, p)| p * v_full[ki*d + head*dh + j]).sum();
                    attn_out[qi*d + head*dh + j] = val;
                }
            }
        }

        // Output projection: [t, d] @ [d, d] → [t, d]
        let attn_proj = cpu_matmul(&attn_out, &w_out_f, t, d, d);
        let attn_proj: Vec<f32> = attn_proj.iter().zip(b_out_f.iter().cycle()).map(|(a,b)| a+b).collect();

        // Residual
        let x2: Vec<f32> = x.iter().zip(attn_proj.iter()).map(|(a,b)| a+b).collect();

        // LayerNorm 2
        let xn2 = cpu_layernorm(&x2, &ln2_g_f, &ln2_b_f, t, d);

        // FFN: [t, d] @ [d, ff] → [t, ff] → GELU → [t, ff] @ [ff, d] → [t, d]
        let ff1 = cpu_matmul(&xn2, &w_ff1_f, t, d, self.ffn_dim);
        let ff1: Vec<f32> = ff1.iter().zip(b_ff1_f.iter().cycle()).map(|(a,b)| a+b).collect();
        let ff1_act: Vec<f32> = ff1.iter().map(|&v| gelu(v)).collect();
        let ff2 = cpu_matmul(&ff1_act, &w_ff2_f, t, self.ffn_dim, d);
        let ff2: Vec<f32> = ff2.iter().zip(b_ff2_f.iter().cycle()).map(|(a,b)| a+b).collect();

        // Residual
        let x_out: Vec<f32> = x2.iter().zip(ff2.iter()).map(|(a,b)| a+b).collect();

        (x_out, k_full, v_full)
    }

    // ─────────────────────────────────────────────────────────────
    //  Inference: process sequence of tokens, return logits + KV-cache
    // ─────────────────────────────────────────────────────────────
    pub fn forward_seq(&self, tokens: &[usize]) -> (Vec<f32>, KVCache) {
        let t = tokens.len();
        let d = self.d_model;

        let embed_w = download_f16(&self.stream, &self.embed);
        let pos_w   = download_f16(&self.stream, &self.pos_embed);
        let ln_f_g  = download_f16(&self.stream, &self.ln_f_g);
        let ln_f_b  = download_f16(&self.stream, &self.ln_f_b);

        // Build input: embed + pos
        let mut x = vec![0f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let tok = tok.min(self.vocab_size - 1);
            for j in 0..d {
                x[i*d + j] = embed_w[tok*d + j] + pos_w[i*d + j];
            }
        }

        let mut kv = KVCache::new(self.num_layers);
        for (li, layer) in self.layers.iter().enumerate() {
            let (x_new, k_full, v_full) = self.cpu_layer_forward(
                layer, &x, &[], &[], t, 0);
            x = x_new;
            kv.k[li] = k_full;
            kv.v[li] = v_full;
        }
        kv.seq_len = t;

        // Final LayerNorm on last token
        let ln_f_g_f: Vec<f32> = ln_f_g;
        let ln_f_b_f: Vec<f32> = ln_f_b;
        let x_norm = cpu_layernorm(&x, &ln_f_g_f, &ln_f_b_f, t, d);

        // Logits from last token: [d] @ embed^T [d, vocab] → [vocab]
        let last = &x_norm[(t-1)*d..t*d];
        let embed_f: Vec<f32> = embed_w;
        let mut logits = vec![0f32; self.vocab_size];
        let logit_scale = 1.0 / (d as f32).sqrt();
        for v in 0..self.vocab_size {
            logits[v] = last.iter().zip(embed_f[v*d..v*d+d].iter()).map(|(a,b)| a*b).sum::<f32>() * logit_scale;
        }

        (logits, kv)
    }

    /// Diagnostic helper: find which gradient tensor contains non-finite values.
    #[cfg(feature = "train_debug")]
    pub fn diagnose_inf_grad(&self, ctx: &str) {
        let nl = self.num_layers;
        let check_f16 = |name: &str, buf: &CudaSlice<f16>| {
            let v: Vec<f16> = self.stream.clone_dtoh(buf).unwrap();
            let mut inf_n = 0usize; let mut nan_n = 0usize; let mut max_v = 0.0f32;
            for &x in &v {
                let fx = x.to_f32();
                if fx.is_infinite() { inf_n += 1; }
                if fx.is_nan() { nan_n += 1; }
                max_v = max_v.max(fx.abs());
            }
            if inf_n > 0 || nan_n > 0 {
                eprintln!("[DIAG][{}] {}: f16 len={} inf={} nan={} max_abs={}", ctx, name, v.len(), inf_n, nan_n, max_v);
            }
        };
        let check_f32 = |name: &str, buf: &CudaSlice<f32>| {
            let v: Vec<f32> = self.stream.clone_dtoh(buf).unwrap();
            let mut inf_n = 0usize; let mut nan_n = 0usize; let mut max_v = 0.0f32;
            for &x in &v {
                if x.is_infinite() { inf_n += 1; }
                if x.is_nan() { nan_n += 1; }
                max_v = max_v.max(x.abs());
            }
            if inf_n > 0 || nan_n > 0 {
                eprintln!("[DIAG][{}] {}: f32 len={} inf={} nan={} max_abs={}", ctx, name, v.len(), inf_n, nan_n, max_v);
            }
        };
        check_f32("g_embed", &self.g_embed);
        check_f32("g_pos",   &self.g_pos);
        check_f32("g_ln_f_g", &self.g_ln_f_g);
        check_f32("g_ln_f_b", &self.g_ln_f_b);
        check_f16("g_embed_head_f16", &self.g_embed_head_f16);
        check_f16("d_logits", &self.d_logits);
        check_f16("dx_buf", &self.dx_buf);
        check_f16("tmp_buf", &self.tmp_buf);
        check_f16("x_norm_buf", &self.x_norm_buf);
        for li in 0..nl {
            let lname = format!("L{}", li);
            check_f16(&format!("{} g_w_qkv", lname), &self.grads[li].g_w_qkv);
            check_f16(&format!("{} g_w_out", lname), &self.grads[li].g_w_out);
            check_f16(&format!("{} g_w_ff1", lname), &self.grads[li].g_w_ff1);
            check_f16(&format!("{} g_w_ff2", lname), &self.grads[li].g_w_ff2);
            check_f32(&format!("{} g_b_qkv", lname), &self.grads[li].g_b_qkv);
            check_f32(&format!("{} g_b_out", lname), &self.grads[li].g_b_out);
            check_f32(&format!("{} g_b_ff1", lname), &self.grads[li].g_b_ff1);
            check_f32(&format!("{} g_b_ff2", lname), &self.grads[li].g_b_ff2);
            check_f32(&format!("{} g_ln1_g", lname), &self.grads[li].g_ln1_g);
            check_f32(&format!("{} g_ln1_b", lname), &self.grads[li].g_ln1_b);
            check_f32(&format!("{} g_ln2_g", lname), &self.grads[li].g_ln2_g);
            check_f32(&format!("{} g_ln2_b", lname), &self.grads[li].g_ln2_b);
        }
    }

    /// Returns (min_id, max_id, num_out_of_range) for the token ids in ids_buf.
    pub fn diagnose_ids(&self, nt: usize) -> (i32, i32, usize) {
        let ids: Vec<i32> = self.stream.clone_dtoh(&self.ids_buf).unwrap();
        let mut min_id = i32::MAX;
        let mut max_id = i32::MIN;
        let mut bad = 0usize;
        for &id in ids.iter().take(nt) {
            min_id = min_id.min(id);
            max_id = max_id.max(id);
            if id < 0 || id >= self.vocab_size as i32 { bad += 1; }
        }
        (min_id, max_id, bad)
    }

    // Single-step inference using KV-cache
    pub fn step(&self, token: usize, kv: &KVCache) -> (Vec<f32>, KVCache) {
        let d = self.d_model;
        let pos = kv.seq_len;

        let embed_w = download_f16(&self.stream, &self.embed);
        let pos_w   = download_f16(&self.stream, &self.pos_embed);
        let ln_f_g  = download_f16(&self.stream, &self.ln_f_g);
        let ln_f_b  = download_f16(&self.stream, &self.ln_f_b);

        let tok = token.min(self.vocab_size - 1);
        let pos = pos.min(self.max_seq_len - 1);
        let mut x = vec![0f32; d];
        for j in 0..d {
            x[j] = embed_w[tok*d + j] + pos_w[pos*d + j];
        }

        let mut new_kv = KVCache::new(self.num_layers);
        for (li, layer) in self.layers.iter().enumerate() {
            let cache_t = kv.k[li].len() / d;
            let (x_new, k_full, v_full) = self.cpu_layer_forward(
                layer, &x, &kv.k[li], &kv.v[li], 1, cache_t);
            x = x_new;
            new_kv.k[li] = k_full;
            new_kv.v[li] = v_full;
        }
        new_kv.seq_len = kv.seq_len + 1;

        let ln_f_g_f: Vec<f32> = ln_f_g;
        let ln_f_b_f: Vec<f32> = ln_f_b;
        let x_norm = cpu_layernorm(&x, &ln_f_g_f, &ln_f_b_f, 1, d);

        let embed_f: Vec<f32> = embed_w;
        let mut logits = vec![0f32; self.vocab_size];
        let logit_scale = 1.0 / (d as f32).sqrt();
        for v in 0..self.vocab_size {
            logits[v] = x_norm.iter().zip(embed_f[v*d..v*d+d].iter()).map(|(a,b)| a*b).sum::<f32>() * logit_scale;
        }

        (logits, new_kv)
    }

    // ─────────────────────────────────────────────────────────────
    //  Sampling
    // ─────────────────────────────────────────────────────────────
    pub fn sample_greedy(&self, logits: &[f32]) -> usize {
        logits.iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap()).map(|(i,_)| i).unwrap_or(0)
    }

    pub fn sample_top_k(&self, logits: &[f32], temperature: f32, k: usize) -> usize {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
        idx.truncate(k);
        let temp = temperature.max(1e-3);
        let max_l = idx.iter().map(|&i| logits[i]).fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max_l) / temp).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut r: f32 = rand::thread_rng().gen::<f32>() * sum;
        for (i, &e) in exps.iter().enumerate() {
            r -= e;
            if r <= 0.0 { return idx[i]; }
        }
        idx[0]
    }

    pub fn sample_top_p(&self, logits: &[f32], temperature: f32, p: f32) -> usize {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
        let temp = temperature.max(1e-3);
        let max_l = logits[idx[0]];
        let exps: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max_l) / temp).exp()).collect();
        let total: f32 = exps.iter().sum();
        let mut cum = 0.0f32;
        let mut cutoff = idx.len();
        for (i, &e) in exps.iter().enumerate() {
            cum += e / total;
            if cum >= p { cutoff = i + 1; break; }
        }
        let sub_idx = &idx[..cutoff];
        let sub_exp: Vec<f32> = sub_idx.iter().map(|&i| ((logits[i] - max_l) / temp).exp()).collect();
        let s: f32 = sub_exp.iter().sum();
        let mut r = rand::thread_rng().gen::<f32>() * s;
        for (i, &e) in sub_exp.iter().enumerate() {
            r -= e;
            if r <= 0.0 { return sub_idx[i]; }
        }
        sub_idx[0]
    }

    // ─────────────────────────────────────────────────────────────
    //  Free training-only buffers to reduce VRAM for inference.
    //  After calling this, training methods (train_batch_*) will crash —
    //  use only inference methods (forward_gpu, generate_gpu, forward_seq, step).
    // ─────────────────────────────────────────────────────────────
    pub fn free_training_buffers(&mut self) {
        let stream = self.stream.clone();
        let tiny_f32 = |s: &Arc<CudaStream>| s.clone_htod(&vec![0.0f32; 1]).unwrap();
        let tiny_f16 = |s: &Arc<CudaStream>| s.clone_htod(&vec![f16::ZERO; 1]).unwrap();
        let tiny_i32 = |s: &Arc<CudaStream>| s.clone_htod(&vec![0i32; 1]).unwrap();

        // Adam moments kept in f32 for numerical stability
        self.m_embed = tiny_f32(&stream); self.v_embed = tiny_f32(&stream);
        self.m_pos   = tiny_f32(&stream); self.v_pos   = tiny_f32(&stream);
        self.m_ln_f_g = tiny_f32(&stream); self.v_ln_f_g = tiny_f32(&stream);
        self.m_ln_f_b = tiny_f32(&stream); self.v_ln_f_b = tiny_f32(&stream);
        // FP32 master weights are training-only; free for inference.
        self.embed_master     = tiny_f32(&stream);
        self.pos_embed_master = tiny_f32(&stream);
        self.ln_f_g_master    = tiny_f32(&stream);
        self.ln_f_b_master    = tiny_f32(&stream);
        for l in &mut self.layers {
            l.m_w_qkv = tiny_f32(&stream); l.v_w_qkv = tiny_f32(&stream);
            l.m_b_qkv = tiny_f32(&stream); l.v_b_qkv = tiny_f32(&stream);
            l.m_w_out  = tiny_f32(&stream); l.v_w_out  = tiny_f32(&stream);
            l.m_b_out  = tiny_f32(&stream); l.v_b_out  = tiny_f32(&stream);
            l.m_w_ff1  = tiny_f32(&stream); l.v_w_ff1  = tiny_f32(&stream);
            l.m_b_ff1  = tiny_f32(&stream); l.v_b_ff1  = tiny_f32(&stream);
            l.m_w_ff2  = tiny_f32(&stream); l.v_w_ff2  = tiny_f32(&stream);
            l.m_b_ff2  = tiny_f32(&stream); l.v_b_ff2  = tiny_f32(&stream);
            l.m_ln1_g = tiny_f32(&stream); l.v_ln1_g = tiny_f32(&stream);
            l.m_ln1_b = tiny_f32(&stream); l.v_ln1_b = tiny_f32(&stream);
            l.m_ln2_g = tiny_f32(&stream); l.v_ln2_g = tiny_f32(&stream);
            l.m_ln2_b = tiny_f32(&stream); l.v_ln2_b = tiny_f32(&stream);
            l.w_qkv_master = tiny_f32(&stream); l.b_qkv_master = tiny_f32(&stream);
            l.w_out_master = tiny_f32(&stream); l.b_out_master = tiny_f32(&stream);
            l.w_ff1_master = tiny_f32(&stream); l.b_ff1_master = tiny_f32(&stream);
            l.w_ff2_master = tiny_f32(&stream); l.b_ff2_master = tiny_f32(&stream);
            l.ln1_g_master = tiny_f32(&stream); l.ln1_b_master = tiny_f32(&stream);
            l.ln2_g_master = tiny_f32(&stream); l.ln2_b_master = tiny_f32(&stream);
        }

        // Gradient buffers
        self.g_embed  = tiny_f32(&stream);
        self.g_pos    = tiny_f32(&stream);
        self.g_embed_head_f16 = tiny_f16(&stream);
        self.g_ln_f_g = tiny_f32(&stream);
        self.g_ln_f_b = tiny_f32(&stream);
        for g in &mut self.grads {
            g.g_w_qkv = tiny_f16(&stream); g.g_w_out = tiny_f16(&stream);
            g.g_w_ff1 = tiny_f16(&stream); g.g_w_ff2 = tiny_f16(&stream);
            g.g_b_qkv = tiny_f32(&stream); g.g_b_out = tiny_f32(&stream);
            g.g_b_ff1 = tiny_f32(&stream); g.g_b_ff2 = tiny_f32(&stream);
            g.g_ln1_g = tiny_f32(&stream); g.g_ln1_b = tiny_f32(&stream);
            g.g_ln2_g = tiny_f32(&stream); g.g_ln2_b = tiny_f32(&stream);
        }

        // Backward-only working buffers
        self.d_logits   = tiny_f16(&stream);
        self.dx_buf     = tiny_f16(&stream);
        self.tmp_buf    = tiny_f16(&stream);
        self.lora_tmp   = tiny_f16(&stream);
        self.dq_buf     = tiny_f16(&stream);
        self.dk_buf     = tiny_f16(&stream);
        self.dv_buf     = tiny_f16(&stream);
        self.dk_f32_buf = tiny_f32(&stream);
        self.dv_f32_buf = tiny_f32(&stream);
        self.lse_buf    = tiny_f32(&stream);
        self.d_attn_buf = tiny_f16(&stream);
        self.d_ctx_buf  = tiny_f16(&stream);

        // Training-only host-to-device staging
        self.tgt_buf    = tiny_i32(&stream);
        self.msk_buf    = tiny_f32(&stream);

        // Clipping scratch
        self.grad_norm_sq     = tiny_f32(&stream);
        self.partial_norm_buf = tiny_f32(&stream);
        self.nonfinite_count  = tiny_i32(&stream);

        stream.synchronize().ok();
    }

    // ─────────────────────────────────────────────────────────────
    //  Enable LoRA: initialize adapters for all layers
    //  Adapters: A matrices (Kaiming), B matrices (zeros)
    // ─────────────────────────────────────────────────────────────
    pub fn enable_lora(&mut self, rank: usize) {
        if self.layers[0].lora.is_some() {
            println!("[LoRA] Already enabled");
            return;
        }

        let config = LoraConfig::new(rank, rank as f32);
        println!("[LoRA] Enabling with rank={}, alpha={}", rank, config.alpha);

        for li in 0..self.num_layers {
            let adapters = LayerLoraAdapters::init_kaiming_zeros(
                &self.stream,
                self.d_model,
                self.ffn_dim,
                rank,
            );
            self.layers[li].lora = Some(Box::new(adapters));
        }

        self.lora_config = Some(config);
        self.lora_backward_enabled = true;
        println!("[LoRA] Initialized for all {} layers", self.num_layers);
    }

    pub fn enable_int4(&mut self) {
        if self.int4_quantized {
            println!("[INT4] Already enabled");
            return;
        }
        println!("[INT4] Enabling 4-bit weight quantization");
        self.int4_quantized = true;
    }

    pub fn enable_gradient_checkpointing(&mut self) {
        if self.gradient_checkpointing {
            println!("[GradCheckpoint] Already enabled");
            return;
        }
        println!("[GradCheckpoint] Enabling gradient checkpointing");
        self.gradient_checkpointing = true;
    }

    pub fn enable_lora_backward(&mut self) {
        if self.lora_config.is_none() {
            println!("[LoRA Backward] LoRA not enabled; call enable_lora() first");
            return;
        }
        if self.lora_backward_enabled {
            println!("[LoRA Backward] Already enabled");
            return;
        }
        println!("[LoRA Backward] Enabling adapter gradient computation");
        self.lora_backward_enabled = true;
    }

    // ─────────────────────────────────────────────────────────────
    //  GPU forward pass for inference (batch = 1).
    //  Returns logits [vocab_size] for the LAST token only.
    // ─────────────────────────────────────────────────────────────
    pub fn forward_gpu(&mut self, tokens: &[usize]) -> Vec<f32> {
        let d   = self.d_model;
        let ff  = self.ffn_dim;
        let h   = self.num_heads;
        let dh  = self.head_dim;
        let nl  = self.num_layers;
        let vs  = self.vocab_size;
        let mt  = self.max_seq_len;

        let t = tokens.len().min(mt);
        if t == 0 { return vec![0.0; vs]; }
        let nt = t;               // batch = 1, so nt == t
        let nh = h;                // nh == h
        let one = f16::from_f32(1.0);

        // Upload token ids
        let mut ids_flat = vec![0i32; mt];
        for i in 0..t { ids_flat[i] = tokens[i].min(vs - 1) as i32; }
        self.stream.memcpy_htod(&ids_flat, &mut self.ids_buf).unwrap();

        // embed + pos → x_buf[nt, d]
        {
            let bx = d.div_ceil(256);
            let cfg = LaunchConfig { grid_dim: (nt as u32, bx as u32, 1), block_dim: (256.min(d) as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { self.stream.launch_builder(&self.fns.emb_pos_fwd_nb)
                .arg(&mut self.x_buf).arg(&self.embed).arg(&self.pos_embed)
                .arg(&self.ids_buf).arg(&(nt as i32)).arg(&(t as i32)).arg(&(d as i32))
                .launch(cfg).unwrap(); }
        }

        for li in 0..nl {
            // copy x_buf → x_pre
            {
                let n = nt * d;
                let acts_ptr = &mut self.acts[li].x_pre as *mut CudaSlice<f16>;
                let x_ptr    = &self.x_buf as *const CudaSlice<f16>;
                unsafe { self.stream.launch_builder(&self.fns.copy_f16)
                    .arg(&mut *acts_ptr).arg(&*x_ptr).arg(&(n as i32))
                    .launch(cfg1d(n)).unwrap(); }
            }

            // LN1
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                let x_ptr     = &self.x_buf as *const CudaSlice<f16>;
                let cfg = cfg_ln(nt);
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    self.stream.launch_builder(&self.fns.layer_norm_fwd)
                        .arg(&mut acts.xn1).arg(&mut acts.ln1_mean).arg(&mut acts.ln1_rstd)
                        .arg(&*x_ptr).arg(&layer.ln1_g).arg(&layer.ln1_b)
                        .arg(&(nt as i32)).arg(&(d as i32)).arg(&1e-5f32)
                        .launch(cfg).unwrap();
                }
            }

            // QKV projection
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    gemm(&self.blas, &acts.xn1, &layer.w_qkv, &mut acts.qkv,
                         nt, d, 3*d, false, false, one, f16::from_f32(0.0));
                    let n = nt * 3 * d;
                    self.stream.launch_builder(&self.fns.add_bias)
                        .arg(&mut acts.qkv).arg(&layer.b_qkv).arg(&(nt as i32)).arg(&((3*d) as i32))
                        .launch(cfg1d(n)).unwrap();
                }
            }

            // LoRA adapter for QKV
            if let Some(lora_cfg) = &self.lora_config {
                if let Some(lora_adapters) = &self.layers[li].lora {
                    let rank = lora_cfg.rank;
                    let scale = lora_cfg.scale();
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    unsafe {
                        let acts = &mut *acts_ptr;
                        // temp = xn1 @ a_qkv^T  [nt, d] @ [d, rank] → [nt, rank]
                        gemm(&self.blas, &acts.xn1, &lora_adapters.a_qkv, &mut self.lora_tmp,
                             nt, d, rank, false, true, one, f16::from_f32(0.0));
                        // adapter = scale * (temp @ b_qkv^T)  [nt, rank] @ [rank, 3*d] → [nt, 3*d]
                        gemm(&self.blas, &self.lora_tmp, &lora_adapters.b_qkv, &mut self.tmp_buf,
                             nt, rank, 3*d, false, true, f16::from_f32(scale), f16::from_f32(0.0));
                        // qkv += adapter
                        let n = nt * 3 * d;
                        self.stream.launch_builder(&self.fns.add_inplace)
                            .arg(&mut acts.qkv).arg(&self.tmp_buf).arg(&(n as i32))
                            .launch(cfg1d(n)).unwrap();
                    }
                }
            }

            // split heads
            {
                let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                let cfg = LaunchConfig { grid_dim: (nt as u32, h as u32, 1), block_dim: (dh as u32, 1, 1), shared_mem_bytes: 0 };
                unsafe {
                    let acts = &mut *acts_ptr;
                    self.stream.launch_builder(&self.fns.qkv_split_nb)
                        .arg(&acts.qkv).arg(&mut acts.q).arg(&mut acts.k).arg(&mut acts.v)
                        .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32))
                        .launch(cfg).unwrap();
                }
            }

            // Q @ K^T (batched)
            {
                let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                let scale_attn = f16::from_f32(1.0f32 / (dh as f32).sqrt());
                unsafe {
                    let acts = &mut *acts_ptr;
                    gemm_batched_f16(&self.blas,
                        &acts.q, &acts.k, &mut acts.scores,
                        nh, t, dh, t,
                        true, scale_attn, f16::from_f32(0.0));
                }
            }

            // causal softmax
            {
                let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                let cfg = cfg_attn_sfx(nh, t);
                unsafe {
                    let acts = &mut *acts_ptr;
                    self.stream.launch_builder(&self.fns.causal_sfx)
                        .arg(&mut acts.scores).arg(&(nh as i32)).arg(&(t as i32))
                        .launch(cfg).unwrap();
                }
            }

            // scores @ V
            {
                let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                unsafe {
                    let acts = &mut *acts_ptr;
                    gemm_batched_f16(&self.blas,
                        &acts.scores, &acts.v, &mut acts.ctx,
                        nh, t, t, dh,
                        false, f16::from_f32(1.0), f16::from_f32(0.0));
                }
            }

            // merge heads
            {
                let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                let cfg = LaunchConfig { grid_dim: (nt as u32, h as u32, 1), block_dim: (dh as u32, 1, 1), shared_mem_bytes: 0 };
                unsafe {
                    let acts = &mut *acts_ptr;
                    self.stream.launch_builder(&self.fns.heads_merge_nb)
                        .arg(&acts.ctx).arg(&mut acts.attn_out)
                        .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32))
                        .launch(cfg).unwrap();
                }
            }

            // attn_out @ w_out + b_out + residual
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                let n = nt * d;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    gemm(&self.blas, &acts.attn_out, &layer.w_out, &mut acts.x_mid,
                         nt, d, d, false, false, one, f16::from_f32(0.0));
                    self.stream.launch_builder(&self.fns.add_bias)
                        .arg(&mut acts.x_mid).arg(&layer.b_out).arg(&(nt as i32)).arg(&(d as i32))
                        .launch(cfg1d(n)).unwrap();
                }
            }

            // LoRA adapter for output projection
            if let Some(lora_cfg) = &self.lora_config {
                if let Some(lora_adapters) = &self.layers[li].lora {
                    let rank = lora_cfg.rank;
                    let scale = lora_cfg.scale();
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let n = nt * d;
                    unsafe {
                        let acts = &mut *acts_ptr;
                        // temp = attn_out @ a_out^T  [nt, d] @ [d, rank] → [nt, rank]
                        gemm(&self.blas, &acts.attn_out, &lora_adapters.a_out, &mut self.lora_tmp,
                             nt, d, rank, false, true, one, f16::from_f32(0.0));
                        // adapter = scale * (temp @ b_out^T)  [nt, rank] @ [rank, d] → [nt, d]
                        gemm(&self.blas, &self.lora_tmp, &lora_adapters.b_out, &mut self.tmp_buf,
                             nt, rank, d, false, true, f16::from_f32(scale), f16::from_f32(0.0));
                        // x_mid += adapter
                        self.stream.launch_builder(&self.fns.add_inplace)
                            .arg(&mut acts.x_mid).arg(&self.tmp_buf).arg(&(n as i32))
                            .launch(cfg1d(n)).unwrap();
                    }
                }
            }

            // Residual connection
            {
                let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                let n = nt * d;
                unsafe {
                    let acts = &mut *acts_ptr;
                    self.stream.launch_builder(&self.fns.add_inplace)
                        .arg(&mut acts.x_mid).arg(&self.x_buf).arg(&(n as i32))
                        .launch(cfg1d(n)).unwrap();
                }
            }

            // LN2
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                let cfg = cfg_ln(nt);
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    self.stream.launch_builder(&self.fns.layer_norm_fwd)
                        .arg(&mut acts.xn2).arg(&mut acts.ln2_mean).arg(&mut acts.ln2_rstd)
                        .arg(&acts.x_mid).arg(&layer.ln2_g).arg(&layer.ln2_b)
                        .arg(&(nt as i32)).arg(&(d as i32)).arg(&1e-5f32)
                        .launch(cfg).unwrap();
                }
            }

            // FFN layer 1: xn2 @ w_ff1 + LoRA + bias + GELU
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                let n_ff = nt * ff;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    gemm(&self.blas, &acts.xn2, &layer.w_ff1, &mut acts.ff1,
                         nt, d, ff, false, false, one, f16::from_f32(0.0));
                }
            }

            // LoRA adapter for FFN layer 1
            if let Some(lora_cfg) = &self.lora_config {
                if let Some(lora_adapters) = &self.layers[li].lora {
                    let rank = lora_cfg.rank;
                    let scale = lora_cfg.scale();
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let n_ff = nt * ff;
                    unsafe {
                        let acts = &mut *acts_ptr;
                        // temp = xn2 @ a_ff1^T  [nt, d] @ [d, rank] → [nt, rank]
                        gemm(&self.blas, &acts.xn2, &lora_adapters.a_ff1, &mut self.lora_tmp,
                             nt, d, rank, false, true, one, f16::from_f32(0.0));
                        // adapter = scale * (temp @ b_ff1^T)  [nt, rank] @ [rank, ff] → [nt, ff]
                        gemm(&self.blas, &self.lora_tmp, &lora_adapters.b_ff1, &mut self.tmp_buf,
                             nt, rank, ff, false, true, f16::from_f32(scale), f16::from_f32(0.0));
                        // ff1 += adapter
                        self.stream.launch_builder(&self.fns.add_inplace)
                            .arg(&mut acts.ff1).arg(&self.tmp_buf).arg(&(n_ff as i32))
                            .launch(cfg1d(n_ff)).unwrap();
                    }
                }
            }

            // Add bias and GELU activation
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                let n_ff = nt * ff;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    self.stream.launch_builder(&self.fns.add_bias)
                        .arg(&mut acts.ff1).arg(&layer.b_ff1).arg(&(nt as i32)).arg(&(ff as i32))
                        .launch(cfg1d(n_ff)).unwrap();
                    self.stream.launch_builder(&self.fns.gelu_fwd)
                        .arg(&mut acts.ff1_act).arg(&acts.ff1).arg(&(n_ff as i32))
                        .launch(cfg1d(n_ff)).unwrap();
                }
            }

            // FFN layer 2: ff1_act @ w_ff2 + LoRA + bias + residual
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    gemm(&self.blas, &acts.ff1_act, &layer.w_ff2, &mut self.x_buf,
                         nt, ff, d, false, false, one, f16::from_f32(0.0));
                }
            }

            // LoRA adapter for FFN layer 2
            if let Some(lora_cfg) = &self.lora_config {
                if let Some(lora_adapters) = &self.layers[li].lora {
                    let rank = lora_cfg.rank;
                    let scale = lora_cfg.scale();
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let n_d = nt * d;
                    unsafe {
                        let acts = &mut *acts_ptr;
                        // temp = ff1_act @ a_ff2^T  [nt, ff] @ [ff, rank] → [nt, rank]
                        gemm(&self.blas, &acts.ff1_act, &lora_adapters.a_ff2, &mut self.lora_tmp,
                             nt, ff, rank, false, true, one, f16::from_f32(0.0));
                        // adapter = scale * (temp @ b_ff2^T)  [nt, rank] @ [rank, d] → [nt, d]
                        gemm(&self.blas, &self.lora_tmp, &lora_adapters.b_ff2, &mut self.tmp_buf,
                             nt, rank, d, false, true, f16::from_f32(scale), f16::from_f32(0.0));
                        // x_buf += adapter
                        self.stream.launch_builder(&self.fns.add_inplace)
                            .arg(&mut self.x_buf).arg(&self.tmp_buf).arg(&(n_d as i32))
                            .launch(cfg1d(n_d)).unwrap();
                    }
                }
            }

            // Add bias and residual
            {
                let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                let layer_ptr = &self.layers[li] as *const TransformerLayer;
                let n_d  = nt * d;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    self.stream.launch_builder(&self.fns.add_bias)
                        .arg(&mut self.x_buf).arg(&layer.b_ff2).arg(&(nt as i32)).arg(&(d as i32))
                        .launch(cfg1d(n_d)).unwrap();
                    self.stream.launch_builder(&self.fns.add_inplace)
                        .arg(&mut self.x_buf).arg(&acts.x_mid).arg(&(n_d as i32))
                        .launch(cfg1d(n_d)).unwrap();
                }
            }
        }

        // Final LN
        {
            let cfg = cfg_ln(nt);
            unsafe {
                self.stream.launch_builder(&self.fns.layer_norm_fwd)
                    .arg(&mut self.x_norm_buf).arg(&mut self.lnf_mean).arg(&mut self.lnf_rstd)
                    .arg(&self.x_buf).arg(&self.ln_f_g).arg(&self.ln_f_b)
                    .arg(&(nt as i32)).arg(&(d as i32)).arg(&1e-5f32)
                    .launch(cfg).unwrap();
            }
        }

        // Match the scaled tied-embedding logits used during training.
        let logit_scale = f16::from_f32(1.0f32 / (d as f32).sqrt());
        gemm(&self.blas, &self.x_norm_buf, &self.embed, &mut self.logits_buf,
             nt, d, vs, false, true, logit_scale, f16::from_f32(0.0));

        self.stream.synchronize().unwrap();

        // Read only last-token logits (offset = (nt-1) * vocab)
        let all_logits: Vec<f16> = self.stream.clone_dtoh(&self.logits_buf).unwrap();
        let offset = (nt - 1) * vs;
        all_logits[offset..offset + vs].iter().map(|x| x.to_f32()).collect()
    }

    // ─────────────────────────────────────────────────────────────
    //  Training: forward + backward + Adam — fully on GPU
    // ─────────────────────────────────────────────────────────────
    pub fn train_batch_masked(&mut self, seqs: &[Vec<usize>], masks: &[Vec<f32>], lr: f32) -> f32 {
        self.train_batch_gpu(seqs, masks, lr)
    }

    /// Store source info for the current batch so apply_gradients can diagnose inf sources.
    #[cfg(feature = "train_debug")]
    pub fn set_batch_sources(&mut self, sources: Vec<SeqSourceInfo>, files: Vec<String>) {
        self.last_batch_sources = sources;
        self.last_batch_files = files;
    }

    /// Returns true if any gradient is non-finite.
    #[cfg(feature = "train_debug")]
    pub fn grads_contain_nonfinite(&self) -> bool {
        let check_f16 = |buf: &CudaSlice<f16>| -> bool {
            if buf.is_empty() { return false; }
            let v: Vec<f16> = self.stream.clone_dtoh(buf).unwrap();
            v.iter().any(|&x| !x.to_f32().is_finite())
        };
        let check_f32 = |buf: &CudaSlice<f32>| -> bool {
            if buf.is_empty() { return false; }
            let v: Vec<f32> = self.stream.clone_dtoh(buf).unwrap();
            v.iter().any(|&x| !x.is_finite())
        };
        if check_f32(&self.g_embed) || check_f32(&self.g_pos) ||
           check_f32(&self.g_ln_f_g) || check_f32(&self.g_ln_f_b) ||
           check_f16(&self.g_embed_head_f16) || check_f16(&self.d_logits) || check_f16(&self.dx_buf) {
            return true;
        }
        for li in 0..self.num_layers {
            if check_f16(&self.grads[li].g_w_qkv) || check_f16(&self.grads[li].g_w_out) ||
               check_f16(&self.grads[li].g_w_ff1) || check_f16(&self.grads[li].g_w_ff2) ||
               check_f32(&self.grads[li].g_b_qkv) || check_f32(&self.grads[li].g_b_out) ||
               check_f32(&self.grads[li].g_b_ff1) || check_f32(&self.grads[li].g_b_ff2) ||
               check_f32(&self.grads[li].g_ln1_g) || check_f32(&self.grads[li].g_ln1_b) ||
               check_f32(&self.grads[li].g_ln2_g) || check_f32(&self.grads[li].g_ln2_b) {
                return true;
            }
        }
        false
    }

    fn train_batch_gpu(&mut self, seqs: &[Vec<usize>], masks: &[Vec<f32>], lr: f32) -> f32 {
        let d   = self.d_model;
        let ff  = self.ffn_dim;
        let h   = self.num_heads;
        let dh  = self.head_dim;
        let nl  = self.num_layers;
        let v   = self.vocab_size;
        let mt  = self.max_seq_len;
        let nb  = seqs.len();
        if nb == 0 { return 0.0; }
        // Normalize cross-entropy gradients by the number of unmasked targets.
        // SFT batches can contain mostly user tokens, which must not dilute the
        // assistant-token gradient scale.
        let total_tokens: usize = masks.iter()
            .map(|mask| mask.iter().filter(|&&weight| weight >= 0.5).count())
            .sum();
        let scale_f = 1.0f32 / total_tokens.max(1) as f32;

        self.adam_step += 1;
        let step = self.adam_step;
        let bc1 = 1.0 - 0.9f32.powi(step);
        let bc2 = 1.0 - 0.999f32.powi(step);
        let eps = 1e-8f32;

        // ── Zero all gradient buffers ──────────────────────────────
        let one = f16::from_f32(1.0);
        let zero16 = f16::from_f32(0.0);
        macro_rules! zf16 { ($buf:expr) => {
            let n = $buf.len(); let cfg = cfg1d(n);
            unsafe { self.stream.launch_builder(&self.fns.zero_f16).arg(&mut $buf).arg(&(n as i32)).launch(cfg).unwrap(); }
        }}
        macro_rules! zf32 { ($buf:expr) => {
            let n = $buf.len(); let cfg = cfg1d(n);
            unsafe { self.stream.launch_builder(&self.fns.zero_f32).arg(&mut $buf).arg(&(n as i32)).launch(cfg).unwrap(); }
        }}
        zf32!(self.g_embed); zf32!(self.g_pos);
        zf32!(self.g_ln_f_g); zf32!(self.g_ln_f_b);
        {
            let n = self.g_embed_head_f16.len();
            let cfg = cfg1d(n);
            unsafe { self.stream.launch_builder(&self.fns.zero_f16)
                .arg(&mut self.g_embed_head_f16).arg(&(n as i32)).launch(cfg).unwrap(); }
        }
        for li in 0..nl {
            zf16!(self.grads[li].g_w_qkv); zf16!(self.grads[li].g_w_out);
            zf16!(self.grads[li].g_w_ff1); zf16!(self.grads[li].g_w_ff2);
            zf32!(self.grads[li].g_b_qkv); zf32!(self.grads[li].g_b_out);
            zf32!(self.grads[li].g_b_ff1); zf32!(self.grads[li].g_b_ff2);
            zf32!(self.grads[li].g_ln1_g); zf32!(self.grads[li].g_ln1_b);
            zf32!(self.grads[li].g_ln2_g); zf32!(self.grads[li].g_ln2_b);
        }

        // Zero loss_acc once for the whole batch (accumulates across sequences)
        unsafe { self.stream.launch_builder(&self.fns.zero_scalar_f32)
            .arg(&mut self.loss_acc)
            .launch(LaunchConfig { grid_dim: (1,1,1), block_dim: (1,1,1), shared_mem_bytes: 0 }).unwrap(); }

        let mut counted = 0usize;
        let mut tok_counted = 0usize;
        let micro_n = MICRO_BATCH_N;

        // ── MICRO-BATCH LOOP: process micro_n sequences at once ──────
        let mut chunk_start = 0usize;
        while chunk_start < nb {
            let chunk_end = (chunk_start + micro_n).min(nb);
            let cn = chunk_end - chunk_start; // actual sequences in this chunk

            // Max sequence length in this chunk
            let t = (chunk_start..chunk_end)
                .map(|i| seqs[i].len().min(mt))
                .max().unwrap_or(0);
            if t < 2 { chunk_start = chunk_end; continue; }
            // Guard against sequences that claim to be longer than allowed
            if t > MAX_TOKENS_PER_SEQ { chunk_start = chunk_end; continue; }

            let nt = cn * t;  // total tokens: cn sequences × t each
            if nt > micro_n * mt { chunk_start = chunk_end; continue; }
            let nh = cn * h;  // total heads:  cn sequences × h each
            let buf_nt = micro_n * mt; // fixed upload size matching pre-alloc buffers

            // Build flat token/target/mask arrays [micro_n*mt] (padded with zeros)
            let mut ids_flat = vec![0i32; buf_nt];
            let mut tgt_flat = vec![0i32; buf_nt];
            let mut msk_flat = vec![0.0f32; buf_nt];
            let mut chunk_has_tgt = false;

            for (ni, i) in (chunk_start..chunk_end).enumerate() {
                let seq  = &seqs[i];
                let mask = &masks[i];
                let si = seq.len().min(mt).min(t);
                for ti in 0..si {
                    ids_flat[ni*t + ti] = seq[ti].min(v-1) as i32;
                    if ti + 1 < si {
                        tgt_flat[ni*t + ti] = seq[ti+1].min(v-1) as i32;
                        msk_flat[ni*t + ti] = mask[ti];
                        if mask[ti] > 0.5 { chunk_has_tgt = true; tok_counted += 1; }
                    }
                }
            }

            if !chunk_has_tgt { chunk_start = chunk_end; continue; }
            counted += cn;

            self.stream.memcpy_htod(&ids_flat, &mut self.ids_buf).unwrap();
            self.stream.memcpy_htod(&tgt_flat, &mut self.tgt_buf).unwrap();
            self.stream.memcpy_htod(&msk_flat, &mut self.msk_buf).unwrap();

            // ── FORWARD PASS ─────────────────────────────────────────
            // embedding_pos_fwd_nb: x_buf[nt,d] = embed[ids[gt]] + pos[gt%t]
            {
                let bx = d.div_ceil(256);
                let cfg = LaunchConfig { grid_dim: (nt as u32, bx as u32, 1), block_dim: (256.min(d) as u32, 1, 1), shared_mem_bytes: 0 };
                unsafe { self.stream.launch_builder(&self.fns.emb_pos_fwd_nb)
                    .arg(&mut self.x_buf).arg(&self.embed).arg(&self.pos_embed)
                    .arg(&self.ids_buf).arg(&(nt as i32)).arg(&(t as i32)).arg(&(d as i32))
                    .launch(cfg).unwrap(); }
            }

            for li in 0..nl {
                // copy x_buf → x_pre [nt*d]
                {
                    let n = nt * d;
                    let acts_ptr = &mut self.acts[li].x_pre as *mut CudaSlice<f16>;
                    let x_ptr    = &self.x_buf as *const CudaSlice<f16>;
                    unsafe { self.stream.launch_builder(&self.fns.copy_f16)
                        .arg(&mut *acts_ptr).arg(&*x_ptr).arg(&(n as i32))
                        .launch(cfg1d(n)).unwrap(); }
                }

                // layer_norm_fwd: nt rows
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    let x_ptr     = &self.x_buf as *const CudaSlice<f16>;
                    let cfg = cfg_ln(nt);
                    unsafe {
                        let acts  = &mut *acts_ptr;
                        let layer = &*layer_ptr;
                        self.stream.launch_builder(&self.fns.layer_norm_fwd)
                            .arg(&mut acts.xn1).arg(&mut acts.ln1_mean).arg(&mut acts.ln1_rstd)
                            .arg(&*x_ptr).arg(&layer.ln1_g).arg(&layer.ln1_b)
                            .arg(&(nt as i32)).arg(&(d as i32)).arg(&1e-5f32)
                            .launch(cfg).unwrap();
                    }
                }

                // QKV: xn1[nt,D] @ w_qkv[D,3D] → qkv[nt,3D]
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                unsafe {
                    let acts  = &mut *acts_ptr;
                    let layer = &*layer_ptr;
                    gemm(&self.blas, &acts.xn1, &layer.w_qkv, &mut acts.qkv,
                         nt, d, 3*d, false, false, one, f16::from_f32(0.0));
                    let n = nt * 3 * d;
                    self.stream.launch_builder(&self.fns.add_bias)
                        .arg(&mut acts.qkv).arg(&layer.b_qkv).arg(&(nt as i32)).arg(&((3*d) as i32))
                        .launch(cfg1d(n)).unwrap();
                }
                }

                // qkv_split_heads_nb: qkv[nt,3D] → q,k,v [nh,t,dh]
                {
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let cfg = LaunchConfig { grid_dim: (nt as u32, h as u32, 1), block_dim: (dh as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe {
                        let acts = &mut *acts_ptr;
                        self.stream.launch_builder(&self.fns.qkv_split_nb)
                            .arg(&acts.qkv).arg(&mut acts.q).arg(&mut acts.k).arg(&mut acts.v)
                            .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32))
                            .launch(cfg).unwrap();
                    }
                }

                // scores[nh,t,t] = Q[nh,t,dh] @ K[nh,t,dh]^T  * scale  (batched GEMM, Tensor Cores)
                {
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let scale_attn = f16::from_f32(1.0f32 / (dh as f32).sqrt());
                    unsafe {
                        let acts = &mut *acts_ptr;
                        gemm_batched_f16(&self.blas,
                            &acts.q, &acts.k, &mut acts.scores,
                            nh, t, dh, t,
                            true, // K is transposed
                            scale_attn, f16::from_f32(0.0));
                    }
                }

                // causal_softmax_fwd: BH=nh, T=t
                {
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let cfg = cfg_attn_sfx(nh, t);
                    unsafe {
                        let acts = &mut *acts_ptr;
                        self.stream.launch_builder(&self.fns.causal_sfx)
                            .arg(&mut acts.scores).arg(&(nh as i32)).arg(&(t as i32))
                            .launch(cfg).unwrap();
                    }
                }

                // ctx[nh,t,dh] = scores[nh,t,t] @ V[nh,t,dh]  (batched GEMM, Tensor Cores)
                {
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    unsafe {
                        let acts = &mut *acts_ptr;
                        gemm_batched_f16(&self.blas,
                            &acts.scores, &acts.v, &mut acts.ctx,
                            nh, t, t, dh,
                            false,
                            f16::from_f32(1.0), f16::from_f32(0.0));
                    }
                }

                // heads_merge_nb: ctx[nh,t,dh] → attn_out[nt,D]
                {
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let cfg = LaunchConfig { grid_dim: (nt as u32, h as u32, 1), block_dim: (dh as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe {
                        let acts = &mut *acts_ptr;
                        self.stream.launch_builder(&self.fns.heads_merge_nb)
                            .arg(&acts.ctx).arg(&mut acts.attn_out)
                            .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32))
                            .launch(cfg).unwrap();
                    }
                }

                // attn_out[nt,D] @ w_out → x_mid[nt,D] + residual
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    let n = nt * d;
                    unsafe {
                        let acts  = &mut *acts_ptr;
                        let layer = &*layer_ptr;
                        gemm(&self.blas, &acts.attn_out, &layer.w_out, &mut acts.x_mid,
                             nt, d, d, false, false, one, f16::from_f32(0.0));
                        self.stream.launch_builder(&self.fns.add_bias)
                            .arg(&mut acts.x_mid).arg(&layer.b_out).arg(&(nt as i32)).arg(&(d as i32))
                            .launch(cfg1d(n)).unwrap();
                        self.stream.launch_builder(&self.fns.add_inplace)
                            .arg(&mut acts.x_mid).arg(&self.x_buf).arg(&(n as i32))
                            .launch(cfg1d(n)).unwrap();
                    }
                }

                // LN2: x_mid[nt,D] → xn2
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    let cfg = cfg_ln(nt);
                    unsafe {
                        let acts  = &mut *acts_ptr;
                        let layer = &*layer_ptr;
                        self.stream.launch_builder(&self.fns.layer_norm_fwd)
                            .arg(&mut acts.xn2).arg(&mut acts.ln2_mean).arg(&mut acts.ln2_rstd)
                            .arg(&acts.x_mid).arg(&layer.ln2_g).arg(&layer.ln2_b)
                            .arg(&(nt as i32)).arg(&(d as i32)).arg(&1e-5f32)
                            .launch(cfg).unwrap();
                    }
                }

                // FFN: xn2[nt,D] → ff1[nt,ff] → GELU → ff1_act → ff2[nt,D] + residual
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    let n_ff = nt * ff;
                    let n_d  = nt * d;
                    unsafe {
                        let acts  = &mut *acts_ptr;
                        let layer = &*layer_ptr;
                        gemm(&self.blas, &acts.xn2, &layer.w_ff1, &mut acts.ff1,
                             nt, d, ff, false, false, one, f16::from_f32(0.0));
                        self.stream.launch_builder(&self.fns.add_bias)
                            .arg(&mut acts.ff1).arg(&layer.b_ff1).arg(&(nt as i32)).arg(&(ff as i32))
                            .launch(cfg1d(n_ff)).unwrap();
                        self.stream.launch_builder(&self.fns.gelu_fwd)
                            .arg(&mut acts.ff1_act).arg(&acts.ff1).arg(&(n_ff as i32))
                            .launch(cfg1d(n_ff)).unwrap();
                        gemm(&self.blas, &acts.ff1_act, &layer.w_ff2, &mut self.x_buf,
                             nt, ff, d, false, false, one, f16::from_f32(0.0));
                        self.stream.launch_builder(&self.fns.add_bias)
                            .arg(&mut self.x_buf).arg(&layer.b_ff2).arg(&(nt as i32)).arg(&(d as i32))
                            .launch(cfg1d(n_d)).unwrap();
                        self.stream.launch_builder(&self.fns.add_inplace)
                            .arg(&mut self.x_buf).arg(&acts.x_mid).arg(&(n_d as i32))
                            .launch(cfg1d(n_d)).unwrap();
                    }
                }
            } // end layer forward loop

            // Final LN [nt,D]
            {
                let cfg = cfg_ln(nt);
                unsafe {
                    self.stream.launch_builder(&self.fns.layer_norm_fwd)
                        .arg(&mut self.x_norm_buf).arg(&mut self.lnf_mean).arg(&mut self.lnf_rstd)
                        .arg(&self.x_buf).arg(&self.ln_f_g).arg(&self.ln_f_b)
                        .arg(&(nt as i32)).arg(&(d as i32)).arg(&1e-5f32)
                        .launch(cfg).unwrap();
                }
            }

            // Logits: x_norm[nt,D] @ embed^T → logits[nt,V]
            // Scale logits by 1/sqrt(d) to stabilize tied-embeddings training.
            let logit_scale = f16::from_f32(1.0f32 / (d as f32).sqrt());
            gemm(&self.blas, &self.x_norm_buf, &self.embed, &mut self.logits_buf,
                 nt, d, v, false, true, logit_scale, f16::from_f32(0.0));

            // CE loss + d_logits for all nt positions (512 threads for better vocab coverage)
            unsafe {
                let bsz: u32 = 512;
                let smem = bsz * 4;
                self.stream.launch_builder(&self.fns.ce_masked)
                    .arg(&self.logits_buf).arg(&mut self.d_logits).arg(&mut self.loss_acc)
                    .arg(&self.tgt_buf).arg(&self.msk_buf)
                    .arg(&(nt as i32)).arg(&(v as i32)).arg(&scale_f)
                    .launch(LaunchConfig { grid_dim: (nt as u32,1,1), block_dim: (bsz,1,1), shared_mem_bytes: smem })
                    .unwrap();
            }

            // ── BACKWARD PASS ────────────────────────────────────────
            // Tied embed grad from output head: g_embed += d_logits^T @ x_norm
            // x_norm_buf currently holds final LN output — use it before overwrite.
            // g_embed_head_f16[v,D] += d_logits[nt,v]^T @ x_norm[nt,D]  → [v, D]
            // Backpropagate the scale applied by the tied-embedding logits GEMM.
            {
                gemm(&self.blas, &self.d_logits, &self.x_norm_buf, &mut self.g_embed_head_f16,
                     v, nt, d, true, false, logit_scale, one);
            }

            // d_x_norm[nt,D] = d_logits[nt,V] @ embed[V,D] * logit_scale
            gemm(&self.blas, &self.d_logits, &self.embed, &mut self.x_norm_buf,
                 nt, v, d, false, false, logit_scale, f16::from_f32(0.0));

            // Zero dx_buf[nt,D], then final LN bwd accumulates
            { let n = nt * d; unsafe { self.stream.launch_builder(&self.fns.zero_f16).arg(&mut self.dx_buf).arg(&(n as i32)).launch(cfg1d(n)).unwrap(); } }
            {
                // dx — warp-per-row, no atomicAdd
                let cfg_ln_back = cfg_ln(nt);
                unsafe {
                    self.stream.launch_builder(&self.fns.ln_bwd_dx)
                        .arg(&mut self.dx_buf)
                        .arg(&self.x_norm_buf)   // dy
                        .arg(&self.x_buf)         // x (input to final LN)
                        .arg(&self.lnf_mean).arg(&self.lnf_rstd).arg(&self.ln_f_g)
                        .arg(&(nt as i32)).arg(&(d as i32))
                        .launch(cfg_ln_back).unwrap();
                }
                // dgamma / dbeta — proper block reduction (1 atomicAdd per D element)
                unsafe {
                    self.stream.launch_builder(&self.fns.ln_param_grad)
                        .arg(&mut self.g_ln_f_g).arg(&mut self.g_ln_f_b)
                        .arg(&self.x_norm_buf)   // dy
                        .arg(&self.x_buf)         // x
                        .arg(&self.lnf_mean).arg(&self.lnf_rstd)
                        .arg(&(nt as i32)).arg(&(d as i32))
                        .launch(LaunchConfig { grid_dim: (d as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 2 * 256 * 4 }).unwrap();
                }
            }

            // Backward through layers (reverse)
            for li in (0..nl).rev() {
                // g_b_ff2 += sum dx_buf
                {
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        self.stream.launch_builder(&self.fns.bias_grad)
                            .arg(&self.dx_buf).arg(&mut (*grads_ptr).g_b_ff2)
                            .arg(&(nt as i32)).arg(&(d as i32))
                            .launch(LaunchConfig { grid_dim: (d.div_ceil(256) as u32,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 })
                            .unwrap();
                    }
                }

                // g_w_ff2 += ff1_act^T @ dx_buf  [ff,nt]@[nt,D]
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        gemm(&self.blas, &(*acts_ptr).ff1_act, &self.dx_buf, &mut (*grads_ptr).g_w_ff2,
                             ff, nt, d, true, false, one, one);
                    }
                }

                // d_ff1_act[nt,ff] = dx_buf[nt,D] @ w_ff2^T → tmp_buf
                // then d_ff1 = d_ff1_act * gelu'(ff1)  — use overwrite kernel (not +=)
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    unsafe {
                        gemm(&self.blas, &self.dx_buf, &(*layer_ptr).w_ff2, &mut self.tmp_buf,
                             nt, d, ff, false, true, one, f16::from_f32(0.0));
                        let n_ff = nt * ff;
                        // gelu_bwd_overwrite: dx[i] = dy[i] * gelu'(x[i])  (no +=)
                        // safe to use tmp_buf as both dx and dy since each thread is independent
                        let tmp_ptr = &mut self.tmp_buf as *mut _;
                        self.stream.launch_builder(&self.fns.gelu_bwd_ow)
                            .arg(&mut *tmp_ptr).arg(&*tmp_ptr).arg(&(*acts_ptr).ff1)
                            .arg(&(n_ff as i32))
                            .launch(cfg1d(n_ff)).unwrap();
                    }
                }

                // g_b_ff1
                {
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        self.stream.launch_builder(&self.fns.bias_grad)
                            .arg(&self.tmp_buf).arg(&mut (*grads_ptr).g_b_ff1)
                            .arg(&(nt as i32)).arg(&(ff as i32))
                            .launch(LaunchConfig { grid_dim: (ff.div_ceil(256) as u32,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 })
                            .unwrap();
                    }
                }

                // g_w_ff1 += xn2^T @ tmp_buf
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        gemm(&self.blas, &(*acts_ptr).xn2, &self.tmp_buf, &mut (*grads_ptr).g_w_ff1,
                             d, nt, ff, true, false, one, one);
                    }
                }

                // d_xn2 = tmp_buf @ w_ff1^T → x_norm_buf
                {
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    unsafe {
                        gemm(&self.blas, &self.tmp_buf, &(*layer_ptr).w_ff1, &mut self.x_norm_buf,
                             nt, ff, d, false, true, one, f16::from_f32(0.0));
                    }
                }

                // LN2 bwd (accumulates into dx_buf)
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    let cfg = cfg_ln(nt);
                    unsafe {
                        // dx: warp-per-row, no atomicAdd contention
                        self.stream.launch_builder(&self.fns.ln_bwd_dx)
                            .arg(&mut self.dx_buf)
                            .arg(&self.x_norm_buf)        // dy (d_xn2)
                            .arg(&(*acts_ptr).x_mid)      // x (input to LN2)
                            .arg(&(*acts_ptr).ln2_mean).arg(&(*acts_ptr).ln2_rstd).arg(&(*layer_ptr).ln2_g)
                            .arg(&(nt as i32)).arg(&(d as i32))
                            .launch(cfg).unwrap();
                        // dgamma/dbeta: proper block reduction
                        self.stream.launch_builder(&self.fns.ln_param_grad)
                            .arg(&mut (*grads_ptr).g_ln2_g).arg(&mut (*grads_ptr).g_ln2_b)
                            .arg(&self.x_norm_buf)        // dy
                            .arg(&(*acts_ptr).x_mid)      // x
                            .arg(&(*acts_ptr).ln2_mean).arg(&(*acts_ptr).ln2_rstd)
                            .arg(&(nt as i32)).arg(&(d as i32))
                            .launch(LaunchConfig { grid_dim: (d as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 2 * 256 * 4 }).unwrap();
                    }
                }

                // g_b_out
                {
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        self.stream.launch_builder(&self.fns.bias_grad)
                            .arg(&self.dx_buf).arg(&mut (*grads_ptr).g_b_out)
                            .arg(&(nt as i32)).arg(&(d as i32))
                            .launch(LaunchConfig { grid_dim: (d.div_ceil(256) as u32,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 })
                            .unwrap();
                    }
                }

                // g_w_out += attn_out^T @ dx_buf
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        gemm(&self.blas, &(*acts_ptr).attn_out, &self.dx_buf, &mut (*grads_ptr).g_w_out,
                             d, nt, d, true, false, one, one);
                    }
                }

                // d_attn_out = dx_buf @ w_out^T → x_norm_buf
                {
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    unsafe {
                        gemm(&self.blas, &self.dx_buf, &(*layer_ptr).w_out, &mut self.x_norm_buf,
                             nt, d, d, false, true, one, f16::from_f32(0.0));
                    }
                }

                // heads_split_nb: x_norm_buf[nt,D] → d_ctx_buf[nh,t,dh]
                {
                    let cfg = LaunchConfig { grid_dim: (nt as u32, h as u32, 1), block_dim: (dh as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe {
                        self.stream.launch_builder(&self.fns.heads_split_nb)
                            .arg(&self.x_norm_buf).arg(&mut self.d_ctx_buf)
                            .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32))
                            .launch(cfg).unwrap();
                    }
                }

                // Zero dv, dq, dk, d_attn buffers
                {
                    let nv = nh * t * dh;
                    let na = nh * t * t;
                    unsafe {
                        self.stream.launch_builder(&self.fns.zero_f16).arg(&mut self.dv_buf).arg(&(nv as i32)).launch(cfg1d(nv)).unwrap();
                        self.stream.launch_builder(&self.fns.zero_f16).arg(&mut self.dq_buf).arg(&(nv as i32)).launch(cfg1d(nv)).unwrap();
                        self.stream.launch_builder(&self.fns.zero_f16).arg(&mut self.dk_buf).arg(&(nv as i32)).launch(cfg1d(nv)).unwrap();
                        self.stream.launch_builder(&self.fns.zero_f16).arg(&mut self.d_attn_buf).arg(&(na as i32)).launch(cfg1d(na)).unwrap();
                    }
                }

                // Attention backward via batched GEMMs (Tensor Cores)
                {
                    let acts_ptr = &mut self.acts[li] as *mut GpuLayerActs;
                    let nv = nh * t * dh;
                    let na = nh * t * t;
                    let blas_ptr = &self.blas as *const CudaBlas;

                    // Zero output buffers
                    unsafe {
                        self.stream.launch_builder(&self.fns.zero_f16)
                            .arg(&mut self.dv_buf).arg(&(nv as i32)).launch(cfg1d(nv)).unwrap();
                        self.stream.launch_builder(&self.fns.zero_f16)
                            .arg(&mut self.dq_buf).arg(&(nv as i32)).launch(cfg1d(nv)).unwrap();
                        self.stream.launch_builder(&self.fns.zero_f16)
                            .arg(&mut self.dk_buf).arg(&(nv as i32)).launch(cfg1d(nv)).unwrap();
                        self.stream.launch_builder(&self.fns.zero_f16)
                            .arg(&mut self.d_attn_buf).arg(&(na as i32)).launch(cfg1d(na)).unwrap();
                    }

                    // dv[nh,t,dh] = scores^T[nh,t,t] @ d_ctx[nh,t,dh]
                    unsafe {
                        use cudarc::cublas::{StridedBatchedConfig, GemmConfig, Gemm};
                        use cudarc::cublas::sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
                        let cfg = StridedBatchedConfig::<f16> {
                            gemm: GemmConfig {
                                transa: CUBLAS_OP_N, transb: CUBLAS_OP_T,
                                m: dh as i32, n: t as i32, k: t as i32,
                                alpha: f16::from_f32(1.0),
                                lda: dh as i32,
                                ldb: t as i32,
                                beta: f16::from_f32(0.0),
                                ldc: dh as i32,
                            },
                            stride_a: (t * dh) as i64,
                            stride_b: (t * t) as i64,
                            stride_c: (t * dh) as i64,
                            batch_size: nh as i32,
                        };
                        (*blas_ptr).gemm_strided_batched(cfg,
                            &self.d_ctx_buf, &(*acts_ptr).scores, &mut self.dv_buf).unwrap();
                    }

                    // d_attn[nh,t,t] = d_ctx[nh,t,dh] @ V[nh,t,dh]^T
                    unsafe {
                        gemm_batched_f16(&*blas_ptr,
                            &self.d_ctx_buf, &(*acts_ptr).v, &mut self.d_attn_buf,
                            nh, t, dh, t, /*transb=*/true,
                            f16::from_f32(1.0), f16::from_f32(0.0));
                    }

                    // Softmax backward: d_attn_pre in tmp_buf
                    let cfg_sfx = cfg_attn_sfx(nh, t);
                    unsafe {
                        self.stream.launch_builder(&self.fns.zero_f16)
                            .arg(&mut self.tmp_buf).arg(&(na as i32)).launch(cfg1d(na)).unwrap();
                        self.stream.launch_builder(&self.fns.attn_sfx_bwd)
                            .arg(&mut self.tmp_buf).arg(&(*acts_ptr).scores).arg(&self.d_attn_buf)
                            .arg(&(nh as i32)).arg(&(t as i32))
                            .launch(cfg_sfx).unwrap();
                    }

                    // Scale by 1/sqrt(dh)
                    let scale_attn = 1.0f32 / (dh as f32).sqrt();
                    unsafe {
                        self.stream.launch_builder(&self.fns.scale_f16)
                            .arg(&mut self.tmp_buf).arg(&scale_attn).arg(&(na as i32))
                            .launch(cfg1d(na)).unwrap();
                    }

                    // dq[nh,t,dh] = d_attn_pre[nh,t,t] @ K[nh,t,dh]
                    unsafe {
                        gemm_batched_f16(&*blas_ptr,
                            &self.tmp_buf, &(*acts_ptr).k, &mut self.dq_buf,
                            nh, t, t, dh, /*transb=*/false,
                            f16::from_f32(1.0), f16::from_f32(0.0));
                    }

                    // dk[nh,t,dh] = d_attn_pre^T[nh,t,t] @ Q[nh,t,dh]
                    unsafe {
                        use cudarc::cublas::{StridedBatchedConfig, GemmConfig, Gemm};
                        use cudarc::cublas::sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
                        let cfg = StridedBatchedConfig::<f16> {
                            gemm: GemmConfig {
                                transa: CUBLAS_OP_N, transb: CUBLAS_OP_T,
                                m: dh as i32, n: t as i32, k: t as i32,
                                alpha: f16::from_f32(1.0),
                                lda: dh as i32,
                                ldb: t as i32,
                                beta: f16::from_f32(0.0),
                                ldc: dh as i32,
                            },
                            stride_a: (t * dh) as i64,
                            stride_b: (t * t) as i64,
                            stride_c: (t * dh) as i64,
                            batch_size: nh as i32,
                        };
                        (*blas_ptr).gemm_strided_batched(cfg,
                            &(*acts_ptr).q, &self.tmp_buf, &mut self.dk_buf).unwrap();
                    }
                }

                // qkv_grad_merge_nb: dq,dk,dv[nh,t,dh] → tmp_buf[nt,3D]
                {
                    let cfg = LaunchConfig { grid_dim: (nt as u32, h as u32, 1), block_dim: (dh as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe {
                        self.stream.launch_builder(&self.fns.qkv_grad_merge_nb)
                            .arg(&self.dq_buf).arg(&self.dk_buf).arg(&self.dv_buf)
                            .arg(&mut self.tmp_buf).arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32))
                            .launch(cfg).unwrap();
                    }
                }

                // g_b_qkv
                {
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        self.stream.launch_builder(&self.fns.bias_grad)
                            .arg(&self.tmp_buf).arg(&mut (*grads_ptr).g_b_qkv)
                            .arg(&(nt as i32)).arg(&((3*d) as i32))
                            .launch(LaunchConfig { grid_dim: ((3 * d).div_ceil(256) as u32,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 })
                            .unwrap();
                    }
                }

                // g_w_qkv += xn1^T @ d_qkv
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    unsafe {
                        gemm(&self.blas, &(*acts_ptr).xn1, &self.tmp_buf, &mut (*grads_ptr).g_w_qkv,
                             d, nt, 3*d, true, false, one, one);
                    }
                }

                // d_xn1 = d_qkv @ w_qkv^T → x_norm_buf
                {
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    unsafe {
                        gemm(&self.blas, &self.tmp_buf, &(*layer_ptr).w_qkv, &mut self.x_norm_buf,
                             nt, 3*d, d, false, true, one, f16::from_f32(0.0));
                    }
                }

                // LN1 bwd (accumulates into dx_buf)
                {
                    let acts_ptr  = &mut self.acts[li] as *mut GpuLayerActs;
                    let layer_ptr = &self.layers[li] as *const TransformerLayer;
                    let grads_ptr = &mut self.grads[li] as *mut GpuLayerGrad;
                    let cfg = cfg_ln(nt);
                    unsafe {
                        // dx: warp-per-row, no atomicAdd contention
                        self.stream.launch_builder(&self.fns.ln_bwd_dx)
                            .arg(&mut self.dx_buf)
                            .arg(&self.x_norm_buf)        // dy (d_xn1)
                            .arg(&(*acts_ptr).x_pre)      // x (input to LN1)
                            .arg(&(*acts_ptr).ln1_mean).arg(&(*acts_ptr).ln1_rstd).arg(&(*layer_ptr).ln1_g)
                            .arg(&(nt as i32)).arg(&(d as i32))
                            .launch(cfg).unwrap();
                        // dgamma/dbeta: proper block reduction
                        self.stream.launch_builder(&self.fns.ln_param_grad)
                            .arg(&mut (*grads_ptr).g_ln1_g).arg(&mut (*grads_ptr).g_ln1_b)
                            .arg(&self.x_norm_buf)        // dy
                            .arg(&(*acts_ptr).x_pre)      // x
                            .arg(&(*acts_ptr).ln1_mean).arg(&(*acts_ptr).ln1_rstd)
                            .arg(&(nt as i32)).arg(&(d as i32))
                            .launch(LaunchConfig { grid_dim: (d as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 2 * 256 * 4 }).unwrap();
                    }
                }
            } // end layer backward loop

            // Embedding + positional grads
            {
                let bx = d.div_ceil(256);
                let cfg = LaunchConfig { grid_dim: (nt as u32, bx as u32, 1), block_dim: (256.min(d) as u32, 1, 1), shared_mem_bytes: 0 };
                unsafe {
                    self.stream.launch_builder(&self.fns.emb_bwd_f32)
                        .arg(&self.dx_buf).arg(&self.ids_buf).arg(&mut self.g_embed)
                        .arg(&(nt as i32)).arg(&(d as i32))
                        .launch(cfg).unwrap();
                    self.stream.launch_builder(&self.fns.pos_grad_f32_nb)
                        .arg(&self.dx_buf).arg(&mut self.g_pos)
                        .arg(&(nt as i32)).arg(&(t as i32)).arg(&(d as i32))
                        .launch(cfg).unwrap();
                }
            }

            chunk_start = chunk_end;
        } // end micro-batch loop

        if counted == 0 { return 0.0; }

        // Fold tied output-head embed grad (f16) into g_embed (f32) before Adam
        {
            let n = self.g_embed_head_f16.len();
            let cfg = cfg1d(n);
            unsafe { self.stream.launch_builder(&self.fns.add_f16_to_f32)
                .arg(&self.g_embed_head_f16).arg(&mut self.g_embed).arg(&(n as i32))
                .launch(cfg).unwrap(); }
        }

        // ── NON-FINITE COUNTER RESET (F-12) ─────────────────────
        // The optimizer kernels bump this counter (atomically) for every element
        // whose gradient or update is not finite, instead of dropping it silently.
        // It is read back once, after the update, and reported if it is non-zero.
        unsafe { self.stream.launch_builder(&self.fns.zero_i32)
            .arg(&mut self.nonfinite_count).arg(&1i32)
            .launch(LaunchConfig { grid_dim: (1,1,1), block_dim: (1,1,1), shared_mem_bytes: 0 }).unwrap(); }

        // ── GRADIENT CLIPPING (L2 norm ≤ 0.5, applied per tensor) ─
        // Clipping is per tensor, not global. Under Adam the update depends on the
        // gradient only through m/sqrt(v), which is invariant to a positive scalar,
        // so a single global factor never changed the update it appeared to guard.
        // What a global factor did do is hide the spread between tensors: one
        // spiking tensor dragged every well-scaled tensor — in particular the f16
        // weight-gradient buffers — down with it, and once those buffers carry
        // gradients of ordinary magnitude (F-02) a shared factor can push them into
        // the f16 subnormal range, where entries flush to zero and are lost. Applied
        // per tensor, the threshold actually bounds a spike in the tensor that
        // produced it, leaves the f16 tensors untouched unless they are the
        // offenders themselves, and the norm of every tensor becomes observable.
        const MAX_GRAD_NORM: f32 = 0.5;

        // Zero the accumulator scalar
        unsafe { self.stream.launch_builder(&self.fns.zero_scalar_f32)
            .arg(&mut self.grad_norm_sq)
            .launch(LaunchConfig { grid_dim: (1,1,1), block_dim: (1,1,1), shared_mem_bytes: 0 }).unwrap(); }

        // Accumulate ||g||^2 for each parameter tensor into grad_norm_sq
        macro_rules! accum_norm_f16 { ($g:expr) => {{
            let n = ($g).len();
            if n > 0 {
                let num_blocks = n.div_ceil(256);
                let cfg_norm = cfg_reduce(n);
                unsafe { self.stream.launch_builder(&self.fns.norm_reduce_f16)
                    .arg(&($g)).arg(&mut self.partial_norm_buf).arg(&(n as i32))
                    .launch(cfg_norm).unwrap(); }
                let cfg_red = LaunchConfig {
                    grid_dim: (num_blocks.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: (256 * 4) as u32,
                };
                unsafe { self.stream.launch_builder(&self.fns.reduce_sum)
                    .arg(&self.partial_norm_buf).arg(&mut self.grad_norm_sq).arg(&(num_blocks as i32))
                    .launch(cfg_red).unwrap(); }
            }
        }}}
        macro_rules! accum_norm_f32 { ($g:expr) => {{
            let n = ($g).len();
            if n > 0 {
                let num_blocks = n.div_ceil(256);
                let cfg_norm = cfg_reduce(n);
                unsafe { self.stream.launch_builder(&self.fns.norm_reduce_f32)
                    .arg(&($g)).arg(&mut self.partial_norm_buf).arg(&(n as i32))
                    .launch(cfg_norm).unwrap(); }
                let cfg_red = LaunchConfig {
                    grid_dim: (num_blocks.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: (256 * 4) as u32,
                };
                unsafe { self.stream.launch_builder(&self.fns.reduce_sum)
                    .arg(&self.partial_norm_buf).arg(&mut self.grad_norm_sq).arg(&(num_blocks as i32))
                    .launch(cfg_red).unwrap(); }
            }
        }}}

        accum_norm_f32!(self.g_embed);
        accum_norm_f32!(self.g_pos);
        accum_norm_f32!(self.g_ln_f_g);
        accum_norm_f32!(self.g_ln_f_b);
        for li in 0..nl {
            accum_norm_f16!(self.grads[li].g_w_qkv);
            accum_norm_f16!(self.grads[li].g_w_out);
            accum_norm_f16!(self.grads[li].g_w_ff1);
            accum_norm_f16!(self.grads[li].g_w_ff2);
            accum_norm_f32!(self.grads[li].g_b_qkv);
            accum_norm_f32!(self.grads[li].g_b_out);
            accum_norm_f32!(self.grads[li].g_b_ff1);
            accum_norm_f32!(self.grads[li].g_b_ff2);
            accum_norm_f32!(self.grads[li].g_ln1_g);
            accum_norm_f32!(self.grads[li].g_ln1_b);
            accum_norm_f32!(self.grads[li].g_ln2_g);
            accum_norm_f32!(self.grads[li].g_ln2_b);
        }

        // Sync + read the global norm; compute clip scale on host
        self.stream.synchronize().unwrap();
        let sq: Vec<f32> = self.stream.clone_dtoh(&self.grad_norm_sq).unwrap();
        let global_norm = sq[0].max(0.0).sqrt();

        // NaN/inf safety: if norm is not finite, zero all gradients and skip update.
        let grads_finite = global_norm.is_finite();
        if !grads_finite {
            eprintln!("[WARN] global_grad_norm is not finite ({:?}); zeroing gradients and skipping update", global_norm);
            #[cfg(feature = "train_debug")]
            {
                self.diagnose_inf_grad("apply_gradients");
                eprintln!("[train_debug] sources for the problematic batch:");
                for (bi, src) in self.last_batch_sources.iter().enumerate() {
                    let fname = self.last_batch_files.get(src.file_id as usize).map(|s| s.as_str()).unwrap_or("?");
                    eprintln!("[train_debug]   seq {} -> file [{}] {} line {}", bi, src.file_id, fname, src.line_no);
                }
            }
            macro_rules! zero_g_f16 { ($g:expr) => {{
                let n = ($g).len();
                if n > 0 { unsafe { self.stream.launch_builder(&self.fns.zero_f16).arg(&mut ($g)).arg(&(n as i32)).launch(cfg1d(n)).unwrap(); } }
            }}}
            macro_rules! zero_g_f32 { ($g:expr) => {{
                let n = ($g).len();
                if n > 0 { unsafe { self.stream.launch_builder(&self.fns.zero_f32).arg(&mut ($g)).arg(&(n as i32)).launch(cfg1d(n)).unwrap(); } }
            }}}
            zero_g_f32!(self.g_embed); zero_g_f32!(self.g_pos);
            zero_g_f32!(self.g_ln_f_g); zero_g_f32!(self.g_ln_f_b);
            for li in 0..nl {
                zero_g_f16!(self.grads[li].g_w_qkv); zero_g_f16!(self.grads[li].g_w_out);
                zero_g_f16!(self.grads[li].g_w_ff1); zero_g_f16!(self.grads[li].g_w_ff2);
                zero_g_f32!(self.grads[li].g_b_qkv); zero_g_f32!(self.grads[li].g_b_out);
                zero_g_f32!(self.grads[li].g_b_ff1); zero_g_f32!(self.grads[li].g_b_ff2);
                zero_g_f32!(self.grads[li].g_ln1_g); zero_g_f32!(self.grads[li].g_ln1_b);
                zero_g_f32!(self.grads[li].g_ln2_g); zero_g_f32!(self.grads[li].g_ln2_b);
            }
            self.stream.synchronize().unwrap();
            return 0.0;
        }

        // ── PER-TENSOR CLIPPING (F-10) ────────────────────────────
        // Each tensor is measured and, if necessary, rescaled on its own. A tensor
        // that spikes no longer drags the other tensors — in particular the f16
        // weight-gradient buffers — down with it, and the norm of every offending
        // tensor is printed so the spread between tensors stays visible.
        const MAX_CLIP_LOGS_PER_STEP: usize = 8;
        let mut clipped_tensors = 0usize;
        let mut suppressed_clip_logs = 0usize;

        macro_rules! clip_tensor_f16 { ($name:expr, $g:expr) => {{
            let n = ($g).len();
            if n > 0 {
                unsafe { self.stream.launch_builder(&self.fns.zero_scalar_f32)
                    .arg(&mut self.grad_norm_sq)
                    .launch(LaunchConfig { grid_dim: (1,1,1), block_dim: (1,1,1), shared_mem_bytes: 0 }).unwrap(); }
                accum_norm_f16!($g);
                self.stream.synchronize().unwrap();
                let nrm = self.stream.clone_dtoh(&self.grad_norm_sq).unwrap()[0].max(0.0).sqrt();
                if nrm.is_finite() && nrm > MAX_GRAD_NORM {
                    let s = MAX_GRAD_NORM / nrm;
                    clipped_tensors += 1;
                    if clipped_tensors <= MAX_CLIP_LOGS_PER_STEP {
                        eprintln!("[CLIP] step {}: {} |g|={:.4} > {:.1} -> scaled by {:.3e}", step, $name, nrm, MAX_GRAD_NORM, s);
                    } else { suppressed_clip_logs += 1; }
                    unsafe { self.stream.launch_builder(&self.fns.scale_f16)
                        .arg(&mut ($g)).arg(&s).arg(&(n as i32))
                        .launch(cfg1d(n)).unwrap(); }
                }
            }
        }}}
        macro_rules! clip_tensor_f32 { ($name:expr, $g:expr) => {{
            let n = ($g).len();
            if n > 0 {
                unsafe { self.stream.launch_builder(&self.fns.zero_scalar_f32)
                    .arg(&mut self.grad_norm_sq)
                    .launch(LaunchConfig { grid_dim: (1,1,1), block_dim: (1,1,1), shared_mem_bytes: 0 }).unwrap(); }
                accum_norm_f32!($g);
                self.stream.synchronize().unwrap();
                let nrm = self.stream.clone_dtoh(&self.grad_norm_sq).unwrap()[0].max(0.0).sqrt();
                if nrm.is_finite() && nrm > MAX_GRAD_NORM {
                    let s = MAX_GRAD_NORM / nrm;
                    clipped_tensors += 1;
                    if clipped_tensors <= MAX_CLIP_LOGS_PER_STEP {
                        eprintln!("[CLIP] step {}: {} |g|={:.4} > {:.1} -> scaled by {:.3e}", step, $name, nrm, MAX_GRAD_NORM, s);
                    } else { suppressed_clip_logs += 1; }
                    unsafe { self.stream.launch_builder(&self.fns.scale_f32)
                        .arg(&mut ($g)).arg(&s).arg(&(n as i32))
                        .launch(cfg1d(n)).unwrap(); }
                }
            }
        }}}

        clip_tensor_f32!("token_embd.weight", self.g_embed);
        clip_tensor_f32!("position_embd.weight", self.g_pos);
        clip_tensor_f32!("output_norm.weight", self.g_ln_f_g);
        clip_tensor_f32!("output_norm.bias", self.g_ln_f_b);
        for li in 0..nl {
            clip_tensor_f16!(format!("blk.{}.attn_qkv.weight", li), self.grads[li].g_w_qkv);
            clip_tensor_f16!(format!("blk.{}.attn_out.weight", li), self.grads[li].g_w_out);
            clip_tensor_f16!(format!("blk.{}.ffn_up.weight", li), self.grads[li].g_w_ff1);
            clip_tensor_f16!(format!("blk.{}.ffn_down.weight", li), self.grads[li].g_w_ff2);
            clip_tensor_f32!(format!("blk.{}.attn_qkv.bias", li), self.grads[li].g_b_qkv);
            clip_tensor_f32!(format!("blk.{}.attn_out.bias", li), self.grads[li].g_b_out);
            clip_tensor_f32!(format!("blk.{}.ffn_up.bias", li), self.grads[li].g_b_ff1);
            clip_tensor_f32!(format!("blk.{}.ffn_down.bias", li), self.grads[li].g_b_ff2);
            clip_tensor_f32!(format!("blk.{}.attn_norm.weight", li), self.grads[li].g_ln1_g);
            clip_tensor_f32!(format!("blk.{}.attn_norm.bias", li), self.grads[li].g_ln1_b);
            clip_tensor_f32!(format!("blk.{}.ffn_norm.weight", li), self.grads[li].g_ln2_g);
            clip_tensor_f32!(format!("blk.{}.ffn_norm.bias", li), self.grads[li].g_ln2_b);
        }
        if suppressed_clip_logs > 0 {
            eprintln!("[CLIP] step {}: {} tensors clipped, {} further log lines suppressed",
                      step, clipped_tensors, suppressed_clip_logs);
        }

        // ── ADAM UPDATE (FP32 master weights, f16 working copies) ─────
        // AdamW-style: update master fp32 copy, then copy back to f16 for forward.
        // f32 gradients (embeddings, norms, biases) go to adam_update_f32_from_f32.
        macro_rules! adamw_master { ($p16:expr, $p32:expr, $m:expr, $v:expr, $g:expr) => {{
            let n = $p32.len();
            unsafe { self.stream.launch_builder(&self.fns.adam_f32_f32)
                .arg(&mut $p32).arg(&mut $m).arg(&mut $v).arg(&$g)
                .arg(&lr).arg(&0.9f32).arg(&0.999f32).arg(&eps).arg(&bc1).arg(&bc2).arg(&(n as i32))
                .arg(&mut self.nonfinite_count)
                .launch(cfg1d(n)).unwrap(); }
            // copy updated master -> f16 working weight
            unsafe { self.stream.launch_builder(&self.fns.f32_to_f16)
                .arg(&$p32).arg(&mut $p16).arg(&(n as i32))
                .launch(cfg1d(n)).unwrap(); }
        }}}

        // Embed + pos + final norm
        adamw_master!(self.embed,     self.embed_master,     self.m_embed,   self.v_embed,   self.g_embed);
        adamw_master!(self.pos_embed, self.pos_embed_master, self.m_pos,     self.v_pos,     self.g_pos);
        adamw_master!(self.ln_f_g,    self.ln_f_g_master,    self.m_ln_f_g,  self.v_ln_f_g,  self.g_ln_f_g);
        adamw_master!(self.ln_f_b,    self.ln_f_b_master,    self.m_ln_f_b,  self.v_ln_f_b,  self.g_ln_f_b);

        for li in 0..nl {
            let lp = &mut self.layers[li] as *mut TransformerLayer;
            let gp = &mut self.grads[li] as *mut GpuLayerGrad;
            unsafe {
                // The four weight matrices accumulate their gradients in f16 GEMM
                // buffers, so they must go through the f16-gradient kernel. Passing
                // them to the f32 kernel silently reinterpreted pairs of halves as
                // single floats (F-01) and froze 62% of the parameters.
                macro_rules! adam_w { ($w:ident, $w_m:ident, $m:ident, $v:ident, $g:ident) => {{
                    let n = (*lp).$w_m.len();
                    self.stream.launch_builder(&self.fns.adam_f32_f16).arg(&mut (*lp).$w_m).arg(&mut (*lp).$m).arg(&mut (*lp).$v).arg(&(*gp).$g).arg(&lr).arg(&0.9f32).arg(&0.999f32).arg(&eps).arg(&bc1).arg(&bc2).arg(&(n as i32)).arg(&mut self.nonfinite_count).launch(cfg1d(n)).unwrap();
                    self.stream.launch_builder(&self.fns.f32_to_f16).arg(&(*lp).$w_m).arg(&mut (*lp).$w).arg(&(n as i32)).launch(cfg1d(n)).unwrap();
                }}}
                macro_rules! adam_b { ($w:ident, $w_m:ident, $m:ident, $v:ident, $g:ident) => {{
                    let n = (*lp).$w_m.len();
                    self.stream.launch_builder(&self.fns.adam_f32_f32).arg(&mut (*lp).$w_m).arg(&mut (*lp).$m).arg(&mut (*lp).$v).arg(&(*gp).$g).arg(&lr).arg(&0.9f32).arg(&0.999f32).arg(&eps).arg(&bc1).arg(&bc2).arg(&(n as i32)).arg(&mut self.nonfinite_count).launch(cfg1d(n)).unwrap();
                    self.stream.launch_builder(&self.fns.f32_to_f16).arg(&(*lp).$w_m).arg(&mut (*lp).$w).arg(&(n as i32)).launch(cfg1d(n)).unwrap();
                }}}
                adam_w!(w_qkv, w_qkv_master, m_w_qkv, v_w_qkv, g_w_qkv);
                adam_w!(w_out, w_out_master, m_w_out,  v_w_out,  g_w_out);
                adam_w!(w_ff1, w_ff1_master, m_w_ff1,  v_w_ff1,  g_w_ff1);
                adam_w!(w_ff2, w_ff2_master, m_w_ff2,  v_w_ff2,  g_w_ff2);
                adam_b!(b_qkv, b_qkv_master, m_b_qkv, v_b_qkv, g_b_qkv);
                adam_b!(b_out, b_out_master, m_b_out,  v_b_out,  g_b_out);
                adam_b!(b_ff1, b_ff1_master, m_b_ff1,  v_b_ff1,  g_b_ff1);
                adam_b!(b_ff2, b_ff2_master, m_b_ff2,  v_b_ff2,  g_b_ff2);
                adam_b!(ln1_g, ln1_g_master, m_ln1_g,  v_ln1_g,  g_ln1_g);
                adam_b!(ln1_b, ln1_b_master, m_ln1_b,  v_ln1_b,  g_ln1_b);
                adam_b!(ln2_g, ln2_g_master, m_ln2_g,  v_ln2_g,  g_ln2_g);
                adam_b!(ln2_b, ln2_b_master, m_ln2_b,  v_ln2_b,  g_ln2_b);
            }
        }

        self.stream.synchronize().unwrap();

        // Report the non-finite elements the optimizer had to skip (F-12).
        {
            let nf: Vec<i32> = self.stream.clone_dtoh(&self.nonfinite_count).unwrap();
            let nf = nf.first().copied().unwrap_or(0);
            if nf > 0 {
                eprintln!("[WARN] step {}: optimizer skipped {} non-finite gradient elements", step, nf);
                if nf > 1_000_000 {
                    eprintln!("[WARN] step {}: more than 1e6 non-finite gradient elements — the weights are diverging", step);
                }
            }
        }

        // Read accumulated loss from GPU (single transfer for the whole batch)
        let lv: Vec<f32> = self.stream.clone_dtoh(&self.loss_acc).unwrap();
        // Normalize by token count, not sequence count — CE is summed per token.
        if tok_counted == 0 { return 0.0; }
        lv[0] / tok_counted as f32
    }

    // ─────────────────────────────────────────────────────────────
    // Save training checkpoint as GGUF (F16 weights + F32 Adam moments)
    pub fn save_checkpoint(&self, path: &str, tokenizer: &crate::tokenizer::Tokenizer) -> anyhow::Result<()> {
        if let Some(parent) = std::path::Path::new(path).parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = format!("{}.tmp", path);
        self.stream.synchronize().unwrap();

        // collect all tensors: (name, data_f16_or_f32_as_bytes, gguf_type)
        // GGUF_TYPE_F16=1, GGUF_TYPE_F32=0
        let mut tensors: Vec<(String, Vec<u8>, u32)> = Vec::new();

        macro_rules! push_f16 { ($name:expr, $buf:expr) => {{
            let v: Vec<f16> = self.stream.clone_dtoh($buf).unwrap();
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }.to_vec();
            tensors.push(($name.to_string(), bytes, 1u32));
        }}}
        macro_rules! push_f32 { ($name:expr, $buf:expr) => {{
            let v = download_f32(&self.stream, $buf);
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
            tensors.push(($name.to_string(), bytes, 0u32));
        }}}


        push_f16!("token_embd.weight",    &self.embed);
        push_f16!("position_embd.weight", &self.pos_embed);
        push_f32!("token_embd.m",         &self.m_embed);
        push_f32!("token_embd.v",         &self.v_embed);
        push_f32!("position_embd.m",      &self.m_pos);
        push_f32!("position_embd.v",      &self.v_pos);
        push_f16!("output_norm.weight",   &self.ln_f_g);
        push_f16!("output_norm.bias",     &self.ln_f_b);
        push_f32!("output_norm.weight.m", &self.m_ln_f_g);
        push_f32!("output_norm.weight.v", &self.v_ln_f_g);
        push_f32!("output_norm.bias.m",   &self.m_ln_f_b);
        push_f32!("output_norm.bias.v",   &self.v_ln_f_b);

        // Save FP32 master weights alongside f16 weights and Adam moments.
        push_f32!("token_embd.weight_master",    &self.embed_master);
        push_f32!("position_embd.weight_master", &self.pos_embed_master);
        push_f32!("output_norm.weight_master",   &self.ln_f_g_master);
        push_f32!("output_norm.bias_master",     &self.ln_f_b_master);

        for (i, l) in self.layers.iter().enumerate() {
            push_f16!(format!("blk.{}.attn_qkv.weight",   i), &l.w_qkv);
            push_f16!(format!("blk.{}.attn_qkv.bias",     i), &l.b_qkv);
            push_f16!(format!("blk.{}.attn_out.weight",   i), &l.w_out);
            push_f16!(format!("blk.{}.attn_out.bias",     i), &l.b_out);
            push_f16!(format!("blk.{}.ffn_up.weight",     i), &l.w_ff1);
            push_f16!(format!("blk.{}.ffn_up.bias",       i), &l.b_ff1);
            push_f16!(format!("blk.{}.ffn_down.weight",   i), &l.w_ff2);
            push_f16!(format!("blk.{}.ffn_down.bias",     i), &l.b_ff2);
            push_f16!(format!("blk.{}.attn_norm.weight",  i), &l.ln1_g);
            push_f16!(format!("blk.{}.attn_norm.bias",    i), &l.ln1_b);
            push_f16!(format!("blk.{}.ffn_norm.weight",   i), &l.ln2_g);
            push_f16!(format!("blk.{}.ffn_norm.bias",     i), &l.ln2_b);
            push_f32!(format!("blk.{}.attn_qkv.weight.m", i), &l.m_w_qkv);
            push_f32!(format!("blk.{}.attn_qkv.weight.v", i), &l.v_w_qkv);
            push_f32!(format!("blk.{}.attn_qkv.bias.m",   i), &l.m_b_qkv);
            push_f32!(format!("blk.{}.attn_qkv.bias.v",   i), &l.v_b_qkv);
            push_f32!(format!("blk.{}.attn_out.weight.m", i), &l.m_w_out);
            push_f32!(format!("blk.{}.attn_out.weight.v", i), &l.v_w_out);
            push_f32!(format!("blk.{}.attn_out.bias.m",   i), &l.m_b_out);
            push_f32!(format!("blk.{}.attn_out.bias.v",   i), &l.v_b_out);
            push_f32!(format!("blk.{}.ffn_up.weight.m",   i), &l.m_w_ff1);
            push_f32!(format!("blk.{}.ffn_up.weight.v",   i), &l.v_w_ff1);
            push_f32!(format!("blk.{}.ffn_up.bias.m",     i), &l.m_b_ff1);
            push_f32!(format!("blk.{}.ffn_up.bias.v",     i), &l.v_b_ff1);
            push_f32!(format!("blk.{}.ffn_down.weight.m", i), &l.m_w_ff2);
            push_f32!(format!("blk.{}.ffn_down.weight.v", i), &l.v_w_ff2);
            push_f32!(format!("blk.{}.ffn_down.bias.m",   i), &l.m_b_ff2);
            push_f32!(format!("blk.{}.ffn_down.bias.v",   i), &l.v_b_ff2);
            push_f32!(format!("blk.{}.attn_norm.weight.m",i), &l.m_ln1_g);
            push_f32!(format!("blk.{}.attn_norm.weight.v",i), &l.v_ln1_g);
            push_f32!(format!("blk.{}.attn_norm.bias.m",  i), &l.m_ln1_b);
            push_f32!(format!("blk.{}.attn_norm.bias.v",  i), &l.v_ln1_b);
            push_f32!(format!("blk.{}.ffn_norm.weight.m", i), &l.m_ln2_g);
            push_f32!(format!("blk.{}.ffn_norm.weight.v", i), &l.v_ln2_g);
            push_f32!(format!("blk.{}.ffn_norm.bias.m",   i), &l.m_ln2_b);
            push_f32!(format!("blk.{}.ffn_norm.bias.v",   i), &l.v_ln2_b);
            // master weights
            push_f32!(format!("blk.{}.attn_qkv.weight_master", i), &l.w_qkv_master);
            push_f32!(format!("blk.{}.attn_qkv.bias_master",   i), &l.b_qkv_master);
            push_f32!(format!("blk.{}.attn_out.weight_master", i), &l.w_out_master);
            push_f32!(format!("blk.{}.attn_out.bias_master",   i), &l.b_out_master);
            push_f32!(format!("blk.{}.ffn_up.weight_master",   i), &l.w_ff1_master);
            push_f32!(format!("blk.{}.ffn_up.bias_master",     i), &l.b_ff1_master);
            push_f32!(format!("blk.{}.ffn_down.weight_master", i), &l.w_ff2_master);
            push_f32!(format!("blk.{}.ffn_down.bias_master",   i), &l.b_ff2_master);
            push_f32!(format!("blk.{}.attn_norm.weight_master",i), &l.ln1_g_master);
            push_f32!(format!("blk.{}.attn_norm.bias_master",  i), &l.ln1_b_master);
            push_f32!(format!("blk.{}.ffn_norm.weight_master", i), &l.ln2_g_master);
            push_f32!(format!("blk.{}.ffn_norm.bias_master",   i), &l.ln2_b_master);
        }

        let tok_json = tokenizer.to_json_string();
        write_gguf_file(&tmp, &tensors, self.vocab_size, self.d_model, self.num_heads,
                        self.num_layers, self.ffn_dim, self.max_seq_len, self.adam_step,
                        true, Some(&tok_json))?;
        fs::rename(&tmp, path)?;
        println!("  Checkpoint saved -> {}", path);
        Ok(())
    }

    pub fn load_checkpoint(path: &str) -> anyhow::Result<(Self, crate::tokenizer::Tokenizer)> {
        Self::load_checkpoint_internal(path, false)
    }

    /// Load checkpoint including optimizer state and FP32 master weights (for training resume).
    pub fn load_checkpoint_for_training(path: &str) -> anyhow::Result<(Self, crate::tokenizer::Tokenizer)> {
        Self::load_checkpoint_internal(path, true)
    }

    fn load_checkpoint_internal(path: &str, load_training_state: bool) -> anyhow::Result<(Self, crate::tokenizer::Tokenizer)> {
        use std::io::{Read, Seek, SeekFrom};
        println!("Loading checkpoint: {} (training_state={})", path, load_training_state);

        let file = fs::File::open(path)?;
        let mut r = std::io::BufReader::with_capacity(8 * 1024 * 1024, file);

        // verify GGUF magic
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        anyhow::ensure!(&magic == b"GGUF", "Not a GGUF file: {}", path);

        let ru32 = |r: &mut std::io::BufReader<fs::File>| -> anyhow::Result<u32> {
            let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b))
        };
        let ru64 = |r: &mut std::io::BufReader<fs::File>| -> anyhow::Result<u64> {
            let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b))
        };

        let _version   = ru32(&mut r)?;
        let n_tensors  = ru64(&mut r)? as usize;
        let n_kv       = ru64(&mut r)? as usize;

        // parse KV metadata
        let mut vocab_size    = 0usize;
        let mut d_model       = 0usize;
        let mut num_heads     = 0usize;
        let mut num_layers    = 0usize;
        let mut ffn_dim       = 0usize;
        let mut max_seq_len   = 0usize;
        let mut adam_step     = 0i32;
        let mut tokenizer_json: Option<String> = None;

        for _ in 0..n_kv {
            let key = read_gguf_str(&mut r)?;
            let vtype = ru32(&mut r)?;
            match vtype {
                8 => { // string
                    let s = read_gguf_str(&mut r)?;
                    if key == "tokenizer.aria.data" { tokenizer_json = Some(s); }
                }
                5 => { // u32
                    let v = ru32(&mut r)? as usize;
                    match key.as_str() {
                        "aria.vocab_size"           => vocab_size  = v,
                        "aria.embedding_length"     => d_model     = v,
                        "aria.attention.head_count" => num_heads   = v,
                        "aria.block_count"          => num_layers  = v,
                        "aria.feed_forward_length"  => ffn_dim     = v,
                        "aria.context_length"       => max_seq_len = v,
                        _ => {}
                    }
                }
                4 => { // i32
                    let mut b = [0u8; 4]; r.read_exact(&mut b)?;
                    if key == "aria.adam_step" { adam_step = i32::from_le_bytes(b); }
                }
                7 => { // bool
                    let mut b = [0u8; 1]; r.read_exact(&mut b)?;
                }
                _ => anyhow::bail!("Unknown GGUF KV type {} for key {}", vtype, key),
            }
        }

        anyhow::ensure!(vocab_size > 0 && d_model > 0, "Invalid GGUF metadata");

        // parse tensor descriptors
        let mut tensor_meta: std::collections::HashMap<String, (u64, u32, usize)> = Default::default();
        for _ in 0..n_tensors {
            let name   = read_gguf_str(&mut r)?;
            let n_dims = ru32(&mut r)?;
            let mut n_elems = 1usize;
            for _ in 0..n_dims {
                n_elems *= ru64(&mut r)? as usize;
            }
            let dtype  = ru32(&mut r)?;
            let offset = ru64(&mut r)?;
            tensor_meta.insert(name, (offset, dtype, n_elems));
        }

        // align to 32 bytes to find data start
        let header_end = r.stream_position()?;
        let align = 32u64;
        let data_start = header_end.div_ceil(align) * align;

        let mut model = Self::new(vocab_size, d_model, num_heads, num_layers, ffn_dim, max_seq_len);
        model.adam_step = adam_step;
        let stream = model.stream.clone();

        // ARIA checkpoints store descriptor dimensions as the tensor byte length.
        // Read the exact byte payload; multiplying the descriptor by the element
        // size would over-read and make valid checkpoints fail with EOF.
        macro_rules! load_f16 { ($field:expr, $name:expr) => {
            if let Some(&(off, dtype, nbytes)) = tensor_meta.get($name) {
                anyhow::ensure!(dtype == 1, "Unexpected dtype {} for F16 tensor {}", dtype, $name);
                r.seek(SeekFrom::Start(data_start + off))?;
                let mut bytes = vec![0u8; nbytes];
                r.read_exact(&mut bytes)?;
                let v: Vec<f16> = bytes.chunks_exact(2)
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0],b[1]]))).collect();
                $field = stream.clone_htod(&v).unwrap();
            }
        }}
        macro_rules! load_f32 { ($field:expr, $name:expr) => {
            if let Some(&(off, dtype, nbytes)) = tensor_meta.get($name) {
                anyhow::ensure!(dtype == 0, "Unexpected dtype {} for F32 tensor {}", dtype, $name);
                r.seek(SeekFrom::Start(data_start + off))?;
                let mut bytes = vec![0u8; nbytes];
                r.read_exact(&mut bytes)?;
                let v: Vec<f32> = bytes.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0],b[1],b[2],b[3]])).collect();
                $field = upload_f32(&stream, &v);
            }
        }}


        load_f16!(model.embed,    "token_embd.weight");
        load_f16!(model.pos_embed,"position_embd.weight");
        load_f16!(model.ln_f_g,   "output_norm.weight");
        load_f16!(model.ln_f_b,   "output_norm.bias");
        if load_training_state {
            load_f32!(model.m_embed,  "token_embd.m");
            load_f32!(model.v_embed,  "token_embd.v");
            load_f32!(model.m_pos,    "position_embd.m");
            load_f32!(model.v_pos,    "position_embd.v");
            load_f32!(model.m_ln_f_g, "output_norm.weight.m");
            load_f32!(model.v_ln_f_g, "output_norm.weight.v");
            load_f32!(model.m_ln_f_b, "output_norm.bias.m");
            load_f32!(model.v_ln_f_b, "output_norm.bias.v");
            // FP32 master weights: if checkpoint lacks them (legacy), initialize from f16 weights.
            let top_master_present = tensor_meta.contains_key("token_embd.weight_master");
            if top_master_present {
                load_f32!(model.embed_master,     "token_embd.weight_master");
                load_f32!(model.pos_embed_master, "position_embd.weight_master");
                load_f32!(model.ln_f_g_master,    "output_norm.weight_master");
                load_f32!(model.ln_f_b_master,    "output_norm.bias_master");
            } else {
                // Copy f16 -> f32 master for legacy checkpoints.
                let copy_f16_to_f32 = |s: &Arc<CudaStream>, src: &CudaSlice<f16>, dst: &mut CudaSlice<f32>| {
                    let v_f16: Vec<f16> = s.clone_dtoh(src).unwrap();
                    let v_f32: Vec<f32> = v_f16.iter().map(|x| x.to_f32()).collect();
                    *dst = s.clone_htod(&v_f32).unwrap();
                };
                copy_f16_to_f32(&stream, &model.embed,     &mut model.embed_master);
                copy_f16_to_f32(&stream, &model.pos_embed, &mut model.pos_embed_master);
                copy_f16_to_f32(&stream, &model.ln_f_g,    &mut model.ln_f_g_master);
                copy_f16_to_f32(&stream, &model.ln_f_b,    &mut model.ln_f_b_master);
            }
        }

        for i in 0..num_layers {
            load_f16!(model.layers[i].w_qkv, &format!("blk.{}.attn_qkv.weight",   i));
            load_f16!(model.layers[i].b_qkv, &format!("blk.{}.attn_qkv.bias",     i));
            load_f16!(model.layers[i].w_out, &format!("blk.{}.attn_out.weight",   i));
            load_f16!(model.layers[i].b_out, &format!("blk.{}.attn_out.bias",     i));
            load_f16!(model.layers[i].w_ff1, &format!("blk.{}.ffn_up.weight",     i));
            load_f16!(model.layers[i].b_ff1, &format!("blk.{}.ffn_up.bias",       i));
            load_f16!(model.layers[i].w_ff2, &format!("blk.{}.ffn_down.weight",   i));
            load_f16!(model.layers[i].b_ff2, &format!("blk.{}.ffn_down.bias",     i));
            load_f16!(model.layers[i].ln1_g, &format!("blk.{}.attn_norm.weight",  i));
            load_f16!(model.layers[i].ln1_b, &format!("blk.{}.attn_norm.bias",    i));
            load_f16!(model.layers[i].ln2_g, &format!("blk.{}.ffn_norm.weight",   i));
            load_f16!(model.layers[i].ln2_b, &format!("blk.{}.ffn_norm.bias",     i));
            load_f32!(model.layers[i].m_w_qkv, &format!("blk.{}.attn_qkv.weight.m", i));
            load_f32!(model.layers[i].v_w_qkv, &format!("blk.{}.attn_qkv.weight.v", i));
            load_f32!(model.layers[i].m_b_qkv, &format!("blk.{}.attn_qkv.bias.m",   i));
            load_f32!(model.layers[i].v_b_qkv, &format!("blk.{}.attn_qkv.bias.v",   i));
            load_f32!(model.layers[i].m_w_out, &format!("blk.{}.attn_out.weight.m", i));
            load_f32!(model.layers[i].v_w_out, &format!("blk.{}.attn_out.weight.v", i));
            load_f32!(model.layers[i].m_b_out, &format!("blk.{}.attn_out.bias.m",   i));
            load_f32!(model.layers[i].v_b_out, &format!("blk.{}.attn_out.bias.v",   i));
            load_f32!(model.layers[i].m_w_ff1, &format!("blk.{}.ffn_up.weight.m",   i));
            load_f32!(model.layers[i].v_w_ff1, &format!("blk.{}.ffn_up.weight.v",   i));
            load_f32!(model.layers[i].m_b_ff1, &format!("blk.{}.ffn_up.bias.m",     i));
            load_f32!(model.layers[i].v_b_ff1, &format!("blk.{}.ffn_up.bias.v",     i));
            load_f32!(model.layers[i].m_w_ff2, &format!("blk.{}.ffn_down.weight.m", i));
            load_f32!(model.layers[i].v_w_ff2, &format!("blk.{}.ffn_down.weight.v", i));
            load_f32!(model.layers[i].m_b_ff2, &format!("blk.{}.ffn_down.bias.m",   i));
            load_f32!(model.layers[i].v_b_ff2, &format!("blk.{}.ffn_down.bias.v",   i));
            load_f32!(model.layers[i].m_ln1_g, &format!("blk.{}.attn_norm.weight.m",i));
            load_f32!(model.layers[i].v_ln1_g, &format!("blk.{}.attn_norm.weight.v",i));
            load_f32!(model.layers[i].m_ln1_b, &format!("blk.{}.attn_norm.bias.m",  i));
            load_f32!(model.layers[i].v_ln1_b, &format!("blk.{}.attn_norm.bias.v",  i));
            if load_training_state {
                load_f32!(model.layers[i].m_w_qkv, &format!("blk.{}.attn_qkv.weight.m", i));
                load_f32!(model.layers[i].v_w_qkv, &format!("blk.{}.attn_qkv.weight.v", i));
                load_f32!(model.layers[i].m_b_qkv, &format!("blk.{}.attn_qkv.bias.m",   i));
                load_f32!(model.layers[i].v_b_qkv, &format!("blk.{}.attn_qkv.bias.v",   i));
                load_f32!(model.layers[i].m_w_out, &format!("blk.{}.attn_out.weight.m", i));
                load_f32!(model.layers[i].v_w_out, &format!("blk.{}.attn_out.weight.v", i));
                load_f32!(model.layers[i].m_b_out, &format!("blk.{}.attn_out.bias.m",   i));
                load_f32!(model.layers[i].v_b_out, &format!("blk.{}.attn_out.bias.v",   i));
                load_f32!(model.layers[i].m_w_ff1, &format!("blk.{}.ffn_up.weight.m",   i));
                load_f32!(model.layers[i].v_w_ff1, &format!("blk.{}.ffn_up.weight.v",   i));
                load_f32!(model.layers[i].m_b_ff1, &format!("blk.{}.ffn_up.bias.m",     i));
                load_f32!(model.layers[i].v_b_ff1, &format!("blk.{}.ffn_up.bias.v",     i));
                load_f32!(model.layers[i].m_w_ff2, &format!("blk.{}.ffn_down.weight.m", i));
                load_f32!(model.layers[i].v_w_ff2, &format!("blk.{}.ffn_down.weight.v", i));
                load_f32!(model.layers[i].m_b_ff2, &format!("blk.{}.ffn_down.bias.m",   i));
                load_f32!(model.layers[i].v_b_ff2, &format!("blk.{}.ffn_down.bias.v",   i));
                load_f32!(model.layers[i].m_ln1_g, &format!("blk.{}.attn_norm.weight.m",i));
                load_f32!(model.layers[i].v_ln1_g, &format!("blk.{}.attn_norm.weight.v",i));
                load_f32!(model.layers[i].m_ln1_b, &format!("blk.{}.attn_norm.bias.m",  i));
                load_f32!(model.layers[i].v_ln1_b, &format!("blk.{}.attn_norm.bias.v",  i));
                load_f32!(model.layers[i].m_ln2_g, &format!("blk.{}.ffn_norm.weight.m", i));
                load_f32!(model.layers[i].v_ln2_g, &format!("blk.{}.ffn_norm.weight.v", i));
                load_f32!(model.layers[i].m_ln2_b, &format!("blk.{}.ffn_norm.bias.m",   i));
                load_f32!(model.layers[i].v_ln2_b, &format!("blk.{}.ffn_norm.bias.v",   i));
                // master weights: fall back to f16 weights if master not present (legacy checkpoints)
                let master_present = tensor_meta.contains_key(&format!("blk.{}.attn_qkv.weight_master", i));
                if master_present {
                    load_f32!(model.layers[i].w_qkv_master, &format!("blk.{}.attn_qkv.weight_master", i));
                    load_f32!(model.layers[i].b_qkv_master, &format!("blk.{}.attn_qkv.bias_master",   i));
                    load_f32!(model.layers[i].w_out_master, &format!("blk.{}.attn_out.weight_master", i));
                    load_f32!(model.layers[i].b_out_master, &format!("blk.{}.attn_out.bias_master",   i));
                    load_f32!(model.layers[i].w_ff1_master, &format!("blk.{}.ffn_up.weight_master",   i));
                    load_f32!(model.layers[i].b_ff1_master, &format!("blk.{}.ffn_up.bias_master",     i));
                    load_f32!(model.layers[i].w_ff2_master, &format!("blk.{}.ffn_down.weight_master", i));
                    load_f32!(model.layers[i].b_ff2_master, &format!("blk.{}.ffn_down.bias_master",   i));
                    load_f32!(model.layers[i].ln1_g_master, &format!("blk.{}.attn_norm.weight_master",i));
                    load_f32!(model.layers[i].ln1_b_master, &format!("blk.{}.attn_norm.bias_master",  i));
                    load_f32!(model.layers[i].ln2_g_master, &format!("blk.{}.ffn_norm.weight_master", i));
                    load_f32!(model.layers[i].ln2_b_master, &format!("blk.{}.ffn_norm.bias_master",   i));
                } else {
                    let copy_f16_to_f32 = |s: &Arc<CudaStream>, src: &CudaSlice<f16>, dst: &mut CudaSlice<f32>| {
                        let v_f16: Vec<f16> = s.clone_dtoh(src).unwrap();
                        let v_f32: Vec<f32> = v_f16.iter().map(|x| x.to_f32()).collect();
                        *dst = s.clone_htod(&v_f32).unwrap();
                    };
                    let l = &mut model.layers[i];
                    copy_f16_to_f32(&stream, &l.w_qkv, &mut l.w_qkv_master);
                    copy_f16_to_f32(&stream, &l.b_qkv, &mut l.b_qkv_master);
                    copy_f16_to_f32(&stream, &l.w_out, &mut l.w_out_master);
                    copy_f16_to_f32(&stream, &l.b_out, &mut l.b_out_master);
                    copy_f16_to_f32(&stream, &l.w_ff1, &mut l.w_ff1_master);
                    copy_f16_to_f32(&stream, &l.b_ff1, &mut l.b_ff1_master);
                    copy_f16_to_f32(&stream, &l.w_ff2, &mut l.w_ff2_master);
                    copy_f16_to_f32(&stream, &l.b_ff2, &mut l.b_ff2_master);
                    copy_f16_to_f32(&stream, &l.ln1_g, &mut l.ln1_g_master);
                    copy_f16_to_f32(&stream, &l.ln1_b, &mut l.ln1_b_master);
                    copy_f16_to_f32(&stream, &l.ln2_g, &mut l.ln2_g_master);
                    copy_f16_to_f32(&stream, &l.ln2_b, &mut l.ln2_b_master);
                }
            }
        }

        let tokenizer = if let Some(json) = tokenizer_json {
            crate::tokenizer::Tokenizer::from_json_string(&json)?
        } else {
            anyhow::bail!("GGUF checkpoint has no embedded tokenizer. Use a checkpoint saved with v3.5.2+");
        };

        println!("Checkpoint loaded (GGUF). adam_step={} vocab={}", model.adam_step, tokenizer.vocab_size());
        Ok((model, tokenizer))
    }

    // Export inference-only GGUF with Q4_0 quantized weights
    pub fn save_gguf_inference(&self, path: &str) -> anyhow::Result<()> {
        self.stream.synchronize().unwrap();
        let mut tensors: Vec<(String, Vec<u8>, u32)> = Vec::new();

        // GGUF_TYPE_Q4_0 = 2, GGUF_TYPE_F16 = 1
        macro_rules! push_q4 { ($name:expr, $buf:expr) => {{
            let v: Vec<f16> = self.stream.clone_dtoh($buf).unwrap();
            let f32v: Vec<f32> = v.iter().map(|x| x.to_f32()).collect();
            tensors.push(($name.to_string(), quantize_q4_0(&f32v), 2u32));
        }}}
        macro_rules! push_f16 { ($name:expr, $buf:expr) => {{
            let v: Vec<f16> = self.stream.clone_dtoh($buf).unwrap();
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }.to_vec();
            tensors.push(($name.to_string(), bytes, 1u32));
        }}}

        // embeddings in F16 (small, precision matters)
        push_f16!("token_embd.weight",    &self.embed);
        push_f16!("position_embd.weight", &self.pos_embed);
        push_f16!("output_norm.weight",   &self.ln_f_g);
        push_f16!("output_norm.bias",     &self.ln_f_b);

        for (i, l) in self.layers.iter().enumerate() {
            // large weight matrices → Q4_0
            push_q4!(format!("blk.{}.attn_qkv.weight", i), &l.w_qkv);
            push_q4!(format!("blk.{}.attn_out.weight", i), &l.w_out);
            push_q4!(format!("blk.{}.ffn_up.weight",   i), &l.w_ff1);
            push_q4!(format!("blk.{}.ffn_down.weight", i), &l.w_ff2);
            // biases + norms in F16 (small)
            push_f16!(format!("blk.{}.attn_qkv.bias",    i), &l.b_qkv);
            push_f16!(format!("blk.{}.attn_out.bias",    i), &l.b_out);
            push_f16!(format!("blk.{}.ffn_up.bias",      i), &l.b_ff1);
            push_f16!(format!("blk.{}.ffn_down.bias",    i), &l.b_ff2);
            push_f16!(format!("blk.{}.attn_norm.weight", i), &l.ln1_g);
            push_f16!(format!("blk.{}.attn_norm.bias",   i), &l.ln1_b);
            push_f16!(format!("blk.{}.ffn_norm.weight",  i), &l.ln2_g);
            push_f16!(format!("blk.{}.ffn_norm.bias",    i), &l.ln2_b);
        }

        write_gguf_file(path, &tensors, self.vocab_size, self.d_model, self.num_heads,
                        self.num_layers, self.ffn_dim, self.max_seq_len, self.adam_step, false, None)?;
        println!("  Inference GGUF saved -> {}", path);
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────
//  CPU math helpers
// ─────────────────────────────────────────────────────────────
fn gelu(x: f32) -> f32 {
    let c = 0.797_884_6_f32;
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn gelu_grad(x: f32) -> f32 {
    let c = 0.797_884_6_f32;
    let inner = c * (x + 0.044715 * x * x * x);
    let t = inner.tanh();
    let sech2 = 1.0 - t * t;
    0.5 * (1.0 + t) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)
}

fn cpu_layernorm(x: &[f32], g: &[f32], b: &[f32], t: usize, d: usize) -> Vec<f32> {
    let (out, _, _) = cpu_layernorm_stats(x, g, b, t, d);
    out
}

fn cpu_layernorm_stats(x: &[f32], g: &[f32], b: &[f32], t: usize, d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let eps = 1e-5f32;
    let mut out  = vec![0f32; t * d];
    let mut mean = vec![0f32; t];
    let mut rstd = vec![0f32; t];
    for i in 0..t {
        let row = &x[i*d..(i+1)*d];
        let mu = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mu).powi(2)).sum::<f32>() / d as f32;
        let rs = 1.0 / (var + eps).sqrt();
        mean[i] = mu;
        rstd[i] = rs;
        for j in 0..d {
            out[i*d+j] = (x[i*d+j] - mu) * rs * g[j] + b[j];
        }
    }
    (out, mean, rstd)
}

fn cpu_layernorm_bwd(dy: &[f32], x: &[f32], mean: &[f32], rstd: &[f32], g: &[f32],
                     t: usize, d: usize, dg: &mut [f32], db: &mut [f32]) -> Vec<f32> {
    let mut dx = vec![0f32; t * d];
    let inv_d = 1.0 / d as f32;
    for i in 0..t {
        let mu = mean[i];
        let rs = rstd[i];
        let row_dy = &dy[i*d..(i+1)*d];
        let row_x  = &x[i*d..(i+1)*d];
        // s1 = sum(dy * g),  s2 = sum(dy * g * xhat)
        let mut s1 = 0f32; let mut s2 = 0f32;
        for j in 0..d {
            let xh = (row_x[j] - mu) * rs;
            s1 += row_dy[j] * g[j];
            s2 += row_dy[j] * g[j] * xh;
            dg[j] += row_dy[j] * xh;
            db[j] += row_dy[j];
        }
        for j in 0..d {
            let xh = (row_x[j] - mu) * rs;
            dx[i*d+j] = rs * (row_dy[j] * g[j] - inv_d * s1 - inv_d * xh * s2);
        }
    }
    dx
}

// C[m, n] = A[m, k] @ B[k, n]  (row-major)
fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i*k+p];
            for j in 0..n {
                c[i*n+j] += av * b[p*n+j];
            }
        }
    }
    c
}

// C[m, k] = A[m, n] @ B[k, n]^T
fn cpu_matmul_t(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * k];
    for i in 0..m {
        for j in 0..k {
            let mut s = 0f32;
            for p in 0..n { s += a[i*n+p] * b[j*n+p]; }
            c[i*k+j] = s;
        }
    }
    c
}

// acc[k, n] += A[m, k]^T @ B[m, n]
fn cpu_matmul_acc_t(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, acc: &mut [f32]) {
    for p in 0..k {
        for i in 0..m {
            let av = a[i*k+p];
            for j in 0..n {
                acc[p*n+j] += av * b[i*n+j];
            }
        }
    }
}

fn adam_update_cpu(param: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32],
                   lr: f32, bc1: f32, bc2: f32, eps: f32) {
    let b1 = 0.9f32; let b2 = 0.999f32;
    for i in 0..param.len() {
        let g = grad[i];
        m[i] = b1 * m[i] + (1.0 - b1) * g;
        v[i] = b2 * v[i] + (1.0 - b2) * g * g;
        param[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
    }
}

// ─────────────────────────────────────────────────────────────
//  Training loop (mirrors pretrain_from_files from model_cuda.rs)
// ─────────────────────────────────────────────────────────────
pub fn pretrain_from_files(
    model: &mut TransformerModel,
    tokenizer: &mut Tokenizer,
    data_dir: &str,
    selected_files: &[std::path::PathBuf],
    checkpoint_path: &str,
) -> anyhow::Result<()> {
    let lr: f32 = std::env::var("ARIA_LR")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(LEARNING_RATE);
    let max_seqs: Option<usize> = std::env::var("ARIA_MAX_SEQS")
        .ok().and_then(|s| s.parse().ok());
    let epochs: usize = std::env::var("ARIA_EPOCHS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(PRETRAIN_EPOCHS);
    let warmup_steps: usize = std::env::var("ARIA_WARMUP")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(1000);
    let batch_size: usize = std::env::var("ARIA_BATCH_SIZE")
        .ok().and_then(|s| s.parse().ok()).filter(|&n| n > 0)
        .unwrap_or(PRETRAIN_BATCH_SIZE);
    let max_len    = MAX_TOKENS_PER_SEQ;
    let min_len    = MIN_TOKENS_PER_SEQ;

    let max_seqs_str = max_seqs.map(|n| n.to_string()).unwrap_or_else(|| "all".to_string());
    println!("LR: {lr}  Epochs: {epochs}  Batch: {batch_size}  SeqLen: {max_len}  MaxSeqs: {max_seqs_str}  Warmup: {warmup_steps}");

    let (cache_path, index_path, n) = prepare_seq_cache(
        tokenizer, data_dir, selected_files, max_len, min_len, max_seqs
    )?;

    let offsets = load_seq_index(&index_path)?;
    let sources = load_seq_sources(&index_path)?;
    let n = if let Some(cap) = max_seqs { offsets.len().min(cap) } else { offsets.len() };
    println!("Sequences: {}", n);

    let mut rng = rand::thread_rng();
    let n_batches = n.div_ceil(batch_size);
    let total_steps = epochs * n_batches;
    let warmup_steps = warmup_steps.min(total_steps / 4).max(100);

    // Pre-sort all offsets once for near-sequential disk access each epoch.
    // This array only stores indices sorted by file offset — O(n log n) once.
    let mut seq_by_offset: Vec<usize> = (0..n).collect();
    seq_by_offset.sort_by_key(|&i| offsets[i]);

    let mut global_batches = 0usize;
    const CHECKPOINT_EVERY_BATCHES: usize = 80_000;

    for epoch in 0..epochs {
    let mut epoch_loss = 0.0f32;
    let mut epoch_batches = 0usize;
    let t0 = Instant::now();

    #[cfg(feature = "train_debug")]
    let selected_files_dbg: Vec<String> = selected_files.iter().map(|p| p.file_name().unwrap_or_default().to_string_lossy().to_string()).collect();

        // Shuffle within windows of `window` sequences so the order varies each
        // epoch but disk reads remain clustered (forward-only within each window).
        let window = (batch_size * 512).max(32768);
        let mut order = seq_by_offset.clone();
        for chunk in order.chunks_mut(window) {
            chunk.shuffle(&mut rng);
        }

        let cache_mmap = unsafe { Mmap::map(&fs::File::open(&cache_path)?)? };

        for (step, batch_indices) in order.chunks(batch_size).enumerate() {
            let mut batch_seqs:  Vec<Vec<usize>> = Vec::with_capacity(batch_indices.len());
            let mut batch_masks: Vec<Vec<f32>>   = Vec::with_capacity(batch_indices.len());
            for &i in batch_indices {
                let (ids, mask) = read_seq_mmap(&cache_mmap, offsets[i], max_len);
                batch_seqs.push(ids);
                batch_masks.push(mask);
            }
            if batch_seqs.is_empty() { continue; }

            let current_step = epoch * n_batches + step;
            let step_lr = if current_step < warmup_steps {
                lr * (current_step as f32 + 1.0) / warmup_steps as f32
            } else {
                let progress = (current_step - warmup_steps) as f32
                             / (total_steps.saturating_sub(warmup_steps)).max(1) as f32;
                let cos = (std::f32::consts::PI * progress).cos();
                lr * (0.3 + 0.7 * (cos * 0.5 + 0.5))
            };

            #[cfg(feature = "train_debug")]
            if !step_lr.is_finite() {
                eprintln!("[train_debug] non-finite lr at step {current_step}, warmup={warmup_steps}, total={total_steps}");
            }

            #[cfg(feature = "train_debug")]
            {
                let batch_srcs: Vec<SeqSourceInfo> = batch_indices.iter()
                    .filter_map(|&idx| sources.get(idx).cloned())
                    .collect();
                model.set_batch_sources(batch_srcs, selected_files_dbg.clone());
            }

            let loss = model.train_batch_masked(&batch_seqs, &batch_masks, step_lr);

            #[cfg(feature = "train_debug")]
            if !loss.is_finite() {
                eprintln!("[train_debug] non-finite loss={loss} at step {current_step}");
                for (bi, &seq_idx) in batch_indices.iter().enumerate() {
                    if seq_idx >= sources.len() { break; }
                    let src = &sources[seq_idx];
                    let fname = selected_files_dbg.get(src.file_id as usize).map(|s| s.as_str()).unwrap_or("?");
                    eprintln!("[train_debug] batch seq {bi} -> file [{}] {} line {}", src.file_id, fname, src.line_no);
                }
            }

            epoch_loss += loss;
            epoch_batches += 1;
            global_batches += 1;

            if global_batches.is_multiple_of(CHECKPOINT_EVERY_BATCHES) {
                let periodic_path = format!("{}.{}_batches.gguf", checkpoint_path, global_batches);
                println!("\n  Saving periodic checkpoint at {} batches -> {}", global_batches, periodic_path);
                model.save_checkpoint(&periodic_path, tokenizer).ok();
            }

            if step % 10 == 0 {
                let remaining = n_batches.saturating_sub(step + 1);
                let elapsed = t0.elapsed().as_secs_f32();
                let seq_per_s = ((step + 1) * batch_size) as f32 / elapsed.max(0.001);
                println!("  Epoch {}/{}  |  batch {}/{}  ({} remaining)  |  loss={:.4}  |  {:.0} seq/s  |  lr={:.6}",
                    epoch+1, epochs, step+1, n_batches, remaining,
                    epoch_loss / epoch_batches as f32, seq_per_s, step_lr);
            }
        }

        let elapsed = t0.elapsed().as_secs_f32();
        let avg_loss = epoch_loss / epoch_batches as f32;
        let final_step = epoch * n_batches + n_batches - 1;
        let final_lr = if final_step < warmup_steps {
            lr * (final_step as f32 + 1.0) / warmup_steps as f32
        } else {
            let total_steps = epochs * n_batches;
            let progress = (final_step - warmup_steps) as f32
                         / (total_steps.saturating_sub(warmup_steps)).max(1) as f32;
            let cos = (std::f32::consts::PI * progress).cos();
            lr * (0.3 + 0.7 * (cos * 0.5 + 0.5))
        };
        println!("\nEpoch {}/{}  done  |  loss={:.6}  |  {:.1}s  |  lr={:.6}",
            epoch+1, epochs, avg_loss, elapsed, final_lr);

        println!("  Saving checkpoint...");
        model.save_checkpoint(checkpoint_path, tokenizer).ok();
    }

    Ok(())
}

// ─────────────────────────────────────────────────────────────
//  Sequence cache I/O (same binary format as model_cuda.rs)
// ─────────────────────────────────────────────────────────────
/// Build or verify the sequence cache before allocating the CUDA model.
/// Returns `(cache_path, index_path, total_sequences)`.
pub fn prepare_seq_cache(
    tokenizer: &mut Tokenizer,
    data_dir: &str,
    selected_files: &[std::path::PathBuf],
    max_len: usize,
    min_len: usize,
    max_seqs: Option<usize>,
) -> anyhow::Result<(String, String, usize)> {
    // Cache name depends on selected files so changing the dataset set rebuilds the cache.
    let file_hash = {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        for p in selected_files { p.hash(&mut h); }
        h.finish()
    };
    let vocab_size = tokenizer.vocab_size();
    let cache_path = format!("{}/sequences_cache_transformer_v{}_len{}_set{:016x}.bin",
                             data_dir, vocab_size, max_len, file_hash);
    let index_path = format!("{}.idx", cache_path);

    // Build cache+index if missing or if the cache header count is zero (incomplete).
    let cache_exists_and_valid = {
        let cache_path = cache_path.clone();
        move || -> bool {
            if !std::path::Path::new(&cache_path).exists() || !std::path::Path::new(&format!("{}.idx", cache_path)).exists() {
                return false;
            }
            if let Ok(file) = fs::File::open(&cache_path) {
                let mut f = std::io::BufReader::new(file);
                let mut buf = [0u8; 8];
                if std::io::Read::read_exact(&mut f, &mut buf).is_ok() {
                    let n = u64::from_le_bytes(buf);
                    return n > 0;
                }
            }
            false
        }
    };

    if !cache_exists_and_valid() {
        let _ = fs::remove_file(&cache_path);
        let _ = fs::remove_file(&index_path);
        build_seq_cache_streaming(tokenizer, selected_files, &cache_path, &index_path, max_len, min_len, max_seqs)?;
    }

    let offsets = load_seq_index(&index_path)?;
    let n = offsets.len();
    Ok((cache_path, index_path, n))
}

pub fn list_jsonl_files(data_dir: &str) -> anyhow::Result<Vec<std::path::PathBuf>> {
    let mut files = Vec::new();
    match fs::read_dir(data_dir) {
        Ok(rd) => {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                    files.push(p);
                }
            }
        }
        Err(e) => anyhow::bail!("Cannot read {}: {}", data_dir, e),
    }
    files.sort();
    Ok(files)
}

fn build_seq_cache_streaming(
    tok: &mut Tokenizer,
    files: &[std::path::PathBuf],
    cache_path: &str,
    index_path: &str,
    max_len: usize,
    min_len: usize,
    max_seqs: Option<usize>,
) -> anyhow::Result<usize> {
    use std::io::{BufRead, Write, Seek, SeekFrom};

    if files.is_empty() { anyhow::bail!("No .jsonl files selected"); }

    println!("Building sequence cache (streaming) from {} files:", files.len());
    for (fid, p) in files.iter().enumerate() { println!("  [{}] {}", fid, p.display()); }

    let mut cache_w = std::io::BufWriter::new(fs::File::create(cache_path)?);
    let mut idx_w   = std::io::BufWriter::new(fs::File::create(index_path)?);

    // placeholder count (will patch at end)
    cache_w.write_all(&0u64.to_le_bytes())?;
    // Index format: u64 count, then per seq: u64 offset, u32 len, u32 file_id, u32 line_no
    idx_w.write_all(&0u64.to_le_bytes())?;

    let mut count = 0usize;
    let mut lines_read = 0usize;
    let mut empty_text = 0usize;
    let mut wrong_len = 0usize;
    let mut parse_err = 0usize;

    'outer: for (file_id, path) in files.iter().enumerate() {
        let file_id = file_id as u32;
        let f = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) => { eprintln!("Warning: cannot open {}: {}", path.display(), e); continue; }
        };
        let reader = std::io::BufReader::new(f);
        for (line_no, line) in reader.lines().enumerate() {
            if let Some(cap) = max_seqs { if count >= cap { break 'outer; } }
            let line = match line { Ok(l) => l, Err(_) => { parse_err += 1; continue; } };
            let line = line.trim();
            if line.is_empty() { empty_text += 1; continue; }
            lines_read += 1;
            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) {
                if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                    let (ids, mask) = tok.encode_dialog(text);
                    if ids.len() < min_len || ids.len() > max_len {
                        wrong_len += 1;
                        continue;
                    }

                    // record offset in index
                    let offset = cache_w.stream_position()?;
                    idx_w.write_all(&offset.to_le_bytes())?;
                    idx_w.write_all(&(ids.len() as u32).to_le_bytes())?;
                    idx_w.write_all(&file_id.to_le_bytes())?;
                    idx_w.write_all(&(line_no as u32 + 1).to_le_bytes())?;

                    // write seq to cache
                    cache_w.write_all(&(ids.len() as u32).to_le_bytes())?;
                    for &id in &ids { cache_w.write_all(&(id as u32).to_le_bytes())?; }
                    // mask length is ids.len() - 1 (one weight per target position)
                    for &m in &mask { cache_w.write_all(&m.to_bits().to_le_bytes())?; }

                    count += 1;
                    if count.is_multiple_of(100_000) {
                        println!("  cached {} sequences...", count);
                    }
                } else {
                    empty_text += 1;
                }
            } else {
                parse_err += 1;
            }
        }
    }

    println!("\n  Cache stats: lines_read={} parse_err={} empty_text={} wrong_len={} cached={}",
             lines_read, parse_err, empty_text, wrong_len, count);

    // patch count at start of both files and flush to disk
    cache_w.seek(SeekFrom::Start(0))?;
    cache_w.write_all(&(count as u64).to_le_bytes())?;
    cache_w.flush()?;
    idx_w.seek(SeekFrom::Start(0))?;
    idx_w.write_all(&(count as u64).to_le_bytes())?;
    idx_w.flush()?;

    println!("\n  Done: {} sequences cached", count);
    Ok(count)
}

/// Index entry linking a cached sequence back to its source file and line.
#[derive(Clone, Debug)]
pub struct SeqSourceInfo {
    pub file_id: u32,
    pub line_no: u32,
}

fn load_seq_index(index_path: &str) -> anyhow::Result<Vec<u64>> {
    use std::io::Read;
    let mut f = std::io::BufReader::new(fs::File::open(index_path)?);
    let mut buf8 = [0u8; 8];
    f.read_exact(&mut buf8)?;
    let n = u64::from_le_bytes(buf8) as usize;
    let mut offsets = Vec::with_capacity(n);
    let mut buf4 = [0u8; 4];
    for _ in 0..n {
        f.read_exact(&mut buf8)?;
        offsets.push(u64::from_le_bytes(buf8));
        f.read_exact(&mut buf4)?; // skip len
        f.read_exact(&mut buf4)?; // skip file_id
        f.read_exact(&mut buf4)?; // skip line_no
    }
    Ok(offsets)
}

fn load_seq_lengths(index_path: &str) -> anyhow::Result<Vec<usize>> {
    use std::io::Read;
    let mut f = std::io::BufReader::new(fs::File::open(index_path)?);
    let mut buf8 = [0u8; 8];
    f.read_exact(&mut buf8)?;
    let n = u64::from_le_bytes(buf8) as usize;
    let mut lens = Vec::with_capacity(n);
    let mut buf4 = [0u8; 4];
    for _ in 0..n {
        f.read_exact(&mut buf8)?; // skip offset
        f.read_exact(&mut buf4)?;
        lens.push(u32::from_le_bytes(buf4) as usize);
        f.read_exact(&mut buf4)?; // skip file_id
        f.read_exact(&mut buf4)?; // skip line_no
    }
    Ok(lens)
}

pub fn load_seq_sources(index_path: &str) -> anyhow::Result<Vec<SeqSourceInfo>> {
    use std::io::Read;
    let mut f = std::io::BufReader::new(fs::File::open(index_path)?);
    let mut buf8 = [0u8; 8];
    f.read_exact(&mut buf8)?;
    let n = u64::from_le_bytes(buf8) as usize;
    let mut sources = Vec::with_capacity(n);
    let mut buf4 = [0u8; 4];
    for _ in 0..n {
        f.read_exact(&mut buf8)?; // skip offset
        f.read_exact(&mut buf4)?; // skip len
        f.read_exact(&mut buf4)?;
        let file_id = u32::from_le_bytes(buf4);
        f.read_exact(&mut buf4)?;
        let line_no = u32::from_le_bytes(buf4);
        sources.push(SeqSourceInfo { file_id, line_no });
    }
    Ok(sources)
}

fn read_seq_mmap(data: &[u8], offset: u64, max_len: usize) -> (Vec<usize>, Vec<f32>) {
    let off = offset as usize;
    if off + 4 > data.len() { return (Vec::new(), Vec::new()); }
    let len = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
    if len == 0 || len > max_len { return (Vec::new(), Vec::new()); }
    let ids_start = off + 4;
    let mask_start = ids_start + len * 4;
    if mask_start + (len.saturating_sub(1)) * 4 > data.len() { return (Vec::new(), Vec::new()); }
    let ids: Vec<usize> = data[ids_start..ids_start + len*4]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0],b[1],b[2],b[3]]) as usize)
        .collect();
    // mask has len-1 entries (one per target position)
    let mask_len = len.saturating_sub(1);
    let mask: Vec<f32> = data[mask_start..mask_start + mask_len*4]
        .chunks_exact(4)
        .map(|b| f32::from_bits(u32::from_le_bytes([b[0],b[1],b[2],b[3]])))
        .collect();
    (ids, mask)
}
