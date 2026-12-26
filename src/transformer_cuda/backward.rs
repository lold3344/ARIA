use super::*;
use cudarc::cublas::StridedBatchedConfig;

// Row-major strided batch: C = op(A) @ op(B). All derivatives stay in f32.
fn batched(
    blas: &CudaBlas, a: &CudaSlice<f32>, b: &CudaSlice<f32>, c: &mut CudaSlice<f32>,
    batch: usize, m: usize, k: usize, n: usize, ta: bool, tb: bool,
) {
    use cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
    assert!(a.len() >= batch*m*k && b.len() >= batch*k*n && c.len() >= batch*m*n);
    let cfg = StridedBatchedConfig::<f32> {
        gemm: GemmConfig {
            transa: if tb { CUBLAS_OP_T } else { CUBLAS_OP_N },
            transb: if ta { CUBLAS_OP_T } else { CUBLAS_OP_N },
            m: n as i32, n: m as i32, k: k as i32,
            alpha: 1.0, beta: 0.0,
            lda: if tb { k } else { n } as i32,
            ldb: if ta { m } else { k } as i32,
            ldc: n as i32,
        },
        stride_a: (k*n) as i64, stride_b: (m*k) as i64, stride_c: (m*n) as i64,
        batch_size: batch as i32,
    };
    unsafe { blas.gemm_strided_batched(cfg, b, a, c).unwrap(); }
}

impl TransformerModel {
    pub(super) fn backward(&mut self, cn: usize, t: usize) {
        let (d, ff, h, dh, v) = (self.d_model, self.ffn_dim, self.num_heads, self.head_dim, self.vocab_size);
        let (nt, nh) = (cn * t, cn * h);
        let stream = &self.stream;
        let f = &self.fns;
        let blas = &self.blas;
        let dx = &mut self.dx_buf;
        let dy = &mut self.d_norm;
        let tmp = &mut self.d_tmp;
        let cast = &mut self.cast_buf;
        // Expand the saved forward activations one at a time, not a second copy per layer.
        let expand = |src: &CudaSlice<f16>, dst: &mut CudaSlice<f32>, n: usize| {
            assert!(src.len() >= n && dst.len() >= n);
            unsafe { stream.launch_builder(&f.f16_to_f32).arg(src).arg(dst).arg(&(n as i32)).launch(cfg1d(n)).unwrap(); }
        };
        let bias = |grad: &CudaSlice<f32>, out: &mut CudaSlice<f32>| {
            let size = out.len();
            unsafe { stream.launch_builder(&f.bias_grad).arg(grad).arg(out)
                .arg(&(nt as i32)).arg(&(size as i32)).launch(cfg1d(size)).unwrap(); }
        };
        let norm = |dx: &mut CudaSlice<f32>, dy: &CudaSlice<f32>, x: &CudaSlice<f16>,
                    mean: &CudaSlice<f32>, rstd: &CudaSlice<f32>, gamma: &CudaSlice<f16>,
                    dg: &mut CudaSlice<f32>, db: &mut CudaSlice<f32>| {
            unsafe {
                stream.launch_builder(&f.ln_bwd_dx).arg(dx).arg(dy).arg(x).arg(mean).arg(rstd).arg(gamma)
                    .arg(&(nt as i32)).arg(&(d as i32)).launch(cfg_ln(nt)).unwrap();
                stream.launch_builder(&f.ln_param_grad).arg(dg).arg(db).arg(dy).arg(x).arg(mean).arg(rstd)
                    .arg(&(nt as i32)).arg(&(d as i32))
                    .launch(LaunchConfig { grid_dim: (d as u32,1,1), block_dim: (256,1,1), shared_mem_bytes: 2048 }).unwrap();
            }
        };
        // Tied embeddings accumulate both the output projection and input lookup gradients.
        expand(&self.x_norm_buf, cast, nt*d);
        gemm_f32(blas, &self.d_logits, cast, &mut self.g_embed, v, nt, d, true, false, 1.0, 1.0);
        gemm_f32(blas, &self.d_logits, &self.embed_master, dy, nt, v, d, false, false, 1.0, 0.0);
        stream.memset_zeros(&mut *dx).unwrap();
        norm(dx, dy, &self.x_buf, &self.lnf_mean, &self.lnf_rstd, &self.ln_f_g, &mut self.g_ln_f_g, &mut self.g_ln_f_b);

        let heads = LaunchConfig { grid_dim: (nt as u32,h as u32,1), block_dim: (dh as u32,1,1), shared_mem_bytes: 0 };
        for li in (0..self.num_layers).rev() {
            let a = &self.acts[li];
            let l = &self.layers[li];
            let g = &mut self.grads[li];
            bias(dx, &mut g.g_b_ff2);
            expand(&a.ff1_act, cast, nt*ff);
            gemm_f32(blas, cast, dx, &mut g.g_w_ff2, ff, nt, d, true, false, 1.0, 1.0);
            gemm_f32(blas, dx, &l.w_ff2_master, tmp, nt, d, ff, false, true, 1.0, 0.0);
            unsafe { stream.launch_builder(&f.gelu_bwd_ow).arg(&mut *tmp).arg(&a.ff1)
                .arg(&((nt*ff) as i32)).launch(cfg1d(nt*ff)).unwrap(); }
            bias(tmp, &mut g.g_b_ff1);
            expand(&a.xn2, cast, nt*d);
            gemm_f32(blas, cast, tmp, &mut g.g_w_ff1, d, nt, ff, true, false, 1.0, 1.0);
            gemm_f32(blas, tmp, &l.w_ff1_master, dy, nt, ff, d, false, true, 1.0, 0.0);
            norm(dx, dy, &a.x_mid, &a.ln2_mean, &a.ln2_rstd, &l.ln2_g, &mut g.g_ln2_g, &mut g.g_ln2_b);

            bias(dx, &mut g.g_b_out);
            expand(&a.attn_out, cast, nt*d);
            gemm_f32(blas, cast, dx, &mut g.g_w_out, d, nt, d, true, false, 1.0, 1.0);
            gemm_f32(blas, dx, &l.w_out_master, dy, nt, d, d, false, true, 1.0, 0.0);
            let ctx = &mut self.d_ctx_buf;
            unsafe { stream.launch_builder(&f.heads_split_nb).arg(&*dy).arg(&mut *ctx)
                .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32)).launch(heads).unwrap(); }

            // dV = P^T dCtx, dP = dCtx V^T. The softmax derivative overwrites dP.
            expand(&a.scores, cast, nh*t*t);
            batched(blas, cast, ctx, &mut self.dv_buf, nh, t, t, dh, true, false);
            expand(&a.v, cast, nt*d);
            let dp = &mut self.d_attn_buf;
            batched(blas, ctx, cast, dp, nh, t, dh, t, false, true);
            let scale = 1.0 / (dh as f32).sqrt();
            unsafe { stream.launch_builder(&f.attn_sfx_bwd).arg(&mut *dp).arg(&a.scores)
                .arg(&(nh as i32)).arg(&(t as i32)).arg(&scale).launch(cfg_attn_sfx(nh,t)).unwrap(); }
            expand(&a.k, cast, nt*d);
            batched(blas, dp, cast, &mut self.dq_buf, nh, t, t, dh, false, false);
            expand(&a.q, cast, nt*d);
            batched(blas, dp, cast, &mut self.dk_buf, nh, t, t, dh, true, false);
            unsafe { stream.launch_builder(&f.qkv_grad_merge_nb)
                .arg(&self.dq_buf).arg(&self.dk_buf).arg(&self.dv_buf).arg(&mut *tmp)
                .arg(&(nt as i32)).arg(&(t as i32)).arg(&(h as i32)).arg(&(dh as i32)).launch(heads).unwrap(); }
            bias(tmp, &mut g.g_b_qkv);
            expand(&a.xn1, cast, nt*d);
            gemm_f32(blas, cast, tmp, &mut g.g_w_qkv, d, nt, 3*d, true, false, 1.0, 1.0);
            gemm_f32(blas, tmp, &l.w_qkv_master, dy, nt, 3*d, d, false, true, 1.0, 0.0);
            norm(dx, dy, &a.x_pre, &a.ln1_mean, &a.ln1_rstd, &l.ln1_g, &mut g.g_ln1_g, &mut g.g_ln1_b);
        }
        let cfg = LaunchConfig { grid_dim: (nt as u32,d.div_ceil(256) as u32,1), block_dim: (256.min(d) as u32,1,1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&f.emb_bwd_f32).arg(&*dx).arg(&self.ids_buf).arg(&mut self.g_embed)
                .arg(&(nt as i32)).arg(&(d as i32)).launch(cfg).unwrap();
            stream.launch_builder(&f.pos_grad_f32_nb).arg(&*dx).arg(&mut self.g_pos)
                .arg(&(nt as i32)).arg(&(t as i32)).arg(&(d as i32)).launch(cfg).unwrap();
        }
    }
}
