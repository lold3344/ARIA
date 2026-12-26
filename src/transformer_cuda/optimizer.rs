use super::*;

// Keeping the gradient type here (rather than passing arbitrary slices through
// a launch macro) makes a half/float mismatch a Rust type error.
struct Parameter<'a> {
    name: String,
    weight: &'a mut CudaSlice<f16>,
    master: &'a mut CudaSlice<f32>,
    m: &'a mut CudaSlice<f32>,
    v: &'a mut CudaSlice<f32>,
    grad: &'a mut CudaSlice<f32>,
}

impl TransformerModel {
    pub fn training_snapshot(&self) -> Vec<(String, Vec<f32>)> {
        assert!(self.training_state, "training_snapshot requires training state");
        let mut tensors = vec![("embed".into(), download_f32(&self.stream, &self.embed_master))];
        for (i, l) in self.layers.iter().enumerate() {
            for (name, buf) in [
                ("w_qkv", &l.w_qkv_master), ("w_out", &l.w_out_master),
                ("w_ff1", &l.w_ff1_master), ("w_ff2", &l.w_ff2_master),
                ("m_w_qkv", &l.m_w_qkv),
            ] {
                tensors.push((format!("blk.{i}.{name}"), download_f32(&self.stream, buf)));
            }
        }
        tensors
    }

    pub(super) fn apply_gradients(&mut self, lr: f32) -> bool {
        const CLIP: f32 = 0.5;
        let step = self.adam_step + 1;
        if !lr.is_finite() || lr <= 0.0 {
            eprintln!("[ERROR] step {step}: invalid learning rate {lr}");
            return false;
        }
        let bc1 = 1.0 - 0.9f32.powi(step);
        let bc2 = 1.0 - 0.999f32.powi(step);
        let mut params = Vec::with_capacity(self.grad_norm_sq.len());
        macro_rules! param {
            ($name:expr, $w:expr, $master:expr, $m:expr, $v:expr, $grad:expr) => {
                params.push(Parameter {
                    name: $name.into(), weight: &mut $w, master: &mut $master,
                    m: &mut $m, v: &mut $v, grad: &mut $grad,
                });
            };
        }
        param!("embed", self.embed, self.embed_master, self.m_embed, self.v_embed, self.g_embed);
        param!("pos", self.pos_embed, self.pos_embed_master, self.m_pos, self.v_pos, self.g_pos);
        param!("ln_f_g", self.ln_f_g, self.ln_f_g_master, self.m_ln_f_g, self.v_ln_f_g, self.g_ln_f_g);
        param!("ln_f_b", self.ln_f_b, self.ln_f_b_master, self.m_ln_f_b, self.v_ln_f_b, self.g_ln_f_b);
        for (i, (l, g)) in self.layers.iter_mut().zip(&mut self.grads).enumerate() {
            macro_rules! layer {
                ($w:ident, $master:ident, $m:ident, $v:ident, $grad:ident) => {
                    param!(format!("blk.{i}.{}", stringify!($w)), l.$w, l.$master, l.$m, l.$v, g.$grad);
                };
            }
            layer!(w_qkv, w_qkv_master, m_w_qkv, v_w_qkv, g_w_qkv);
            layer!(w_out, w_out_master, m_w_out, v_w_out, g_w_out);
            layer!(w_ff1, w_ff1_master, m_w_ff1, v_w_ff1, g_w_ff1);
            layer!(w_ff2, w_ff2_master, m_w_ff2, v_w_ff2, g_w_ff2);
            layer!(b_qkv, b_qkv_master, m_b_qkv, v_b_qkv, g_b_qkv);
            layer!(b_out, b_out_master, m_b_out, v_b_out, g_b_out);
            layer!(b_ff1, b_ff1_master, m_b_ff1, v_b_ff1, g_b_ff1);
            layer!(b_ff2, b_ff2_master, m_b_ff2, v_b_ff2, g_b_ff2);
            layer!(ln1_g, ln1_g_master, m_ln1_g, v_ln1_g, g_ln1_g);
            layer!(ln1_b, ln1_b_master, m_ln1_b, v_ln1_b, g_ln1_b);
            layer!(ln2_g, ln2_g_master, m_ln2_g, v_ln2_g, g_ln2_g);
            layer!(ln2_b, ln2_b_master, m_ln2_b, v_ln2_b, g_ln2_b);
        }
        assert_eq!(params.len(), self.grad_norm_sq.len());
        let stream = &self.stream;
        stream.memset_zeros(&mut self.grad_norm_sq).unwrap();
        stream.memset_zeros(&mut self.nonfinite_count).unwrap();
        for (i, p) in params.iter().enumerate() {
            let n = p.grad.len();
            assert_eq!([p.weight.len(), p.master.len(), p.m.len(), p.v.len()], [n; 4]);
            unsafe {
                stream.launch_builder(&self.fns.tensor_norm)
                    .arg(&*p.grad).arg(&mut self.grad_norm_sq).arg(&mut self.nonfinite_count)
                    .arg(&(i as i32)).arg(&(n as i32)).launch(cfg_reduce(n)).unwrap();
            }
        }
        // Read all norms together before changing any parameter or moment.
        let squares = stream.clone_dtoh(&self.grad_norm_sq).unwrap();
        if squares.iter().any(|sq| !sq.is_finite()) {
            let counts = stream.clone_dtoh(&self.nonfinite_count).unwrap();
            for (i, p) in params.iter().enumerate() {
                if !squares[i].is_finite() {
                    eprintln!("[WARN] step {step}: {} non-finite norm, {} invalid gradients; skipping batch", p.name, counts[i]);
                }
            }
            return false;
        }
        let log = step == 1 || step % 100 == 0;
        for (i, p) in params.iter_mut().enumerate() {
            let n = p.master.len();
            let norm = squares[i].sqrt();
            let scale = if norm > CLIP { CLIP / norm } else { 1.0 };
            if log { eprintln!("[grad] step={step} {} norm={norm:.3e} scale={scale:.3e}", p.name); }
            unsafe {
                stream.launch_builder(&self.fns.adam_f32_f32)
                    .arg(&mut *p.master).arg(&mut *p.m).arg(&mut *p.v).arg(&*p.grad)
                    .arg(&lr).arg(&0.9f32).arg(&0.999f32).arg(&1e-8f32).arg(&bc1).arg(&bc2)
                    .arg(&(n as i32)).arg(&mut self.nonfinite_count).arg(&(i as i32)).arg(&scale)
                    .launch(cfg1d(n)).unwrap();
                stream.launch_builder(&self.fns.f32_to_f16)
                    .arg(&*p.master).arg(&mut *p.weight).arg(&(n as i32)).launch(cfg1d(n)).unwrap();
            }
        }
        let counts = stream.clone_dtoh(&self.nonfinite_count).unwrap();
        if counts.iter().any(|&count| count != 0) {
            for (p, count) in params.iter().zip(counts) {
                if count > 0 {
                    eprintln!("[ERROR] step {step}: {} skipped {count} invalid Adam updates", p.name);
                }
            }
            // A partial Adam update must never be saved or resumed.
            self.training_state = false;
            return false;
        }
        self.adam_step = step;
        true
    }
}
