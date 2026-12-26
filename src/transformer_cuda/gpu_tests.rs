use super::*;

#[test]
#[ignore = "requires CUDA"]
fn ce_matches_inference_and_accumulates_across_microbatches() {
    let mut model = TransformerModel::new(97, 64, 4, 2, 256, 256);
    let ids = vec![2, 5, 17, 8, 6, 4, 22];
    let last = ids.len() - 1;
    let prefix = &ids[..last];
    let gpu = model.forward_gpu(prefix);
    let (cpu, _) = model.forward_seq(prefix);
    let (_, kv) = model.forward_seq(&prefix[..last - 1]);
    let (cached, _) = model.step(prefix[last - 1], &kv);
    for ((a, b), c) in gpu.iter().zip(cpu).zip(cached) {
        assert!((a - b).abs() < 0.05 && (b - c).abs() < 1e-4);
    }
    let max = gpu.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = gpu.iter().map(|x| (x - max).exp()).sum();
    let expected = max + sum.ln() - gpu[ids[last]];
    let mut mask = vec![0.0; last];
    mask[last - 1] = 1.0;
    let eval = model.eval_batch_masked(&[ids.clone()], &[mask.clone()]);
    assert!((eval - expected).abs() < 0.01);
    assert_eq!(model.train_batch_masked(&[ids.clone()], &[vec![0.0; last]], 1e-3), 0.0);
    let zero_lr = model.train_batch_masked(&[ids.clone()], &[mask.clone()], 0.0);
    assert!((zero_lr - eval).abs() < 0.01);
    assert_eq!(model.adam_step, 0);

    let copies = model.ids_buf.len() / model.max_seq_len + 1;
    let loss = model.train_batch_masked(&vec![ids.clone(); copies], &vec![mask; copies], 1e-4);
    assert_eq!(model.adam_step, 1);
    assert!((loss - expected).abs() < 0.01);
    let grad = download_f32(&model.stream, &model.d_logits);
    let row = (last - 1) * model.vocab_size;
    assert!(grad[..row].iter().all(|&x| x == 0.0));
    let xn = download_f16(&model.stream, &model.x_norm_buf);
    let embed = download_f32(&model.stream, &model.g_embed);
    for (i, &logit) in gpu.iter().enumerate() {
        let derivative = (logit - max).exp() / sum - f32::from(i == ids[last]);
        assert!((grad[row + i] - derivative).abs() < 0.003);
        // Rows absent from the input prefix receive only the tied output gradient.
        if prefix.contains(&i) { continue; }
        for j in 0..model.d_model {
            let expected = copies as f32 * grad[row + i] * xn[(last - 1) * model.d_model + j];
            assert!((embed[i * model.d_model + j] - expected).abs() < 0.01);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn checkpoint_roundtrip_and_inference_only_buffers() -> anyhow::Result<()> {
    let mut tok = Tokenizer::with_vocab(512);
    tok.feed_batch(&vec!["вопрос ответ".to_owned(); 5]);
    tok.freeze();
    let ids = tok.encode("вопрос ответ");
    let mut model = TransformerModel::new(tok.vocab_size(), 64, 4, 1, 256, 32);
    let mask = vec![1.0; ids.len() - 1];
    assert!(model.train_batch_masked(&[ids.clone()], &[mask], 1e-4).is_finite());
    let path = std::env::temp_dir().join(format!("aria-{}.gguf", uuid::Uuid::new_v4()));
    let path = path.to_str().unwrap();
    model.save_checkpoint(path, &tok)?;
    let (resume, _) = TransformerModel::load_checkpoint_for_training(path)?;
    assert_eq!(resume.adam_step, 1);
    assert_eq!(model.training_snapshot(), resume.training_snapshot());
    let (mut infer, _) = TransformerModel::load_checkpoint(path)?;
    assert!(infer.save_checkpoint(path, &tok).is_err());
    infer.enable_lora(24);
    infer.free_training_buffers();
    assert_eq!(model.forward_gpu(&ids), infer.forward_gpu(&ids));
    let mut bytes = fs::read(path)?;
    let name = b"token_embd.weight";
    let pos = bytes.windows(name.len()).position(|w| w == name).unwrap();
    let size = pos + name.len() + 4;
    bytes[size..size + 8].copy_from_slice(&2u64.to_le_bytes());
    fs::write(path, &bytes)?;
    assert!(TransformerModel::load_checkpoint(path).is_err());
    bytes[pos] = b'_';
    fs::write(path, &bytes)?;
    assert!(TransformerModel::load_checkpoint(path).is_err());
    fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn adam_uses_independent_clips_and_f32_moments() {
    let mut model = TransformerModel::new(97, 64, 4, 1, 256, 32);
    let g = &mut model.grads[0];
    let mut qkv = vec![0.0; g.g_w_qkv.len()];
    qkv[..2].copy_from_slice(&[3.0, -4.0]);
    let mut out = vec![0.0; g.g_w_out.len()];
    out[0] = 0.125;
    model.stream.memcpy_htod(&qkv, &mut g.g_w_qkv).unwrap();
    model.stream.memcpy_htod(&out, &mut g.g_w_out).unwrap();
    let before = download_f32(&model.stream, &model.layers[0].w_qkv_master);
    assert!(model.apply_gradients(1e-4));
    let layer = &model.layers[0];
    let m = download_f32(&model.stream, &layer.m_w_qkv);
    let v = download_f32(&model.stream, &layer.v_w_qkv);
    let w = download_f32(&model.stream, &layer.w_qkv_master);
    for (i, x) in [0.3f32, -0.4].into_iter().enumerate() {
        assert!((m[i] - 0.1 * x).abs() < 1e-7);
        assert!((v[i] - 0.001 * x * x).abs() < 1e-8);
        assert!((w[i] - (before[i] - 1e-4 * x.signum())).abs() < 1e-7);
    }
    assert_eq!(&before[2..], &w[2..]);
    let m_out = download_f32(&model.stream, &layer.m_w_out);
    assert!((m_out[0] - 0.0125).abs() < 1e-7);
}

#[test]
#[ignore = "requires CUDA"]
fn invalid_gradient_rejects_whole_update() {
    let mut model = TransformerModel::new(97, 64, 4, 1, 256, 256);
    let initial = model.training_snapshot();
    let mut grad = vec![1.0; model.grads[0].g_w_ff2.len()];
    grad[0] = f32::NAN;
    grad[1] = f32::INFINITY;
    model.stream.memcpy_htod(&grad, &mut model.grads[0].g_w_ff2).unwrap();
    assert!(!model.apply_gradients(1e-4));
    assert_eq!(model.adam_step, 0);
    assert_eq!(initial, model.training_snapshot());
    let counts = model.stream.clone_dtoh(&model.nonfinite_count).unwrap();
    assert_eq!(counts.iter().sum::<i32>(), 2);
}
