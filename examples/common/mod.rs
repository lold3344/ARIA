use aria::transformer_cuda::TransformerModel;

pub fn overfit(
    vocab: usize,
    width: usize,
    hidden: usize,
    batch: usize,
    seq_len: usize,
    prefix: usize,
    steps: usize,
    log_every: usize,
) {
    let mut model = TransformerModel::new(vocab, width, width / 64, 1, hidden, seq_len);
    let sequences = vec![(0..seq_len).collect(); batch];
    let mut mask = vec![1.0; seq_len - 1];
    mask[..prefix].fill(0.0);
    let masks = vec![mask; batch];
    for step in 0..steps {
        let loss = model.train_batch_masked(&sequences, &masks, 1e-3);
        assert!(loss.is_finite(), "invalid loss at step {step}");
        if step % log_every == 0 || loss < 0.5 {
            println!("step {step:4} loss={loss:.6}");
        }
        if loss < 0.5 {
            break;
        }
    }
}
