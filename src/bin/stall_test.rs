use aria::transformer_cuda::TransformerModel;
use std::collections::BTreeMap;

const VOCAB: usize = 1592;
const WIDTH: usize = 352;
const LAYERS: usize = 6;
const SEQ_LEN: usize = 32;
const STEPS: usize = 20;
const MATRICES: [&str; 4] = ["w_qkv", "w_out", "w_ff1", "w_ff2"];

type Batch = (Vec<Vec<usize>>, Vec<Vec<f32>>);
type Snapshot = BTreeMap<String, Vec<f32>>;

fn batch(id: usize) -> Batch {
    // Two full micro-batches; mask out the prefix of each next-token task.
    (0..8)
        .map(|row| {
            let start = (id * 8 + row) * SEQ_LEN;
            let tokens: Vec<_> = (0..SEQ_LEN).map(|t| 8 + start + t).collect();
            let mut mask = vec![1.0; SEQ_LEN - 1];
            mask[..8 + row + id].fill(0.0);
            (tokens, mask)
        })
        .unzip()
}

fn snapshot(model: &TransformerModel) -> Snapshot {
    let mut tensors = Snapshot::new();
    for (name, values) in model.training_snapshot() {
        assert!(!values.is_empty(), "empty tensor: {name}");
        assert!(values.iter().all(|x| x.is_finite()), "non-finite: {name}");
        assert!(tensors.insert(name, values).is_none(), "duplicate tensor");
    }
    tensors
}

fn stddev(values: &[f32]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let sum_sq = values
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>();
    (sum_sq / n).sqrt()
}

fn main() -> anyhow::Result<()> {
    if let Some(path) = std::env::args().nth(1) {
        let (model, _) = TransformerModel::load_checkpoint_for_training(&path)?;
        let trained = snapshot(&model);
        let embed_std = stddev(&trained["embed"]);
        let ratio = embed_std / (2.0 / model.d_model as f64).sqrt();
        println!("std(embed)={embed_std:.6e} ({ratio:.4}x sqrt(2/d))");
        for li in 0..model.num_layers {
            let moment = &trained[&format!("blk.{li}.m_w_qkv")];
            println!("blk.{li}.w_qkv std(m)={:.6e}", stddev(moment));
        }
        return Ok(());
    }
    let batches = [batch(0), batch(1)];
    let mut model = TransformerModel::new(VOCAB, WIDTH, 8, LAYERS, 4 * WIDTH, SEQ_LEN);
    let initial = snapshot(&model);

    for step in 0..STEPS {
        let id = step % batches.len();
        let (seqs, masks) = &batches[id];
        let loss = model.train_batch_masked(seqs, masks, 3e-4);
        println!("step={:02} batch={id} loss={loss:.6}", step + 1);
        assert!(loss.is_finite(), "non-finite loss at step {}", step + 1);
    }

    let trained = snapshot(&model);
    let embed_std = stddev(&trained["embed"]);
    let ratio = embed_std / (2.0 / WIDTH as f64).sqrt();
    println!("std(embed)={embed_std:.6e} ({ratio:.4}x sqrt(2/d))");
    let mut stalled = Vec::new();
    for li in 0..LAYERS {
        let moment = &trained[&format!("blk.{li}.m_w_qkv")];
        println!("blk.{li}.w_qkv std(m)={:.6e}", stddev(moment));
        for matrix in MATRICES {
            let name = format!("blk.{li}.{matrix}");
            let before = &initial[&name];
            let after = &trained[&name];
            assert_eq!(before.len(), after.len(), "size changed: {name}");
            let delta = before
                .iter()
                .zip(after)
                .map(|(&a, &b)| (f64::from(b) - f64::from(a)).abs())
                .fold(0.0, f64::max);
            println!("  {name} max_abs_delta={delta:.6e}");
            if delta == 0.0 {
                stalled.push(name);
            }
        }
    }
    let total = LAYERS * MATRICES.len();
    println!("updated f32 master matrices: {}/{total}", total - stalled.len());
    assert!(stalled.is_empty(), "stalled matrices: {}", stalled.join(", "));
    assert!(initial["embed"] != trained["embed"], "stalled embedding");
    drop(initial);

    let (seqs, masks) = &batches[0];
    let loss = model.eval_batch_masked(seqs, masks);
    assert!(loss.is_finite(), "non-finite eval loss: {loss}");
    let evaluated = snapshot(&model);
    assert_eq!(trained.len(), evaluated.len(), "eval changed tensor count");
    for (name, before) in &trained {
        let after = &evaluated[name];
        assert!(
            before
                .iter()
                .map(|x| x.to_bits())
                .eq(after.iter().map(|x| x.to_bits())),
            "eval changed {name}"
        );
    }
    println!("PASS: eval loss={loss:.6}, master weights and QKV moments unchanged");
    Ok(())
}
