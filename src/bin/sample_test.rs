#![recursion_limit = "256"]

pub mod inference;
use aria::transformer_cuda::TransformerModel;

fn main() -> anyhow::Result<()> {
    let (model_path, _) = inference::arguments()?;
    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint(&model_path)?;
    model.free_training_buffers();

    for &(k, temp) in &[(10, 0.7f32), (20, 0.7), (20, 1.0), (20, 1.3)] {
        println!("\n=== top-k={}  temp={:.1} ===", k, temp);
        for prompt in inference::TEST_PROMPTS {
            inference::generate(&mut model, &mut tokenizer, prompt, 40, |model, logits, _| {
                model.sample_top_k(logits, temp, k)
            });
        }
    }

    for &(p, temp) in &[(0.9f32, 0.7f32), (0.9, 1.0)] {
        println!("\n=== top-p={:.2}  temp={:.1} ===", p, temp);
        for prompt in inference::TEST_PROMPTS {
            inference::generate(&mut model, &mut tokenizer, prompt, 40, |model, logits, _| {
                model.sample_top_p(logits, temp, p)
            });
        }
    }
    Ok(())
}
