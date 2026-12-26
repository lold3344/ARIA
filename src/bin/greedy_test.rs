#![recursion_limit = "256"]

pub mod inference;
use aria::transformer_cuda::TransformerModel;

fn main() -> anyhow::Result<()> {
    let (model_path, _) = inference::arguments()?;
    let (mut model, mut tokenizer) = TransformerModel::load_checkpoint(&model_path)?;
    model.free_training_buffers();

    for prompt in inference::TEST_PROMPTS {
        inference::generate(&mut model, &mut tokenizer, prompt, 50, |model, logits, _| {
            model.sample_greedy(logits)
        });
    }
    Ok(())
}
