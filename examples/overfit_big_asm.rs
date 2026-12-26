mod common;

// Historical command name. The transformer uses a tied head, not adaptive
// softmax; exercise answer-only training on the large vocabulary instead.
fn main() {
    common::overfit(7530, 1024, 2048, 32, 20, 10, 100, 10);
}
