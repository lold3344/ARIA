use super::TransformerModel;
use std::cmp::Ordering;

impl TransformerModel {
    pub fn sample_greedy(&self, logits: &[f32]) -> usize {
        greedy(logits)
    }

    pub fn sample_top_k(&self, logits: &[f32], temperature: f32, k: usize) -> usize {
        sample(logits, temperature, k, 1.0, rand::random())
    }

    pub fn sample_top_p(&self, logits: &[f32], temperature: f32, p: f32) -> usize {
        sample(logits, temperature, logits.len(), p, rand::random())
    }
}

fn candidates(logits: &[f32]) -> impl Iterator<Item = (usize, f64)> + '_ {
    logits
        .iter()
        .enumerate()
        .filter_map(|(id, &value)| value.is_finite().then_some((id, f64::from(value))))
}

fn best_first(a: &(usize, f64), b: &(usize, f64)) -> Ordering {
    if a.1 == b.1 {
        a.0.cmp(&b.0)
    } else {
        b.1.total_cmp(&a.1)
    }
}

fn greedy(logits: &[f32]) -> usize {
    candidates(logits)
        .min_by(best_first)
        .map_or(0, |(id, _)| id)
}

fn sample(logits: &[f32], temperature: f32, k: usize, p: f32, draw: f64) -> usize {
    if k <= 1 || !temperature.is_finite() || temperature <= 0.0 || !p.is_finite() || p <= 0.0 {
        return greedy(logits);
    }

    let mut ranked: Vec<_> = candidates(logits).collect();
    ranked.sort_unstable_by(best_first);
    ranked.truncate(k);
    let Some(&(best, max)) = ranked.first() else {
        return 0;
    };

    // Reuse the scores for cumulative softmax weights, without normalizing twice.
    let temperature = f64::from(temperature.max(1e-3));
    let mut total = 0.0;
    for (_, score) in &mut ranked {
        total += ((*score - max) / temperature).exp();
        *score = total;
    }
    if p < 1.0 {
        let threshold = f64::from(p) * total;
        let cutoff = ranked.partition_point(|&(_, mass)| mass < threshold);
        total = ranked[cutoff].1;
    }
    let target = draw * total;
    let index = ranked.partition_point(|&(_, mass)| mass <= target);
    ranked.get(index).map_or(best, |&(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::{greedy, sample};
    use std::f32::{INFINITY, NAN, NEG_INFINITY};

    #[test]
    fn ignores_non_finite_logits() {
        let logits = [NAN, INFINITY, -5.0, NEG_INFINITY];
        assert_eq!(greedy(&logits), 2);
        assert_eq!(sample(&logits, 1.0, usize::MAX, 1.0, 0.99), 2);
        assert_eq!(sample(&logits, 1.0, logits.len(), 0.9, 0.99), 2);
    }

    #[test]
    fn ties_favor_smallest_id_at_cutoff() {
        let logits = [NEG_INFINITY, -0.0, 0.0, 0.0, 0.0];
        assert_eq!(greedy(&logits), 1);
        assert_eq!(sample(&logits, 1.0, 2, 1.0, 0.99), 2);
        assert_eq!(sample(&logits, 1.0, logits.len(), 0.5, 0.99), 2);
        assert_eq!(sample(&logits, 1.0, logits.len(), 0.51, 0.99), 3);
    }

    #[test]
    fn empty_or_fully_masked_returns_zero() {
        for logits in [&[][..], &[NEG_INFINITY; 3], &[NAN, INFINITY]] {
            assert_eq!(greedy(logits), 0);
            assert_eq!(sample(logits, 1.0, 4, 1.0, 0.5), 0);
            assert_eq!(sample(logits, 1.0, logits.len(), 0.9, 0.5), 0);
        }
    }

    #[test]
    fn zero_k_or_invalid_parameters_fall_back_to_greedy() {
        let logits = [1.0, 2.0, 2.0];
        assert_eq!(sample(&logits, 1.0, 0, 1.0, 0.99), 1);
        for invalid in [NAN, INFINITY, NEG_INFINITY, -1.0, 0.0] {
            assert_eq!(sample(&logits, invalid, 3, 1.0, 0.99), 1);
            assert_eq!(sample(&logits, 1.0, 3, invalid, 0.99), 1);
        }
    }
}
