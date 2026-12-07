//! `cs221-learned-cost`: a prefill worker-selection policy for the Dynamo KV router whose
//! per-worker cost is a small MLP over runtime routing signals.
//!
//! The picker builds one feature vector per candidate worker, runs the MLP, and picks the
//! lowest predicted cost. Two research-only knobs support training in the simulator:
//! `epsilon` picks a uniformly random worker with that probability, and `log_path` appends
//! one JSON line per routing decision with every candidate's features. Leave both unset for
//! evaluation or serving.

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dynamo_kv_router::plugins::prelude::*;
use dynamo_kv_router::plugins::worker_selection::experimental::resident_blocks::{
    RESIDENT_BLOCKS, ResidentBlocksByRow,
};
use serde::Deserialize;

pub const POLICY_TYPE: &str = "cs221-learned-cost";

/// Feature order shared with `kvroute/__init__.py`. Token quantities are in thousands.
/// `mean_*`, `idle_frac` and `num_workers_div20` describe the whole candidate set (cluster
/// pressure) and are identical for every row. `isl_over_capacity` is the request's tokens over the
/// worker's KV capacity in tokens (0 when unknown): how much of a cache one request fills.
/// `decode_cost_k` is the load input's projected KV footprint (`decode_cost_blocks`) in thousands
/// of tokens, the term Dynamo's default cost adds to the prefill term. `busy` is 1 while the
/// worker has prefill in flight: a new request then waits for the running pass, which the
/// token count alone does not price.
/// Resident-block occupancy is logged but not a model input, because Dynamo's offline replay
/// does not supply resident counts and a policy trained there would see a constant.
/// `cache_lead_k` is the worker's cached prompt tokens minus the most that any other worker
/// holds: positive by its lead on the only worker holding the longest prefix, 0 when tied for
/// it, negative by the gap otherwise.
/// A model reads the first `n` features, where `n` is its first layer's input width, so models
/// trained before the pressure features existed still load.
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "isl_k",
    "cached_k",
    "uncached_k",
    "hit_ratio",
    "cache_gap_k",
    "prefill_load_k",
    "rel_prefill_load_k",
    "active_requests",
    "mean_prefill_load_k",
    "idle_frac",
    "num_workers_div20",
    "rel_active_requests",
    "isl_over_capacity",
    "decode_cost_k",
    "busy",
    "cache_lead_k",
];
pub const NUM_FEATURES: usize = 16;

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Layer {
    /// Row-major `[out][in]`.
    weight: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    feature_mean: Vec<f64>,
    feature_std: Vec<f64>,
    layers: Vec<Layer>,
    #[serde(default)]
    epsilon: f64,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    log_path: Option<String>,
    /// KV capacity per worker in router blocks, used when a worker does not advertise one.
    #[serde(default)]
    kv_capacity_blocks: Option<u64>,
}

fn default_seed() -> u64 {
    0x5eed_c221
}

fn invalid(message: impl Into<String>) -> WorkerSelectionPolicyProviderError {
    WorkerSelectionPolicyProviderError::new(message.into())
}

/// Feed-forward network: standardize, then affine layers with ReLU between them.
struct Mlp {
    mean: Vec<f64>,
    inv_std: Vec<f64>,
    layers: Vec<Layer>,
}

impl Mlp {
    fn from_parameters(p: &Parameters) -> Result<Self, WorkerSelectionPolicyProviderError> {
        let n_in = p.feature_mean.len();
        if n_in == 0 || n_in > NUM_FEATURES || p.feature_std.len() != n_in {
            return Err(invalid(format!(
                "feature_mean and feature_std must have the same length, 1 to {NUM_FEATURES}"
            )));
        }
        if p.feature_std.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(invalid("feature_std entries must be finite and positive"));
        }
        if p.layers.is_empty() {
            return Err(invalid("layers must not be empty"));
        }
        let mut width = n_in;
        for (i, layer) in p.layers.iter().enumerate() {
            if layer.weight.is_empty() || layer.weight.len() != layer.bias.len() {
                return Err(invalid(format!("layer {i}: weight rows must match bias length")));
            }
            if layer.weight.iter().any(|row| row.len() != width) {
                return Err(invalid(format!("layer {i}: every weight row needs {width} inputs")));
            }
            let all_finite = layer.weight.iter().flatten().chain(&layer.bias).all(|v| v.is_finite());
            if !all_finite {
                return Err(invalid(format!("layer {i}: weights must be finite")));
            }
            width = layer.bias.len();
        }
        if width != 1 {
            return Err(invalid("the last layer must have exactly one output"));
        }
        Ok(Self {
            mean: p.feature_mean.clone(),
            inv_std: p.feature_std.iter().map(|s| 1.0 / s).collect(),
            layers: p.layers.clone(),
        })
    }

    fn forward(&self, x: &[f64; NUM_FEATURES]) -> f64 {
        let mut h: Vec<f64> = x[..self.mean.len()]
            .iter()
            .zip(&self.mean)
            .zip(&self.inv_std)
            .map(|((v, m), s)| (v - m) * s)
            .collect();
        let last = self.layers.len() - 1;
        for (i, layer) in self.layers.iter().enumerate() {
            let mut next: Vec<f64> = layer
                .weight
                .iter()
                .zip(&layer.bias)
                .map(|(row, b)| row.iter().zip(&h).map(|(w, v)| w * v).sum::<f64>() + b)
                .collect();
            if i != last {
                next.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            h = next;
        }
        h[0]
    }
}

/// Each row's cached tokens minus the most cached by any other row (a lone row leads by its own).
fn cache_lead(cached: &[f64]) -> Vec<f64> {
    (0..cached.len())
        .map(|row| {
            let others = (0..cached.len()).filter(|&j| j != row).map(|j| cached[j]);
            cached[row] - others.fold(0.0, f64::max)
        })
        .collect()
}

/// splitmix64; deterministic for a given seed so simulator runs are reproducible.
fn next_u64(state: &AtomicU64) -> u64 {
    let mut z = state
        .fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct LearnedCostPicker {
    model: Arc<Mlp>,
    kv_capacity_blocks: Option<u64>,
    epsilon: f64,
    rng: AtomicU64,
    log: Option<Arc<Mutex<BufWriter<std::fs::File>>>>,
}

impl WorkerPicker for LearnedCostPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE | WorkerInputs::LOAD | RESIDENT_BLOCKS
    }

    fn pick(
        &self,
        context: &WorkerSelectionContext<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let n = input.len();
        if n == 0 {
            return Err(WorkerSelectionPolicyError::failed("no eligible worker"));
        }
        let cache = input
            .cache()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
        let load = input
            .load()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;

        // The router passes candidates in hash-map order, which changes from process to process.
        // Sums, ties and exploration go in worker order instead, so a seeded replay makes the same
        // picks in every run.
        let workers: Vec<_> = input.candidates().iter().map(|c| c.worker()).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&row| workers[row]);

        let block_size = f64::from(context.block_size());
        let isl = context.isl_tokens() as f64;
        let cached: Vec<f64> = (0..n)
            .map(|row| {
                let blocks = cache.get(row).map_or(0.0, |c| c.device_overlap_blocks());
                (blocks * block_size).min(isl)
            })
            .collect();
        let prefill_load: Vec<f64> = load.iter().map(|l| l.active_prefill_tokens() as f64).collect();
        let best_cached = cached.iter().copied().fold(0.0, f64::max);
        let lead = cache_lead(&cached);
        let min_load = prefill_load.iter().copied().fold(f64::INFINITY, f64::min);
        let mean_load = order.iter().map(|&row| prefill_load[row]).sum::<f64>() / n as f64;
        let idle_frac = prefill_load.iter().filter(|l| **l == 0.0).count() as f64 / n as f64;
        let active: Vec<f64> = load.iter().map(|l| l.active_requests() as f64).collect();
        let decode_cost: Vec<f64> = load.iter().map(|l| l.decode_cost_blocks()).collect();
        let mean_active = order.iter().map(|&row| active[row]).sum::<f64>() / n as f64;
        let resident: Vec<Option<u64>> = (0..n).map(|row| input.resident_blocks(row)).collect();
        let capacity: Vec<Option<u64>> = (0..n)
            .map(|row| input.info(row).and_then(|info| info.total_kv_blocks()).or(self.kv_capacity_blocks))
            .collect();
        let occupancy: Vec<f64> = resident
            .iter()
            .zip(&capacity)
            .map(|(r, c)| match (r, c) {
                (Some(r), Some(c)) if *c > 0 => (*r as f64 / *c as f64).min(1.0),
                _ => 0.0,
            })
            .collect();
        let block_tokens = f64::from(context.block_size());

        let features: Vec<[f64; NUM_FEATURES]> = (0..n)
            .map(|row| {
                [
                    isl / 1e3,
                    cached[row] / 1e3,
                    (isl - cached[row]).max(0.0) / 1e3,
                    cached[row] / isl.max(1.0),
                    (best_cached - cached[row]) / 1e3,
                    prefill_load[row] / 1e3,
                    (prefill_load[row] - min_load) / 1e3,
                    active[row],
                    mean_load / 1e3,
                    idle_frac,
                    n as f64 / 20.0,
                    active[row] - mean_active,
                    capacity[row].map_or(0.0, |c| isl / (c as f64 * block_tokens).max(1.0)),
                    decode_cost[row] * block_tokens / 1e3,
                    if prefill_load[row] > 0.0 { 1.0 } else { 0.0 },
                    lead[row] / 1e3,
                ]
            })
            .collect();
        let costs: Vec<f64> = features.iter().map(|f| self.model.forward(f)).collect();
        // Break ties at random, as Dynamo's default picker does: taking the first row would send
        // every tie (e.g. several idle workers with no cached prefix) to the lowest-index worker.
        let min_cost = costs.iter().copied().fold(f64::INFINITY, f64::min);
        let tied: Vec<usize> = order.iter().copied().filter(|&row| costs[row] == min_cost).collect();
        let greedy = match tied.len() {
            0 => 0,
            1 => tied[0],
            k => tied[(next_u64(&self.rng) % k as u64) as usize],
        };

        let explore =
            self.epsilon > 0.0 && (next_u64(&self.rng) >> 11) as f64 / (1u64 << 53) as f64 <= self.epsilon;
        let row = if explore { order[(next_u64(&self.rng) % n as u64) as usize] } else { greedy };

        if let Some(log) = &self.log
            && !context.is_preview()
        {
            let workers: Vec<u64> = workers.iter().map(|w| w.worker_id).collect();
            let line = serde_json::json!({
                "rid": context.request_id(),
                "workers": workers,
                "features": features,
                "costs": costs,
                "chosen": row,
                "explore": explore,
                "resident_blocks": resident,
                "capacity_blocks": capacity,
                "kv_occupancy": occupancy,
            });
            if let Ok(mut w) = log.lock() {
                // Flush per line so the file is complete as soon as the replay returns.
                let _ = writeln!(w, "{line}").and_then(|_| w.flush());
            }
        }
        Ok(row)
    }
}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    if !(0.0..=1.0).contains(&parameters.epsilon) {
        return Err(invalid("epsilon must be between 0.0 and 1.0"));
    }
    let model = Arc::new(Mlp::from_parameters(&parameters)?);
    let log = match &parameters.log_path {
        Some(path) => {
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| invalid(format!("cannot open log_path {path}: {e}")))?;
            Some(Arc::new(Mutex::new(BufWriter::new(file))))
        }
        None => None,
    };
    let epsilon = parameters.epsilon;
    let seed = parameters.seed;
    let kv_capacity_blocks = parameters.kv_capacity_blocks;

    Ok(Arc::new(
        move |config: &SelectionConfig, worker_type, _partition| {
            WorkerSelectionPolicy::new(
                config.clone(),
                worker_type.as_str(),
                Vec::new(),
                Box::new(LearnedCostPicker {
                    model: model.clone(),
                    kv_capacity_blocks,
                    epsilon,
                    rng: AtomicU64::new(seed),
                    log: log.clone(),
                }),
            )
        },
    ))
}

/// Catalog entry point linked into the Dynamo Python bindings as
/// `dynamo-worker-selection-policy-catalog`.
pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection(POLICY_TYPE, Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(weights: [f64; NUM_FEATURES]) -> Mlp {
        // Full-width model.
        Mlp {
            mean: vec![0.0; NUM_FEATURES],
            inv_std: vec![1.0; NUM_FEATURES],
            layers: vec![Layer { weight: vec![weights.to_vec()], bias: vec![0.5] }],
        }
    }

    #[test]
    fn linear_forward_is_dot_plus_bias() {
        let mut w = [0.0; NUM_FEATURES];
        w[0] = 1.0;
        w[2] = 2.0;
        w[5] = 3.0;
        let m = linear(w);
        let mut x = [9.0; NUM_FEATURES];
        x[2] = 1.0;
        x[5] = 2.0;
        assert!((m.forward(&x) - (1.0 * 9.0 + 2.0 * 1.0 + 3.0 * 2.0 + 0.5)).abs() < 1e-12);
    }

    #[test]
    fn hidden_layer_applies_relu() {
        let m = Mlp {
            mean: vec![0.0; NUM_FEATURES],
            inv_std: vec![1.0; NUM_FEATURES],
            layers: vec![
                Layer {
                    weight: vec![vec![1.0; NUM_FEATURES], vec![-1.0; NUM_FEATURES]],
                    bias: vec![0.0, 0.0],
                },
                Layer { weight: vec![vec![1.0, 1.0]], bias: vec![0.0] },
            ],
        };
        let x = [1.0; NUM_FEATURES];
        assert_eq!(m.forward(&x), NUM_FEATURES as f64);
    }

    #[test]
    fn narrow_model_reads_feature_prefix() {
        let m = Mlp {
            mean: vec![0.0; 8],
            inv_std: vec![1.0; 8],
            layers: vec![Layer { weight: vec![vec![1.0; 8]], bias: vec![0.0] }],
        };
        let mut x = [1.0; NUM_FEATURES];
        x[8] = 100.0; // beyond the model's width: ignored
        assert_eq!(m.forward(&x), 8.0);
    }

    #[test]
    fn cache_lead_is_margin_over_best_other_row() {
        assert_eq!(cache_lead(&[7.0, 3.0, 5.0]), vec![2.0, -4.0, -2.0]);
        assert_eq!(cache_lead(&[5.0, 3.0, 5.0]), vec![0.0, -2.0, 0.0]);
        assert_eq!(cache_lead(&[4.0]), vec![4.0]);
    }

    #[test]
    fn registers_policy_once() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();
        assert!(register(&mut registry).is_err());
    }
}
