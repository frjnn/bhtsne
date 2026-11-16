//! Benchmarks the spectral embedding across graph sizes and embedding dimensionalities.
mod common;

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use bhtsne::{Dim, Morton, SpectralBlock, tSNE};

use common::{euclidean, lcg};

const DIM: usize = 128;
const PERPLEXITY: f32 = 30.0;
const THETA: f32 = 0.5;
const SIZES: [usize; 6] = [500, 1000, 2000, 4000, 10000, 20000];

fn bench_spectral_init<const D: usize>(c: &mut Criterion)
where
    Dim<D>: Morton<D> + SpectralBlock,
{
    let mut group = c.benchmark_group(format!("spectral_init_d{D}"));
    for &n in &SIZES {
        let data = lcg(n, DIM, 0xDEAD_BEEF);
        let samples: Vec<&[f32]> = data.chunks(DIM).collect();

        let mut tsne: tSNE<f32, &[f32], D> = tSNE::new(&samples);
        tsne.perplexity(PERPLEXITY)
            .epochs(0)
            .barnes_hut(THETA, |a, b| euclidean(a, b));

        group.throughput(Throughput::Elements((n * D) as u64));
        group.bench_with_input(BenchmarkId::new(format!("d{D}"), n), &tsne, |b, t| {
            b.iter(|| black_box(t.spectral_embedding()));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_spectral_init::<2>,
    bench_spectral_init::<3>,
    bench_spectral_init::<4>
);
criterion_main!(benches);
