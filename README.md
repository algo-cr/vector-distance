# vector-distance

Zero-dependency, pure-Crystal vector distance/similarity kernels and quantization primitives.

## Features

- **Distance & Similarity Kernels (`VectorDistance`)**
  - Metrics (`VectorDistance::Metric`): `Cosine`, `L2`, `DotProduct` (`InnerProduct`), `L1` (`Manhattan`), `Hamming`, `Chebyshev`
  - Unrolled SIMD-friendly `Float32` / `Float64` (and mixed-precision) slice, array, and raw pointer kernels, including 4-way batched pointer kernels (`dot_product_f32_ptr_x4`, `l2_squared_f32_ptr_x4`)
  - Full AArch64 NEON SIMD acceleration (with portable unrolled fallbacks) across cosine distance (single-pass `Float32` with `Float64` accumulation), dot product, L2 / squared L2, L1, Hamming, Chebyshev, L2 norm, `validate_finite!`, SQ8 asymmetric and quantized dot-product kernels (`Float32`/`Int16`/`Int8` × `Int8`), and PQ training, encoding, and L2/dot ADC table construction (`sub_dim == 4`)
  - Finiteness validation (`validate_finite!`), L2 normalization (`norm`, `normalize`), and bracket-vector parsing (`parse_vector_f32`, `parse_vector_f64`)
- **Quantization Primitives**
  - 1-bit Binary Quantization (`quantize_binary`, `binary_hamming_distance`, `binary_cosine_distance`)
  - 8-bit Per-Dimension Affine Scalar Quantization (`ScalarQuantizer` — SQ8, 4x compression, asymmetric L2 & dot product, plus SIMD quantized dot-product kernels)
  - Product Quantization (`ProductQuantizer` — k-means++ training, subspace codebooks, L2/Dot/L1 ADC lookup tables, single and 4-way batched ADC evaluation)

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  vector-distance:
    github: algo-cr/vector-distance
    version: ~> 1.0.0
```

Then run `shards install`.

## Usage

```crystal
require "vector-distance"

a = [1.0_f32, 0.0_f32, 0.0_f32]
b = [0.7_f32, 0.7_f32, 0.0_f32]

VectorDistance.cosine_distance(a, b) # => ~0.2929
VectorDistance.l2_distance(a, b)     # => ~0.7616
VectorDistance.dot_product(a, b)     # => ~0.7000
VectorDistance.distance(VectorDistance::Metric::Cosine, a, b)

# 1-bit binary quantization
qa = VectorDistance.quantize_binary(a)
qb = VectorDistance.quantize_binary(b)
hamming = VectorDistance.binary_hamming_distance(qa, qb)
est_cos = VectorDistance.binary_cosine_distance(hamming, a.size)

# 8-bit scalar quantization (SQ8)
sq = VectorDistance::ScalarQuantizer.new
sq.train([a, b])
code = sq.encode(a)
sq.asymmetric_l2_squared(b, code)

# Product quantization (PQ) with ADC
vectors = Array(Array(Float32)).new(64) do |i|
  Array(Float32).new(32) { |d| Math.sin((i + 1) * (d + 1) * 0.1).to_f32 }
end
query = vectors[0]

pq = VectorDistance::ProductQuantizer.new(m: 8, ksub: 16)
pq.train(vectors)
pq_code = pq.encode(vectors[1])
table = pq.build_l2_table(query)
pq.adc_distance(table, pq_code)
```

## Development & Benchmarks

```sh
crystal tool format --check src spec bench
crystal spec --verbose
crystal spec -Dexecution_context --verbose
crystal build --release -Dexecution_context bench/benchmark.cr -o /tmp/vector_distance_bench
/tmp/vector_distance_bench
/tmp/vector_distance_bench --json
```

## License

MIT — see [LICENSE](LICENSE).
