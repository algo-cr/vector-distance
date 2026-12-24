require "./vector_distance/errors"
require "./vector_distance/metric"
require "./vector_distance/kernels"
require "./vector_distance/quantization"

# Zero-dependency, pure-Crystal vector distance/similarity kernels and
# quantization primitives.
#
# Provides:
# - **Distance & similarity kernels**: `Cosine`, `L2` (Euclidean & squared L2),
#   `DotProduct` / `InnerProduct`, `L1` / `Manhattan`, `Hamming`, and `Chebyshev`
#   over `Float32`, `Float64`, and mixed-precision slices, arrays, and raw pointers
#   (including 4-way batched `Float32` pointer kernels).
# - **AArch64 NEON SIMD acceleration** with portable unrolled fallbacks across
#   cosine distance, dot product, L2, L1, Hamming, Chebyshev, L2 norm,
#   `validate_finite!`, `ScalarQuantizer`, and `ProductQuantizer`.
# - **Validation & utilities**: `validate_finite!`, `norm`, `normalize`, and
#   bracket-encoded float parsing (`parse_vector_f32`, `parse_vector_f64`).
# - **Quantization**: 1-bit binary quantization (`quantize_binary`,
#   `binary_hamming_distance`, `binary_cosine_distance`), 8-bit per-dimension
#   affine scalar quantization (`ScalarQuantizer`), and subspace product
#   quantization with Asymmetric Distance Computation (`ProductQuantizer`).
#
# ```
# require "vector-distance"
#
# a = [1.0_f32, 0.0_f32, 0.0_f32]
# b = [0.7_f32, 0.7_f32, 0.0_f32]
#
# VectorDistance.cosine_distance(a, b) # => 0.2928932188134524
# VectorDistance.l2_distance(a, b)     # => 0.7615773105863909
# VectorDistance.dot_product(a, b)     # => 0.699999988079071
# VectorDistance.distance(VectorDistance::Metric::Cosine, a, b)
#
# # 1-bit binary quantization
# qa = VectorDistance.quantize_binary(a)
# qb = VectorDistance.quantize_binary(b)
# hamming = VectorDistance.binary_hamming_distance(qa, qb)
# VectorDistance.binary_cosine_distance(hamming, a.size)
# ```
module VectorDistance
  # Semantic version of the `vector-distance` shard.
  VERSION = "0.1.0"
end
