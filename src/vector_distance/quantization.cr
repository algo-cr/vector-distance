require "math"
require "random"

module VectorDistance
  # ------------------------------------------------------------------
  # Binary, SQ8, and Product Quantization Kernels
  # ------------------------------------------------------------------

  # 1-bit Binary Quantization: packs each coordinate `vec[i] >= threshold` into
  # a single bit inside `ceil(vec.size / 64)` `UInt64` words (32x compression vs
  # `Float32`).
  #
  # Returns an empty `Array(UInt64)` for an empty vector.
  # Raises `ArgumentError` if `vec` contains any `NaN` or infinite values.
  #
  # ```
  # a = [1.0_f32, -2.0_f32, 0.5_f32, -0.1_f32]
  # b = [0.2_f32, -0.5_f32, -0.1_f32, -3.0_f32]
  # qa = VectorDistance.quantize_binary(a)
  # qb = VectorDistance.quantize_binary(b)
  # hamming = VectorDistance.binary_hamming_distance(qa, qb) # => 1
  # VectorDistance.binary_cosine_distance(hamming, a.size)   # => ~0.2929
  # ```
  def self.quantize_binary(vec : Array(Float32) | Slice(Float32), threshold : Float32 = 0.0_f32) : Array(UInt64)
    validate_finite!(vec)
    n = vec.size
    return [] of UInt64 if n == 0
    words = (n + 63) >> 6
    result = Array(UInt64).new(words, 0_u64)
    ptr = vec.to_unsafe
    optr = result.to_unsafe
    i = 0
    while i < n
      if ptr[i] >= threshold
        optr[i >> 6] |= (1_u64 << (i & 63))
      end
      i += 1
    end
    result
  end

  # Computes the hardware-popcount Hamming distance (total differing bits)
  # between two equal-length bit-packed `UInt64` binary codes.
  #
  # Raises `ArgumentError` if `a` and `b` have different word counts.
  def self.binary_hamming_distance(a : Slice(UInt64) | Array(UInt64), b : Slice(UInt64) | Array(UInt64)) : Int32
    n = check_same_dims(a.size, b.size)
    pa = a.to_unsafe
    pb = b.to_unsafe
    dist = 0
    i = 0
    limit = n & ~3
    while i < limit
      dist += (pa[i] ^ pb[i]).popcount.to_i32 +
              (pa[i + 1] ^ pb[i + 1]).popcount.to_i32 +
              (pa[i + 2] ^ pb[i + 2]).popcount.to_i32 +
              (pa[i + 3] ^ pb[i + 3]).popcount.to_i32
      i += 4
    end
    while i < n
      dist += (pa[i] ^ pb[i]).popcount.to_i32
      i += 1
    end
    dist
  end

  # Estimates cosine distance in `[0.0, 2.0]` from a binary Hamming distance
  # over `dim` dimensions via the Goemans-Williamson angular identity:
  # `1.0 - cos(pi * hamming_dist / dim)`.
  #
  # Returns `1.0` when `dim <= 0`.
  def self.binary_cosine_distance(hamming_dist : Int32, dim : Int32) : Float64
    return 1.0 if dim <= 0
    (1.0 - Math.cos(Math::PI * hamming_dist.to_f64 / dim.to_f64)).clamp(0.0, 2.0)
  end

  # Standalone 8-bit per-dimension affine Scalar Quantizer (`SQ8`: `Float32` ->
  # `Int8`, 4x memory compression).
  #
  # During `#train`, records per-dimension `[min, max]` bounds and maps each
  # coordinate linearly onto `Int8` (`-128..127`), storing precomputed `scales`,
  # `inv_scales`, and signed `offsets` (`mins[d] + 128.0 * scales[d]`) so that
  # reconstruction is `x_hat[d] = offsets[d] + code[d] * scales[d]`.
  #
  # Supports AArch64 NEON FMA-accelerated asymmetric L2 / dot-product evaluation
  # as well as low-level `Float32`/`Int16`/`Int8` × `Int8` pointer kernels for
  # batched query scans.
  #
  # ```
  # vectors = [
  #   [1.0_f32, 0.0_f32, 2.0_f32, -1.0_f32],
  #   [0.5_f32, 1.5_f32, -0.5_f32, 0.25_f32],
  # ]
  # sq = VectorDistance::ScalarQuantizer.new
  # sq.train(vectors)
  # code = sq.encode(vectors[0])
  # approx = sq.decode(code)
  # sq.asymmetric_l2_squared(vectors[1], code)
  # ```
  class ScalarQuantizer
    # Number of vector dimensions learned during `#train` (`0` before training).
    getter dimension : Int32 = 0

    # Returns `true` after `#train` has completed.
    getter? trained : Bool = false

    # Per-dimension minimum values observed across the training set.
    getter mins : Array(Float32)

    # Per-dimension quantization step sizes `(max[d] - min[d]) / 255.0_f32`
    # (`0.0_f32` for constant dimensions).
    getter scales : Array(Float32)

    # Per-dimension reciprocal step sizes `1.0_f32 / scales[d]`
    # (`0.0_f32` for constant dimensions).
    getter inv_scales : Array(Float32)

    # Per-dimension signed reconstruction offsets `mins[d] + 128.0_f32 * scales[d]`
    # such that `x_hat[d] = offsets[d] + code[d].to_f32 * scales[d]`.
    getter offsets : Array(Float32)

    # Creates an untrained `ScalarQuantizer`. Call `#train` before encoding,
    # decoding, or evaluating asymmetric distances.
    def initialize
      @mins = [] of Float32
      @scales = [] of Float32
      @inv_scales = [] of Float32
      @offsets = [] of Float32
    end

    # Trains per-dimension affine quantization parameters from `vectors`.
    #
    # Raises `ArgumentError` if `vectors` is empty, contains 0-dimensional
    # vectors, has inconsistent dimensions, or contains any `NaN` or infinite value.
    def train(vectors : Array(Array(Float32))) : Nil
      raise ArgumentError.new("Cannot train ScalarQuantizer on empty vector set") if vectors.empty?
      dim = vectors[0].size
      raise ArgumentError.new("Cannot train ScalarQuantizer on 0-dim vectors") if dim == 0
      vectors.each do |v|
        raise ArgumentError.new("Vector dimension mismatch: expected #{dim}, got #{v.size}") unless v.size == dim
        VectorDistance.validate_finite!(v)
      end

      mins = Array(Float32).new(dim, Float32::INFINITY)
      maxs = Array(Float32).new(dim, -Float32::INFINITY)
      vectors.each do |vec|
        vptr = vec.to_unsafe
        d = 0
        while d < dim
          val = vptr[d]
          mins[d] = val if val < mins[d]
          maxs[d] = val if val > maxs[d]
          d += 1
        end
      end

      @dimension = dim
      @mins = mins
      @scales = Array(Float32).new(dim) do |d|
        span = maxs[d] - mins[d]
        span > 0.0_f32 ? (span / 255.0_f32) : 0.0_f32
      end
      @inv_scales = Array(Float32).new(dim) do |d|
        s = @scales[d]
        s > 0.0_f32 ? (1.0_f32 / s) : 0.0_f32
      end
      @offsets = Array(Float32).new(dim) do |d|
        @mins[d] + 128.0_f32 * @scales[d]
      end
      @trained = true
    end

    # Encodes a full-precision `Float32` vector into an `Array(Int8)` SQ8 code.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` on dimension mismatch or non-finite values.
    def encode(vec : Array(Float32) | Slice(Float32)) : Array(Int8)
      raise Error.new("ScalarQuantizer must be trained before encoding") unless @trained
      raise ArgumentError.new("Vector dimension mismatch: expected #{@dimension}, got #{vec.size}") unless vec.size == @dimension
      VectorDistance.validate_finite!(vec)
      result = Array(Int8).new(@dimension, -128_i8)
      encode_into(vec.to_unsafe, result.to_unsafe)
      result
    end

    # Zero-allocation pointer encoder: quantizes `dimension` contiguous floats
    # from `src` into `dst`.
    #
    # Performs no bounds or training-state checks; callers must ensure `#trained?`
    # is `true` and both buffers hold at least `#dimension` elements.
    @[AlwaysInline]
    def encode_into(src : Pointer(Float32), dst : Pointer(Int8)) : Nil
      dim = @dimension
      mins = @mins.to_unsafe
      inv_s = @inv_scales.to_unsafe
      d = 0
      while d < dim
        inv = inv_s[d]
        if inv == 0.0_f32
          dst[d] = -128_i8
        else
          q = ((src[d] - mins[d]) * inv).round.to_i32.clamp(0, 255) - 128
          dst[d] = q.to_i8
        end
        d += 1
      end
    end

    # Reconstructs an approximate `Array(Float32)` vector from an SQ8 `code`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `code.size != dimension`.
    def decode(code : Array(Int8) | Slice(Int8)) : Array(Float32)
      raise Error.new("ScalarQuantizer must be trained before decoding") unless @trained
      raise ArgumentError.new("Code dimension mismatch: expected #{@dimension}, got #{code.size}") unless code.size == @dimension
      cptr = code.to_unsafe
      mins = @mins.to_unsafe
      scales = @scales.to_unsafe
      Array(Float32).new(@dimension) do |d|
        mins[d] + (cptr[d].to_i32 + 128).to_f32 * scales[d]
      end
    end

    # Computes asymmetric squared L2 distance between full-precision `query`
    # and an SQ8-encoded `code`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `query` or `code` does not match `#dimension`.
    def asymmetric_l2_squared(query : Array(Float32) | Slice(Float32), code : Array(Int8) | Slice(Int8)) : Float64
      raise Error.new("ScalarQuantizer must be trained before distance evaluation") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      raise ArgumentError.new("Code dimension mismatch: expected #{@dimension}, got #{code.size}") unless code.size == @dimension
      asymmetric_l2_squared_ptr(query.to_unsafe, code.to_unsafe)
    end

    # Zero-allocation pointer variant of `#asymmetric_l2_squared` (AArch64 NEON
    # FMA accelerated with a 4x-unrolled portable fallback).
    #
    # Performs no bounds or training-state checks; callers must ensure `#trained?`
    # is `true` and both pointers reference at least `#dimension` elements.
    @[AlwaysInline]
    def asymmetric_l2_squared_ptr(qptr : Pointer(Float32), cptr : Pointer(Int8)) : Float64
      dim = @dimension
      offsets = @offsets.to_unsafe
      scales = @scales.to_unsafe
      d = 0
      sum = 0.0_f32
      {% if flag?(:aarch64) %}
        limit16 = dim & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "movi v1.4s, #0\n" \
            "movi v2.4s, #0\n" \
            "movi v3.4s, #0\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "mov x12, $4\n" \
            "mov x13, $5\n" \
            "1:\n" \
            "ldr q16, [x10], #16\n" \
            "ldp q4, q5, [x11], #32\n" \
            "ldp q6, q7, [x9], #32\n" \
            "subs x13, x13, #1\n" \
            "fsub v4.4s, v6.4s, v4.4s\n" \
            "fsub v5.4s, v7.4s, v5.4s\n" \
            "sxtl v17.8h, v16.8b\n" \
            "sxtl2 v16.8h, v16.16b\n" \
            "sxtl v18.4s, v17.4h\n" \
            "sxtl2 v19.4s, v17.8h\n" \
            "sxtl v20.4s, v16.4h\n" \
            "sxtl2 v21.4s, v16.8h\n" \
            "scvtf v18.4s, v18.4s\n" \
            "scvtf v19.4s, v19.4s\n" \
            "scvtf v20.4s, v20.4s\n" \
            "scvtf v21.4s, v21.4s\n" \
            "ldp q6, q7, [x12], #32\n" \
            "fmls v4.4s, v18.4s, v6.4s\n" \
            "fmls v5.4s, v19.4s, v7.4s\n" \
            "fmla v0.4s, v4.4s, v4.4s\n" \
            "fmla v1.4s, v5.4s, v5.4s\n" \
            "ldp q4, q5, [x11], #32\n" \
            "ldp q6, q7, [x9], #32\n" \
            "fsub v4.4s, v6.4s, v4.4s\n" \
            "fsub v5.4s, v7.4s, v5.4s\n" \
            "ldp q6, q7, [x12], #32\n" \
            "fmls v4.4s, v20.4s, v6.4s\n" \
            "fmls v5.4s, v21.4s, v7.4s\n" \
            "fmla v2.4s, v4.4s, v4.4s\n" \
            "fmla v3.4s, v5.4s, v5.4s\n" \
            "b.ne 1b\n" \
            "fadd v0.4s, v0.4s, v1.4s\n" \
            "fadd v2.4s, v2.4s, v3.4s\n" \
            "fadd v0.4s, v0.4s, v2.4s\n" \
            "faddp v0.4s, v0.4s, v0.4s\n" \
            "faddp ${0:s}, v0.2s\n"
                  : "=&w"(sum)
                  : "r"(qptr), "r"(cptr), "r"(offsets), "r"(scales), "r"(iters)
                  : "x9", "x10", "x11", "x12", "x13",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                    "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
          )
          d = limit16
        end
      {% else %}
        limit4 = dim & ~3
        s0 = 0.0_f32
        s1 = 0.0_f32
        s2 = 0.0_f32
        s3 = 0.0_f32
        while d < limit4
          df0 = qptr[d] - (offsets[d] + cptr[d].to_f32 * scales[d])
          df1 = qptr[d + 1] - (offsets[d + 1] + cptr[d + 1].to_f32 * scales[d + 1])
          df2 = qptr[d + 2] - (offsets[d + 2] + cptr[d + 2].to_f32 * scales[d + 2])
          df3 = qptr[d + 3] - (offsets[d + 3] + cptr[d + 3].to_f32 * scales[d + 3])
          s0 += df0 * df0
          s1 += df1 * df1
          s2 += df2 * df2
          s3 += df3 * df3
          d += 4
        end
        sum = (s0 + s1) + (s2 + s3)
      {% end %}
      res = sum.to_f64
      while d < dim
        v = offsets[d] + cptr[d].to_f32 * scales[d]
        diff = qptr[d].to_f64 - v.to_f64
        res += diff * diff
        d += 1
      end
      res
    end

    # Computes asymmetric inner (dot) product between full-precision `query`
    # and an SQ8-encoded `code`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `query` or `code` does not match `#dimension`.
    def asymmetric_dot_product(query : Array(Float32) | Slice(Float32), code : Array(Int8) | Slice(Int8)) : Float64
      raise Error.new("ScalarQuantizer must be trained before distance evaluation") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      raise ArgumentError.new("Code dimension mismatch: expected #{@dimension}, got #{code.size}") unless code.size == @dimension
      asymmetric_dot_product_ptr(query.to_unsafe, code.to_unsafe)
    end

    # Zero-allocation pointer variant of `#asymmetric_dot_product` (AArch64 NEON
    # FMA accelerated with a 4x-unrolled portable fallback).
    #
    # Performs no bounds or training-state checks; callers must ensure `#trained?`
    # is `true` and both pointers reference at least `#dimension` elements.
    @[AlwaysInline]
    def asymmetric_dot_product_ptr(qptr : Pointer(Float32), cptr : Pointer(Int8)) : Float64
      dim = @dimension
      offsets = @offsets.to_unsafe
      scales = @scales.to_unsafe
      d = 0
      sum = 0.0_f32
      {% if flag?(:aarch64) %}
        limit16 = dim & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "movi v1.4s, #0\n" \
            "movi v2.4s, #0\n" \
            "movi v3.4s, #0\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "mov x12, $4\n" \
            "mov x13, $5\n" \
            "1:\n" \
            "ldr q16, [x10], #16\n" \
            "ldp q4, q5, [x11], #32\n" \
            "ldp q6, q7, [x12], #32\n" \
            "subs x13, x13, #1\n" \
            "sxtl v17.8h, v16.8b\n" \
            "sxtl2 v16.8h, v16.16b\n" \
            "sxtl v18.4s, v17.4h\n" \
            "sxtl2 v19.4s, v17.8h\n" \
            "sxtl v20.4s, v16.4h\n" \
            "sxtl2 v21.4s, v16.8h\n" \
            "scvtf v18.4s, v18.4s\n" \
            "scvtf v19.4s, v19.4s\n" \
            "scvtf v20.4s, v20.4s\n" \
            "scvtf v21.4s, v21.4s\n" \
            "fmla v4.4s, v18.4s, v6.4s\n" \
            "fmla v5.4s, v19.4s, v7.4s\n" \
            "ldp q6, q7, [x9], #32\n" \
            "fmla v0.4s, v6.4s, v4.4s\n" \
            "fmla v1.4s, v7.4s, v5.4s\n" \
            "ldp q4, q5, [x11], #32\n" \
            "ldp q6, q7, [x12], #32\n" \
            "fmla v4.4s, v20.4s, v6.4s\n" \
            "fmla v5.4s, v21.4s, v7.4s\n" \
            "ldp q6, q7, [x9], #32\n" \
            "fmla v2.4s, v6.4s, v4.4s\n" \
            "fmla v3.4s, v7.4s, v5.4s\n" \
            "b.ne 1b\n" \
            "fadd v0.4s, v0.4s, v1.4s\n" \
            "fadd v2.4s, v2.4s, v3.4s\n" \
            "fadd v0.4s, v0.4s, v2.4s\n" \
            "faddp v0.4s, v0.4s, v0.4s\n" \
            "faddp ${0:s}, v0.2s\n"
                  : "=&w"(sum)
                  : "r"(qptr), "r"(cptr), "r"(offsets), "r"(scales), "r"(iters)
                  : "x9", "x10", "x11", "x12", "x13",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                    "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
          )
          d = limit16
        end
      {% else %}
        limit4 = dim & ~3
        s0 = 0.0_f32
        s1 = 0.0_f32
        s2 = 0.0_f32
        s3 = 0.0_f32
        while d < limit4
          s0 += qptr[d] * (offsets[d] + cptr[d].to_f32 * scales[d])
          s1 += qptr[d + 1] * (offsets[d + 1] + cptr[d + 1].to_f32 * scales[d + 1])
          s2 += qptr[d + 2] * (offsets[d + 2] + cptr[d + 2].to_f32 * scales[d + 2])
          s3 += qptr[d + 3] * (offsets[d + 3] + cptr[d + 3].to_f32 * scales[d + 3])
          d += 4
        end
        sum = (s0 + s1) + (s2 + s3)
      {% end %}
      res = sum.to_f64
      while d < dim
        v = offsets[d] + cptr[d].to_f32 * scales[d]
        res += qptr[d].to_f64 * v.to_f64
        d += 1
      end
      res
    end

    # Fast dot product of pre-scaled `Float32` query weights with an `Int8` SQ8 code:
    # `sum(qs[d] * code[d])`. Used for O(1)-stream query scans when `query_base` and
    # `qs[d] = query[d] * scales[d]` are precomputed once per query.
    @[AlwaysInline]
    def self.dot_f32_i8_ptr(qs : Pointer(Float32), code : Pointer(Int8), n : Int32) : Float32
      d = 0
      sum = 0.0_f32
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "movi v1.4s, #0\n" \
            "movi v2.4s, #0\n" \
            "movi v3.4s, #0\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "1:\n" \
            "ldr q16, [x10], #16\n" \
            "ldp q4, q5, [x9], #32\n" \
            "ldp q6, q7, [x9], #32\n" \
            "subs x11, x11, #1\n" \
            "sxtl v17.8h, v16.8b\n" \
            "sxtl2 v16.8h, v16.16b\n" \
            "sxtl v18.4s, v17.4h\n" \
            "sxtl2 v19.4s, v17.8h\n" \
            "sxtl v20.4s, v16.4h\n" \
            "sxtl2 v21.4s, v16.8h\n" \
            "scvtf v18.4s, v18.4s\n" \
            "scvtf v19.4s, v19.4s\n" \
            "scvtf v20.4s, v20.4s\n" \
            "scvtf v21.4s, v21.4s\n" \
            "fmla v0.4s, v4.4s, v18.4s\n" \
            "fmla v1.4s, v5.4s, v19.4s\n" \
            "fmla v2.4s, v6.4s, v20.4s\n" \
            "fmla v3.4s, v7.4s, v21.4s\n" \
            "b.ne 1b\n" \
            "fadd v0.4s, v0.4s, v1.4s\n" \
            "fadd v2.4s, v2.4s, v3.4s\n" \
            "fadd v0.4s, v0.4s, v2.4s\n" \
            "faddp v0.4s, v0.4s, v0.4s\n" \
            "faddp ${0:s}, v0.2s\n"
                  : "=&w"(sum)
                  : "r"(qs), "r"(code), "r"(iters)
                  : "x9", "x10", "x11",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                    "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
          )
          d = limit16
        end
      {% else %}
        limit4 = n & ~3
        s0 = 0.0_f32
        s1 = 0.0_f32
        s2 = 0.0_f32
        s3 = 0.0_f32
        while d < limit4
          s0 += qs[d] * code[d].to_f32
          s1 += qs[d + 1] * code[d + 1].to_f32
          s2 += qs[d + 2] * code[d + 2].to_f32
          s3 += qs[d + 3] * code[d + 3].to_f32
          d += 4
        end
        sum = (s0 + s1) + (s2 + s3)
      {% end %}
      while d < n
        sum += qs[d] * code[d].to_f32
        d += 1
      end
      sum
    end

    # Fast Int16 x Int8 dot product using baseline ARMv8.0 NEON `smlal` (16-bit query
    # precision, 6 NEON ops per 16 dims).
    @[AlwaysInline]
    def self.dot_i16_i8_ptr(qi : Pointer(Int16), code : Pointer(Int8), n : Int32) : Int32
      d = 0
      sum = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "movi v1.4s, #0\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "1:\n" \
            "ldp q4, q5, [x9], #32\n" \
            "ldr q6, [x10], #16\n" \
            "subs x11, x11, #1\n" \
            "sxtl v7.8h, v6.8b\n" \
            "sxtl2 v6.8h, v6.16b\n" \
            "smlal v0.4s, v4.4h, v7.4h\n" \
            "smlal2 v0.4s, v4.8h, v7.8h\n" \
            "smlal v1.4s, v5.4h, v6.4h\n" \
            "smlal2 v1.4s, v5.8h, v6.8h\n" \
            "b.ne 1b\n" \
            "add v0.4s, v0.4s, v1.4s\n" \
            "addv s0, v0.4s\n" \
            "fmov ${0:w}, s0\n"
                  : "=&r"(sum)
                  : "r"(qi), "r"(code), "r"(iters)
                  : "x9", "x10", "x11", "v0", "v1", "v4", "v5", "v6", "v7", "cc", "memory"
          )
          d = limit16
        end
      {% end %}
      while d < n
        sum += qi[d].to_i32 * code[d].to_i32
        d += 1
      end
      sum
    end

    # Batched 4-way Int16 x Int8 dot product: loads 16 `Int16` query weights once and
    # accumulates 4 `Int8` SQ8 codes simultaneously using baseline ARMv8.0 NEON `smlal`.
    @[AlwaysInline]
    def self.dot_i16_i8_ptr_x4(
      qi : Pointer(Int16),
      c0 : Pointer(Int8),
      c1 : Pointer(Int8),
      c2 : Pointer(Int8),
      c3 : Pointer(Int8),
      n : Int32,
    ) : {Int32, Int32, Int32, Int32}
      {% if flag?(:aarch64) %}
        d = 0
        r0 = 0
        r1 = 0
        r2 = 0
        r3 = 0
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "movi v1.4s, #0\n" \
            "movi v2.4s, #0\n" \
            "movi v3.4s, #0\n" \
            "movi v4.4s, #0\n" \
            "movi v5.4s, #0\n" \
            "movi v6.4s, #0\n" \
            "movi v7.4s, #0\n" \
            "mov x9, $4\n" \
            "mov x10, $5\n" \
            "mov x11, $6\n" \
            "mov x12, $7\n" \
            "mov x13, $8\n" \
            "mov x14, $9\n" \
            "1:\n" \
            "ldp q16, q17, [x9], #32\n" \
            "ldr q18, [x10], #16\n" \
            "ldr q20, [x11], #16\n" \
            "ldr q22, [x12], #16\n" \
            "ldr q24, [x13], #16\n" \
            "subs x14, x14, #1\n" \
            "sxtl v19.8h, v18.8b\n" \
            "sxtl2 v18.8h, v18.16b\n" \
            "sxtl v21.8h, v20.8b\n" \
            "sxtl2 v20.8h, v20.16b\n" \
            "sxtl v23.8h, v22.8b\n" \
            "sxtl2 v22.8h, v22.16b\n" \
            "sxtl v25.8h, v24.8b\n" \
            "sxtl2 v24.8h, v24.16b\n" \
            "smlal v0.4s, v16.4h, v19.4h\n" \
            "smlal v1.4s, v17.4h, v18.4h\n" \
            "smlal v2.4s, v16.4h, v21.4h\n" \
            "smlal v3.4s, v17.4h, v20.4h\n" \
            "smlal v4.4s, v16.4h, v23.4h\n" \
            "smlal v5.4s, v17.4h, v22.4h\n" \
            "smlal v6.4s, v16.4h, v25.4h\n" \
            "smlal v7.4s, v17.4h, v24.4h\n" \
            "smlal2 v0.4s, v16.8h, v19.8h\n" \
            "smlal2 v1.4s, v17.8h, v18.8h\n" \
            "smlal2 v2.4s, v16.8h, v21.8h\n" \
            "smlal2 v3.4s, v17.8h, v20.8h\n" \
            "smlal2 v4.4s, v16.8h, v23.8h\n" \
            "smlal2 v5.4s, v17.8h, v22.8h\n" \
            "smlal2 v6.4s, v16.8h, v25.8h\n" \
            "smlal2 v7.4s, v17.8h, v24.8h\n" \
            "b.ne 1b\n" \
            "add v0.4s, v0.4s, v1.4s\n" \
            "add v2.4s, v2.4s, v3.4s\n" \
            "add v4.4s, v4.4s, v5.4s\n" \
            "add v6.4s, v6.4s, v7.4s\n" \
            "addv s0, v0.4s\n" \
            "addv s2, v2.4s\n" \
            "addv s4, v4.4s\n" \
            "addv s6, v6.4s\n" \
            "fmov ${0:w}, s0\n" \
            "fmov ${1:w}, s2\n" \
            "fmov ${2:w}, s4\n" \
            "fmov ${3:w}, s6\n"
                  : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3)
                  : "r"(qi), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(iters)
                  : "x9", "x10", "x11", "x12", "x13", "x14",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                    "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                    "cc", "memory"
          )
          d = limit16
        end
        while d < n
          qv = qi[d].to_i32
          r0 += qv * c0[d].to_i32
          r1 += qv * c1[d].to_i32
          r2 += qv * c2[d].to_i32
          r3 += qv * c3[d].to_i32
          d += 1
        end
        {r0, r1, r2, r3}
      {% else %}
        {
          dot_i16_i8_ptr(qi, c0, n),
          dot_i16_i8_ptr(qi, c1, n),
          dot_i16_i8_ptr(qi, c2, n),
          dot_i16_i8_ptr(qi, c3, n),
        }
      {% end %}
    end

    # Batched 4-way Int8 x Int8 dot product using baseline ARMv8.0 NEON `smull`/`smull2` + `sadalp`
    # (exact for all `Int8` values including -128 * -128; 4 NEON ops per 16 dims per vector).
    @[AlwaysInline]
    def self.dot_i8_i8_ptr_x4(
      qi : Pointer(Int8),
      c0 : Pointer(Int8),
      c1 : Pointer(Int8),
      c2 : Pointer(Int8),
      c3 : Pointer(Int8),
      n : Int32,
    ) : {Int32, Int32, Int32, Int32}
      {% if flag?(:aarch64) %}
        d = 0
        r0 = 0
        r1 = 0
        r2 = 0
        r3 = 0
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "movi v1.4s, #0\n" \
            "movi v2.4s, #0\n" \
            "movi v3.4s, #0\n" \
            "mov x9, $4\n" \
            "mov x10, $5\n" \
            "mov x11, $6\n" \
            "mov x12, $7\n" \
            "mov x13, $8\n" \
            "mov x14, $9\n" \
            "1:\n" \
            "ldr q16, [x9], #16\n" \
            "ldr q17, [x10], #16\n" \
            "ldr q18, [x11], #16\n" \
            "ldr q19, [x12], #16\n" \
            "ldr q20, [x13], #16\n" \
            "subs x14, x14, #1\n" \
            "smull v4.8h, v16.8b, v17.8b\n" \
            "smull2 v5.8h, v16.16b, v17.16b\n" \
            "smull v6.8h, v16.8b, v18.8b\n" \
            "smull2 v7.8h, v16.16b, v18.16b\n" \
            "sadalp v0.4s, v4.8h\n" \
            "sadalp v0.4s, v5.8h\n" \
            "sadalp v1.4s, v6.8h\n" \
            "sadalp v1.4s, v7.8h\n" \
            "smull v4.8h, v16.8b, v19.8b\n" \
            "smull2 v5.8h, v16.16b, v19.16b\n" \
            "smull v6.8h, v16.8b, v20.8b\n" \
            "smull2 v7.8h, v16.16b, v20.16b\n" \
            "sadalp v2.4s, v4.8h\n" \
            "sadalp v2.4s, v5.8h\n" \
            "sadalp v3.4s, v6.8h\n" \
            "sadalp v3.4s, v7.8h\n" \
            "b.ne 1b\n" \
            "addv s0, v0.4s\n" \
            "addv s1, v1.4s\n" \
            "addv s2, v2.4s\n" \
            "addv s3, v3.4s\n" \
            "fmov ${0:w}, s0\n" \
            "fmov ${1:w}, s1\n" \
            "fmov ${2:w}, s2\n" \
            "fmov ${3:w}, s3\n"
                  : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3)
                  : "r"(qi), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(iters)
                  : "x9", "x10", "x11", "x12", "x13", "x14",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                    "v16", "v17", "v18", "v19", "v20",
                    "cc", "memory"
          )
          d = limit16
        end
        while d < n
          qv = qi[d].to_i32
          r0 += qv * c0[d].to_i32
          r1 += qv * c1[d].to_i32
          r2 += qv * c2[d].to_i32
          r3 += qv * c3[d].to_i32
          d += 1
        end
        {r0, r1, r2, r3}
      {% else %}
        r0 = 0
        r1 = 0
        r2 = 0
        r3 = 0
        d = 0
        while d < n
          qv = qi[d].to_i32
          r0 += qv * c0[d].to_i32
          r1 += qv * c1[d].to_i32
          r2 += qv * c2[d].to_i32
          r3 += qv * c3[d].to_i32
          d += 1
        end
        {r0, r1, r2, r3}
      {% end %}
    end

    # Fast `Int8` × `Int8` dot product `sum(qi[d].to_i32 * code[d].to_i32)` over
    # `n` elements using baseline ARMv8.0 NEON `smull`/`smull2` + `sadalp`
    # (exact for all `Int8` values including `-128 * -128`).
    @[AlwaysInline]
    def self.dot_i8_i8_ptr(qi : Pointer(Int8), code : Pointer(Int8), n : Int32) : Int32
      d = 0
      sum = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "movi v0.4s, #0\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "1:\n" \
            "ldr q4, [x9], #16\n" \
            "ldr q5, [x10], #16\n" \
            "subs x11, x11, #1\n" \
            "smull v6.8h, v4.8b, v5.8b\n" \
            "smull2 v7.8h, v4.16b, v5.16b\n" \
            "sadalp v0.4s, v6.8h\n" \
            "sadalp v0.4s, v7.8h\n" \
            "b.ne 1b\n" \
            "addv s0, v0.4s\n" \
            "fmov ${0:w}, s0\n"
                  : "=&r"(sum)
                  : "r"(qi), "r"(code), "r"(iters)
                  : "x9", "x10", "x11", "v0", "v4", "v5", "v6", "v7", "cc", "memory"
          )
          d = limit16
        end
      {% end %}
      while d < n
        sum += qi[d].to_i32 * code[d].to_i32
        d += 1
      end
      sum
    end
  end

  # Product Quantizer (`PQ`): partitions `dimension`-length vectors into `m` equal
  # subspaces (`sub_dim = dimension // m`) and learns up to `ksub` (`1..256`)
  # centroids per subspace via k-means++ seeding and Lloyd's iterations.
  #
  # Encodes each vector into an `m`-byte code (`4 * dimension / m`x compression
  # vs `Float32`) and supports fast Asymmetric Distance Computation (ADC) via
  # precomputed L2, inner-product, and L1 lookup tables. When `sub_dim == 4` on
  # AArch64, training, encoding, and L2/dot ADC table construction use dedicated
  # NEON SIMD kernels.
  #
  # ```
  # vectors = Array(Array(Float32)).new(64) do |i|
  #   Array(Float32).new(32) { |d| Math.sin((i + 1) * (d + 1) * 0.1).to_f32 }
  # end
  # query = vectors[0]
  #
  # pq = VectorDistance::ProductQuantizer.new(m: 8, ksub: 16)
  # pq.train(vectors)
  # code = pq.encode(vectors[1])
  # table = pq.build_l2_table(query)
  # pq.adc_distance(table, code)
  # ```
  class ProductQuantizer
    # Number of equal-width subspaces (also the byte length of each encoded PQ code).
    getter m : Int32

    # Requested maximum number of centroids per subspace (`1..256`).
    getter ksub : Int32

    # Maximum number of Lloyd's refinement iterations executed per subspace during training.
    getter max_iters : Int32

    # Full vector dimensionality learned during `#train` or `#train_contiguous`
    # (`0` before training).
    getter dimension : Int32 = 0

    # Width of each subspace (`dimension // m`, `0` before training).
    getter sub_dim : Int32 = 0

    # Effective number of centroids per subspace (`min(ksub, training_count)`,
    # `0` before training).
    getter actual_ksub : Int32 = 0

    # Returns `true` after `#train` or `#train_contiguous` has completed.
    getter? trained : Bool = false

    # Flattened codebook of `m * actual_ksub * sub_dim` `Float32` values.
    # Centroid `(sub, c)` starts at `(sub * actual_ksub + c) * sub_dim`.
    getter codebooks : Array(Float32)

    @rng : Random::PCG32

    # Creates an untrained `ProductQuantizer`.
    #
    # - `m`: number of subspaces (`>= 1`; training vector dimension must be divisible by `m`)
    # - `ksub`: maximum centroids per subspace (`1..256`, fitting in one `UInt8` index)
    # - `max_iters`: maximum Lloyd's iterations per subspace (`>= 1`)
    # - `seed`: deterministic PRNG seed for k-means++ initialization
    #
    # Raises `ArgumentError` if any hyperparameter is out of range.
    def initialize(
      @m : Int32 = 8,
      @ksub : Int32 = 256,
      @max_iters : Int32 = 20,
      seed : UInt64 = 42_u64,
    )
      raise ArgumentError.new("PQ m must be >= 1, got #{@m}") if @m < 1
      raise ArgumentError.new("PQ ksub must be in 1..256, got #{@ksub}") if @ksub < 1 || @ksub > 256
      raise ArgumentError.new("PQ max_iters must be >= 1, got #{@max_iters}") if @max_iters < 1
      @rng = Random::PCG32.new(seed)
      @codebooks = [] of Float32
    end

    # Trains all `m` sub-quantizer codebooks from `vectors`.
    #
    # Raises `ArgumentError` if `vectors` is empty, 0-dimensional, has dimension
    # not evenly divisible by `#m`, has mismatched vector lengths, or contains
    # non-finite values.
    def train(vectors : Array(Array(Float32))) : Nil
      raise ArgumentError.new("Cannot train ProductQuantizer on empty vector set") if vectors.empty?
      dim = vectors[0].size
      raise ArgumentError.new("Cannot train ProductQuantizer on 0-dim vectors") if dim == 0
      unless dim % @m == 0
        raise ArgumentError.new("Vector dimension #{dim} must be evenly divisible by PQ m=#{@m}")
      end
      vectors.each do |v|
        raise ArgumentError.new("Vector dimension mismatch: expected #{dim}, got #{v.size}") unless v.size == dim
        VectorDistance.validate_finite!(v)
      end

      n = vectors.size
      buf = Array(Float32).new(n * dim, 0.0_f32)
      bptr = buf.to_unsafe
      n.times do |i|
        (bptr + i.to_i64 * dim).copy_from(vectors[i].to_unsafe, dim)
      end
      train_contiguous(bptr, n, dim)
    end

    # Trains all `m` sub-quantizer codebooks from a contiguous row-major
    # `n * dim` `Float32` matrix.
    #
    # Sets `#actual_ksub` to `min(ksub, n)`.
    # Raises `ArgumentError` if `n <= 0`, `dim <= 0`, `dim % m != 0`, or any
    # coordinate is non-finite.
    def train_contiguous(data : Pointer(Float32), n : Int32, dim : Int32) : Nil
      raise ArgumentError.new("Cannot train ProductQuantizer on empty vector set") if n <= 0
      raise ArgumentError.new("Cannot train ProductQuantizer on 0-dim vectors") if dim <= 0
      unless dim % @m == 0
        raise ArgumentError.new("Vector dimension #{dim} must be evenly divisible by PQ m=#{@m}")
      end
      n.times { |i| VectorDistance.validate_finite!(data + i.to_i64 * dim, dim) }

      @dimension = dim
      @sub_dim = dim // @m
      k = Math.min(@ksub, n)
      @actual_ksub = k
      @codebooks = Array(Float32).new(@m * k * @sub_dim, 0.0_f32)
      cb_ptr = @codebooks.to_unsafe

      # Scratch buffers reused across all subspaces
      sub_vecs = Array(Float32).new(n * @sub_dim, 0.0_f32)
      sv_ptr = sub_vecs.to_unsafe
      min_d2 = Array(Float32).new(n, Float32::INFINITY)
      md2_ptr = min_d2.to_unsafe
      assign = Array(Int32).new(n, 0)
      assign_ptr = assign.to_unsafe
      sums = Array(Float32).new(k * @sub_dim, 0.0_f32)
      sums_ptr = sums.to_unsafe
      counts = Array(Int32).new(k, 0)
      counts_ptr = counts.to_unsafe
      sd = @sub_dim

      @m.times do |sub|
        sub_off = sub * sd
        n.times do |i|
          (sv_ptr + i.to_i64 * sd).copy_from(data + i.to_i64 * dim + sub_off, sd)
        end

        cptr = cb_ptr + (sub.to_i64 * k * sd)

        # k-means++ seeding for subspace `sub`
        first = (@rng.next_u % n.to_u32).to_i32
        cptr.copy_from(sv_ptr + first.to_i64 * sd, sd)

        min_d2.fill(Float32::INFINITY)
        (1...k).each do |ci|
          prev_c = cptr + (ci - 1).to_i64 * sd
          total_d2 = update_min_d2_kmeanspp(sv_ptr, prev_c, md2_ptr, n, sd)

          chosen = if total_d2 <= 0.0
                     ci % n
                   else
                     r = @rng.next_float * total_d2
                     acc = 0.0
                     pick = n - 1
                     n.times do |i|
                       acc += md2_ptr[i].to_f64
                       if acc >= r
                         pick = i
                         break
                       end
                     end
                     pick
                   end
          (cptr + ci.to_i64 * sd).copy_from(sv_ptr + chosen.to_i64 * sd, sd)
        end

        # Lloyd's iterations for subspace `sub`
        assign.fill(0)
        @max_iters.times do
          changed = false
          sums.fill(0.0_f32)
          counts.fill(0)

          i = 0
          {% if flag?(:aarch64) %}
            if sd == 4 && k >= 4
              limit2 = n & ~1
              while i < limit2
                v0 = sv_ptr + i.to_i64 * 4
                v1 = v0 + 4
                c0, c1 = find_nearest_centroid_sd4_x2(v0, v1, cptr, k)
                if assign_ptr[i] != c0
                  assign_ptr[i] = c0
                  changed = true
                end
                counts_ptr[c0] += 1
                sb0 = c0 * 4
                sums_ptr[sb0] += v0[0]
                sums_ptr[sb0 + 1] += v0[1]
                sums_ptr[sb0 + 2] += v0[2]
                sums_ptr[sb0 + 3] += v0[3]

                if assign_ptr[i + 1] != c1
                  assign_ptr[i + 1] = c1
                  changed = true
                end
                counts_ptr[c1] += 1
                sb1 = c1 * 4
                sums_ptr[sb1] += v1[0]
                sums_ptr[sb1 + 1] += v1[1]
                sums_ptr[sb1 + 2] += v1[2]
                sums_ptr[sb1 + 3] += v1[3]
                i += 2
              end
            end
          {% end %}
          while i < n
            vptr = sv_ptr + i.to_i64 * sd
            best_c = find_nearest_centroid_ptr(vptr, cptr, k, sd)
            if assign_ptr[i] != best_c
              assign_ptr[i] = best_c
              changed = true
            end
            counts_ptr[best_c] += 1
            sbase = best_c * sd
            d_idx = 0
            while d_idx < sd
              sums_ptr[sbase + d_idx] += vptr[d_idx]
              d_idx += 1
            end
            i += 1
          end

          k.times do |c|
            cnt = counts_ptr[c]
            next if cnt == 0
            inv = 1.0_f32 / cnt.to_f32
            cbase = cptr + c.to_i64 * sd
            sbase = c * sd
            d_idx = 0
            while d_idx < sd
              cbase[d_idx] = sums_ptr[sbase + d_idx] * inv
              d_idx += 1
            end
          end

          break unless changed
        end
      end

      @trained = true
    end

    # Updates `min_d2[i] = min(min_d2[i], l2_sq(sv[i], prev_c))` and returns `sum(min_d2)`.
    @[AlwaysInline]
    private def update_min_d2_kmeanspp(
      sv_ptr : Pointer(Float32),
      prev_c : Pointer(Float32),
      md2_ptr : Pointer(Float32),
      n : Int32,
      sd : Int32,
    ) : Float64
      i = 0
      total_f32 = 0.0_f32
      {% if flag?(:aarch64) %}
        if sd == 4 && n >= 4
          limit4 = n & ~3
          iters = (limit4 >> 2).to_u64
          asm(
            "ldr q16, [$1]\n" \
            "movi v0.4s, #0\n" \
            "mov x9, $2\n" \
            "mov x10, $3\n" \
            "mov x11, $4\n" \
            "1:\n" \
            "ldp q17, q18, [x9], #32\n" \
            "ldp q19, q20, [x9], #32\n" \
            "ldr q21, [x10]\n" \
            "subs x11, x11, #1\n" \
            "fsub v17.4s, v17.4s, v16.4s\n" \
            "fsub v18.4s, v18.4s, v16.4s\n" \
            "fsub v19.4s, v19.4s, v16.4s\n" \
            "fsub v20.4s, v20.4s, v16.4s\n" \
            "fmul v17.4s, v17.4s, v17.4s\n" \
            "fmul v18.4s, v18.4s, v18.4s\n" \
            "fmul v19.4s, v19.4s, v19.4s\n" \
            "fmul v20.4s, v20.4s, v20.4s\n" \
            "faddp v17.4s, v17.4s, v18.4s\n" \
            "faddp v19.4s, v19.4s, v20.4s\n" \
            "faddp v17.4s, v17.4s, v19.4s\n" \
            "fmin v21.4s, v21.4s, v17.4s\n" \
            "str q21, [x10], #16\n" \
            "fadd v0.4s, v0.4s, v21.4s\n" \
            "b.ne 1b\n" \
            "faddp v0.4s, v0.4s, v0.4s\n" \
            "faddp ${0:s}, v0.2s\n"
                  : "=&w"(total_f32)
                  : "r"(prev_c), "r"(sv_ptr), "r"(md2_ptr), "r"(iters)
                  : "x9", "x10", "x11",
                    "v0", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
          )
          i = limit4
        end
      {% end %}
      total = total_f32.to_f64
      while i < n
        d2 = VectorDistance.l2_squared_f32_ptr(sv_ptr + i.to_i64 * sd, prev_c, sd)
        md2_ptr[i] = d2 if d2 < md2_ptr[i]
        total += md2_ptr[i].to_f64
        i += 1
      end
      total
    end

    # Batched 2-vector branchless NEON argmin for `sd == 4` (loads centroids once per 2 vectors).
    @[AlwaysInline]
    private def find_nearest_centroid_sd4_x2(
      v0_ptr : Pointer(Float32),
      v1_ptr : Pointer(Float32),
      cptr : Pointer(Float32),
      k : Int32,
    ) : {Int32, Int32}
      {% if flag?(:aarch64) %}
        limit4 = k & ~3
        iters = (limit4 >> 2).to_u64
        a_d0 = 0.0_f32; a_d1 = 0.0_f32; a_d2 = 0.0_f32; a_d3 = 0.0_f32
        b_d0 = 0.0_f32; b_d1 = 0.0_f32; b_d2 = 0.0_f32; b_d3 = 0.0_f32
        a_i0 = 0; a_i1 = 0; a_i2 = 0; a_i3 = 0
        b_i0 = 0; b_i1 = 0; b_i2 = 0; b_i3 = 0
        # Store reduced 4-lane outputs on tiny stack buffers to avoid register pressure
        out_ad = uninitialized StaticArray(Float32, 4)
        out_ai = uninitialized StaticArray(Int32, 4)
        out_bd = uninitialized StaticArray(Float32, 4)
        out_bi = uninitialized StaticArray(Int32, 4)
        asm(
          "ldr q6, [$0]\n" \
          "ldr q7, [$1]\n" \
          "movz w12, #0x7f80, lsl #16\n" \
          "dup v0.4s, w12\n" \
          "dup v4.4s, w12\n" \
          "movi v1.4s, #0\n" \
          "movi v5.4s, #0\n" \
          "mov w12, #0\n" \
          "ins v2.s[0], w12\n" \
          "mov w12, #1\n" \
          "ins v2.s[1], w12\n" \
          "mov w12, #2\n" \
          "ins v2.s[2], w12\n" \
          "mov w12, #3\n" \
          "ins v2.s[3], w12\n" \
          "movi v3.4s, #4\n" \
          "mov x9, $2\n" \
          "mov x10, $3\n" \
          "1:\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x9], #32\n" \
          "subs x10, x10, #1\n" \
          "fsub v20.4s, v6.4s, v16.4s\n" \
          "fsub v21.4s, v6.4s, v17.4s\n" \
          "fsub v22.4s, v6.4s, v18.4s\n" \
          "fsub v23.4s, v6.4s, v19.4s\n" \
          "fmul v20.4s, v20.4s, v20.4s\n" \
          "fmul v21.4s, v21.4s, v21.4s\n" \
          "fmul v22.4s, v22.4s, v22.4s\n" \
          "fmul v23.4s, v23.4s, v23.4s\n" \
          "faddp v20.4s, v20.4s, v21.4s\n" \
          "faddp v22.4s, v22.4s, v23.4s\n" \
          "faddp v20.4s, v20.4s, v22.4s\n" \
          "fcmgt v24.4s, v0.4s, v20.4s\n" \
          "bit v0.16b, v20.16b, v24.16b\n" \
          "bit v1.16b, v2.16b, v24.16b\n" \
          "fsub v16.4s, v7.4s, v16.4s\n" \
          "fsub v17.4s, v7.4s, v17.4s\n" \
          "fsub v18.4s, v7.4s, v18.4s\n" \
          "fsub v19.4s, v7.4s, v19.4s\n" \
          "fmul v16.4s, v16.4s, v16.4s\n" \
          "fmul v17.4s, v17.4s, v17.4s\n" \
          "fmul v18.4s, v18.4s, v18.4s\n" \
          "fmul v19.4s, v19.4s, v19.4s\n" \
          "faddp v16.4s, v16.4s, v17.4s\n" \
          "faddp v18.4s, v18.4s, v19.4s\n" \
          "faddp v16.4s, v16.4s, v18.4s\n" \
          "fcmgt v25.4s, v4.4s, v16.4s\n" \
          "bit v4.16b, v16.16b, v25.16b\n" \
          "bit v5.16b, v2.16b, v25.16b\n" \
          "add v2.4s, v2.4s, v3.4s\n" \
          "b.ne 1b\n" \
          "str q0, [$4]\n" \
          "str q1, [$5]\n" \
          "str q4, [$6]\n" \
          "str q5, [$7]\n"
                :
: "r"(v0_ptr), "r"(v1_ptr), "r"(cptr), "r"(iters),
  "r"(out_ad.to_unsafe), "r"(out_ai.to_unsafe),
  "r"(out_bd.to_unsafe), "r"(out_bi.to_unsafe)
                : "x9", "x10", "x12",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "cc", "memory"
        )

        best_d0 = out_ad[0]; best_c0 = out_ai[0]
        if out_ad[1] < best_d0 || (out_ad[1] == best_d0 && out_ai[1] < best_c0)
          best_d0 = out_ad[1]; best_c0 = out_ai[1]
        end
        if out_ad[2] < best_d0 || (out_ad[2] == best_d0 && out_ai[2] < best_c0)
          best_d0 = out_ad[2]; best_c0 = out_ai[2]
        end
        if out_ad[3] < best_d0 || (out_ad[3] == best_d0 && out_ai[3] < best_c0)
          best_d0 = out_ad[3]; best_c0 = out_ai[3]
        end

        best_d1 = out_bd[0]; best_c1 = out_bi[0]
        if out_bd[1] < best_d1 || (out_bd[1] == best_d1 && out_bi[1] < best_c1)
          best_d1 = out_bd[1]; best_c1 = out_bi[1]
        end
        if out_bd[2] < best_d1 || (out_bd[2] == best_d1 && out_bi[2] < best_c1)
          best_d1 = out_bd[2]; best_c1 = out_bi[2]
        end
        if out_bd[3] < best_d1 || (out_bd[3] == best_d1 && out_bi[3] < best_c1)
          best_d1 = out_bd[3]; best_c1 = out_bi[3]
        end

        c = limit4
        while c < k
          cp = cptr + c.to_i64 * 4
          d0 = VectorDistance.l2_squared_f32_ptr(v0_ptr, cp, 4)
          if d0 < best_d0
            best_d0 = d0; best_c0 = c
          end
          d1 = VectorDistance.l2_squared_f32_ptr(v1_ptr, cp, 4)
          if d1 < best_d1
            best_d1 = d1; best_c1 = c
          end
          c += 1
        end
        {best_c0, best_c1}
      {% else %}
        {find_nearest_centroid_ptr(v0_ptr, cptr, k, 4), find_nearest_centroid_ptr(v1_ptr, cptr, k, 4)}
      {% end %}
    end

    # Fast nearest centroid lookup specialized for `sd == 4` (branchless NEON argmin) and general `sd`.
    @[AlwaysInline]
    private def find_nearest_centroid_ptr(vptr : Pointer(Float32), cptr : Pointer(Float32), k : Int32, sd : Int32) : Int32
      best_c = 0
      best_d = Float32::INFINITY
      c = 0
      {% if flag?(:aarch64) %}
        if sd == 4 && k >= 4
          limit4 = k & ~3
          iters = (limit4 >> 2).to_u64
          d0 = 0.0_f32
          d1 = 0.0_f32
          d2 = 0.0_f32
          d3 = 0.0_f32
          i0 = 0
          i1 = 0
          i2 = 0
          i3 = 0
          asm(
            "ldr q16, [$8]\n" \
            "movz w12, #0x7f80, lsl #16\n" \
            "dup v0.4s, w12\n" \
            "movi v1.4s, #0\n" \
            "mov w12, #0\n" \
            "ins v2.s[0], w12\n" \
            "mov w12, #1\n" \
            "ins v2.s[1], w12\n" \
            "mov w12, #2\n" \
            "ins v2.s[2], w12\n" \
            "mov w12, #3\n" \
            "ins v2.s[3], w12\n" \
            "movi v3.4s, #4\n" \
            "mov x9, $9\n" \
            "mov x10, $10\n" \
            "1:\n" \
            "ldp q17, q18, [x9], #32\n" \
            "ldp q19, q20, [x9], #32\n" \
            "subs x10, x10, #1\n" \
            "fsub v17.4s, v16.4s, v17.4s\n" \
            "fsub v18.4s, v16.4s, v18.4s\n" \
            "fsub v19.4s, v16.4s, v19.4s\n" \
            "fsub v20.4s, v16.4s, v20.4s\n" \
            "fmul v17.4s, v17.4s, v17.4s\n" \
            "fmul v18.4s, v18.4s, v18.4s\n" \
            "fmul v19.4s, v19.4s, v19.4s\n" \
            "fmul v20.4s, v20.4s, v20.4s\n" \
            "faddp v17.4s, v17.4s, v18.4s\n" \
            "faddp v19.4s, v19.4s, v20.4s\n" \
            "faddp v17.4s, v17.4s, v19.4s\n" \
            "fcmgt v21.4s, v0.4s, v17.4s\n" \
            "bit v0.16b, v17.16b, v21.16b\n" \
            "bit v1.16b, v2.16b, v21.16b\n" \
            "add v2.4s, v2.4s, v3.4s\n" \
            "b.ne 1b\n" \
            "mov ${0:s}, v0.s[0]\n" \
            "mov ${1:s}, v0.s[1]\n" \
            "mov ${2:s}, v0.s[2]\n" \
            "mov ${3:s}, v0.s[3]\n" \
            "umov ${4:w}, v1.s[0]\n" \
            "umov ${5:w}, v1.s[1]\n" \
            "umov ${6:w}, v1.s[2]\n" \
            "umov ${7:w}, v1.s[3]\n"
                  : "=&w"(d0), "=&w"(d1), "=&w"(d2), "=&w"(d3),
                    "=&r"(i0), "=&r"(i1), "=&r"(i2), "=&r"(i3)
                  : "r"(vptr), "r"(cptr), "r"(iters)
                  : "x9", "x10", "x12",
                    "v0", "v1", "v2", "v3", "v16", "v17", "v18", "v19", "v20", "v21",
                    "cc", "memory"
          )
          best_d = d0
          best_c = i0
          if d1 < best_d || (d1 == best_d && i1 < best_c)
            best_d = d1
            best_c = i1
          end
          if d2 < best_d || (d2 == best_d && i2 < best_c)
            best_d = d2
            best_c = i2
          end
          if d3 < best_d || (d3 == best_d && i3 < best_c)
            best_d = d3
            best_c = i3
          end
          c = limit4
        end
      {% end %}
      while c < k
        d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * sd, sd)
        if d < best_d
          best_d = d
          best_c = c
        end
        c += 1
      end
      best_c
    end

    # Encodes `vec` into an `m`-byte PQ code (one centroid index per subspace).
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` on dimension mismatch or non-finite values.
    def encode(vec : Array(Float32) | Slice(Float32)) : Bytes
      raise Error.new("ProductQuantizer must be trained before encoding") unless @trained
      raise ArgumentError.new("Vector dimension mismatch: expected #{@dimension}, got #{vec.size}") unless vec.size == @dimension
      VectorDistance.validate_finite!(vec)
      result = Bytes.new(@m)
      encode_into(vec.to_unsafe, result.to_unsafe)
      result
    end

    # Encodes `src` (`@dimension` Float32s) into `dst` (`@m` UInt8s) with zero allocations.
    def encode_into(src : Pointer(Float32), dst : Pointer(UInt8)) : Nil
      cb_ptr = @codebooks.to_unsafe
      k = @actual_ksub
      sd = @sub_dim
      sub = 0
      while sub < @m
        vptr = src + sub * sd
        cbase = cb_ptr + (sub.to_i64 * k * sd)
        dst[sub] = find_nearest_centroid_ptr(vptr, cbase, k, sd).to_u8
        sub += 1
      end
    end

    # Reconstructs an approximate `Float32` vector from an `m`-byte PQ code.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `code.size != m`.
    def decode(code : Bytes) : Array(Float32)
      raise Error.new("ProductQuantizer must be trained before decoding") unless @trained
      raise ArgumentError.new("PQ code length mismatch: expected #{@m}, got #{code.size}") unless code.size == @m
      result = Array(Float32).new(@dimension, 0.0_f32)
      decode_into(code.to_unsafe, result.to_unsafe)
      result
    end

    # Reconstructs an approximate vector into `dst` (`@dimension` Float32s).
    def decode_into(code : Pointer(UInt8), dst : Pointer(Float32)) : Nil
      cb_ptr = @codebooks.to_unsafe
      k = @actual_ksub
      sd = @sub_dim
      sub = 0
      while sub < @m
        c = code[sub].to_i32
        (dst + sub * sd).copy_from(cb_ptr + (sub.to_i64 * k + c) * sd, sd)
        sub += 1
      end
    end

    # Populates `table` (`m * actual_ksub` Float32s) with squared L2 distances from
    # each query subvector to every centroid in that subspace.
    def build_l2_table_into(qptr : Pointer(Float32), table : Pointer(Float32)) : Nil
      cb_ptr = @codebooks.to_unsafe
      k = @actual_ksub
      sd = @sub_dim
      sub = 0
      while sub < @m
        qsub = qptr + sub * sd
        cbase = cb_ptr + (sub.to_i64 * k * sd)
        tbase = table + (sub.to_i64 * k)
        c = 0
        {% if flag?(:aarch64) %}
          if sd == 4
            limit4 = k & ~3
            if limit4 > 0
              iters = (limit4 >> 2).to_u64
              asm(
                "ldr q16, [$0]\n" \
                "mov x9, $1\n" \
                "mov x10, $2\n" \
                "mov x11, $3\n" \
                "1:\n" \
                "ldp q17, q18, [x9], #32\n" \
                "ldp q19, q20, [x9], #32\n" \
                "subs x11, x11, #1\n" \
                "fsub v17.4s, v16.4s, v17.4s\n" \
                "fsub v18.4s, v16.4s, v18.4s\n" \
                "fsub v19.4s, v16.4s, v19.4s\n" \
                "fsub v20.4s, v16.4s, v20.4s\n" \
                "fmul v17.4s, v17.4s, v17.4s\n" \
                "fmul v18.4s, v18.4s, v18.4s\n" \
                "fmul v19.4s, v19.4s, v19.4s\n" \
                "fmul v20.4s, v20.4s, v20.4s\n" \
                "faddp v17.4s, v17.4s, v18.4s\n" \
                "faddp v19.4s, v19.4s, v20.4s\n" \
                "faddp v17.4s, v17.4s, v19.4s\n" \
                "str q17, [x10], #16\n" \
                "b.ne 1b\n"
                      :
: "r"(qsub), "r"(cbase), "r"(tbase), "r"(iters)
                      : "x9", "x10", "x11", "v16", "v17", "v18", "v19", "v20", "cc", "memory"
              )
              c = limit4
            end
          end
        {% end %}
        while c < k
          tbase[c] = VectorDistance.l2_squared_f32_ptr(qsub, cbase + c.to_i64 * sd, sd)
          c += 1
        end
        sub += 1
      end
    end

    # Allocates and returns a flattened squared-L2 ADC lookup table of length
    # `m * actual_ksub` for `query`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `query.size != dimension`.
    def build_l2_table(query : Array(Float32) | Slice(Float32)) : Array(Float32)
      raise Error.new("ProductQuantizer must be trained before building ADC table") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      table = Array(Float32).new(@m * @actual_ksub, 0.0_f32)
      build_l2_table_into(query.to_unsafe, table.to_unsafe)
      table
    end

    # Populates `table` (`m * actual_ksub` Float32s) with inner products between
    # each query subvector and every centroid in that subspace.
    def build_dot_table_into(qptr : Pointer(Float32), table : Pointer(Float32)) : Nil
      cb_ptr = @codebooks.to_unsafe
      k = @actual_ksub
      sd = @sub_dim
      sub = 0
      while sub < @m
        qsub = qptr + sub * sd
        cbase = cb_ptr + (sub.to_i64 * k * sd)
        tbase = table + (sub.to_i64 * k)
        c = 0
        {% if flag?(:aarch64) %}
          if sd == 4
            limit4 = k & ~3
            if limit4 > 0
              iters = (limit4 >> 2).to_u64
              asm(
                "ldr q16, [$0]\n" \
                "mov x9, $1\n" \
                "mov x10, $2\n" \
                "mov x11, $3\n" \
                "1:\n" \
                "ldp q17, q18, [x9], #32\n" \
                "ldp q19, q20, [x9], #32\n" \
                "subs x11, x11, #1\n" \
                "fmul v17.4s, v16.4s, v17.4s\n" \
                "fmul v18.4s, v16.4s, v18.4s\n" \
                "fmul v19.4s, v16.4s, v19.4s\n" \
                "fmul v20.4s, v16.4s, v20.4s\n" \
                "faddp v17.4s, v17.4s, v18.4s\n" \
                "faddp v19.4s, v19.4s, v20.4s\n" \
                "faddp v17.4s, v17.4s, v19.4s\n" \
                "str q17, [x10], #16\n" \
                "b.ne 1b\n"
                      :
: "r"(qsub), "r"(cbase), "r"(tbase), "r"(iters)
                      : "x9", "x10", "x11", "v16", "v17", "v18", "v19", "v20", "cc", "memory"
              )
              c = limit4
            end
          end
        {% end %}
        while c < k
          tbase[c] = VectorDistance.dot_product_f32_ptr(qsub, cbase + c.to_i64 * sd, sd)
          c += 1
        end
        sub += 1
      end
    end

    # Allocates and returns a flattened inner-product ADC lookup table of length
    # `m * actual_ksub` for `query`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `query.size != dimension`.
    def build_dot_table(query : Array(Float32) | Slice(Float32)) : Array(Float32)
      raise Error.new("ProductQuantizer must be trained before building ADC table") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      table = Array(Float32).new(@m * @actual_ksub, 0.0_f32)
      build_dot_table_into(query.to_unsafe, table.to_unsafe)
      table
    end

    # Populates `table` (`m * actual_ksub` Float32s) with L1 distances between
    # each query subvector and every centroid in that subspace.
    def build_l1_table_into(qptr : Pointer(Float32), table : Pointer(Float32)) : Nil
      cb_ptr = @codebooks.to_unsafe
      k = @actual_ksub
      sd = @sub_dim
      sub = 0
      while sub < @m
        qsub = qptr + sub * sd
        cbase = cb_ptr + (sub.to_i64 * k * sd)
        tbase = table + (sub.to_i64 * k)
        c = 0
        while c < k
          tbase[c] = VectorDistance.l1_distance_f32_ptr(qsub, cbase + c.to_i64 * sd, sd)
          c += 1
        end
        sub += 1
      end
    end

    # Allocates and returns a flattened L1 (Manhattan) ADC lookup table of
    # length `m * actual_ksub` for `query`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `query.size != dimension`.
    def build_l1_table(query : Array(Float32) | Slice(Float32)) : Array(Float32)
      raise Error.new("ProductQuantizer must be trained before building ADC table") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      table = Array(Float32).new(@m * @actual_ksub, 0.0_f32)
      build_l1_table_into(query.to_unsafe, table.to_unsafe)
      table
    end

    # Asymmetric Distance Computation (ADC): sums precomputed subspace lookup entries
    # for an `m`-byte PQ `code` in O(m) operations (8x-unrolled, zero bounds checks).
    @[AlwaysInline]
    def adc_distance(table : Pointer(Float32), code : Pointer(UInt8)) : Float64
      k = @actual_ksub
      m = @m
      s0 = 0.0_f32
      s1 = 0.0_f32
      s2 = 0.0_f32
      s3 = 0.0_f32
      sub = 0
      limit8 = m & ~7
      t0 = table
      k2 = k << 1
      k3 = k + k2
      k4 = k << 2
      while sub < limit8
        s0 += t0[code[sub].to_i32]
        s1 += (t0 + k)[code[sub + 1].to_i32]
        s2 += (t0 + k2)[code[sub + 2].to_i32]
        s3 += (t0 + k3)[code[sub + 3].to_i32]
        t0 += k4
        s0 += t0[code[sub + 4].to_i32]
        s1 += (t0 + k)[code[sub + 5].to_i32]
        s2 += (t0 + k2)[code[sub + 6].to_i32]
        s3 += (t0 + k3)[code[sub + 7].to_i32]
        t0 += k4
        sub += 8
      end
      limit4 = m & ~3
      if sub < limit4
        s0 += t0[code[sub].to_i32]
        s1 += (t0 + k)[code[sub + 1].to_i32]
        s2 += (t0 + k2)[code[sub + 2].to_i32]
        s3 += (t0 + k3)[code[sub + 3].to_i32]
        t0 += k4
        sub += 4
      end
      sum = (s0 + s1) + (s2 + s3)
      while sub < m
        sum += t0[code[sub].to_i32]
        t0 += k
        sub += 1
      end
      sum.to_f64
    end

    # Batched 4-way ADC evaluation for 4 PQ codes sharing the same distance table (4x unrolled).
    @[AlwaysInline]
    def adc_distance_f32_x4(
      table : Pointer(Float32),
      c0 : Pointer(UInt8),
      c1 : Pointer(UInt8),
      c2 : Pointer(UInt8),
      c3 : Pointer(UInt8),
    ) : {Float32, Float32, Float32, Float32}
      k = @actual_ksub
      m = @m
      a0 = 0.0_f32; a1 = 0.0_f32; a2 = 0.0_f32; a3 = 0.0_f32
      b0 = 0.0_f32; b1 = 0.0_f32; b2 = 0.0_f32; b3 = 0.0_f32
      sub = 0
      limit4 = m & ~3
      t0 = table
      k2 = k << 1
      k3 = k + k2
      k4 = k << 2
      while sub < limit4
        a0 += t0[c0[sub].to_i32] + (t0 + k2)[c0[sub + 2].to_i32]
        a1 += t0[c1[sub].to_i32] + (t0 + k2)[c1[sub + 2].to_i32]
        a2 += t0[c2[sub].to_i32] + (t0 + k2)[c2[sub + 2].to_i32]
        a3 += t0[c3[sub].to_i32] + (t0 + k2)[c3[sub + 2].to_i32]
        b0 += (t0 + k)[c0[sub + 1].to_i32] + (t0 + k3)[c0[sub + 3].to_i32]
        b1 += (t0 + k)[c1[sub + 1].to_i32] + (t0 + k3)[c1[sub + 3].to_i32]
        b2 += (t0 + k)[c2[sub + 1].to_i32] + (t0 + k3)[c2[sub + 3].to_i32]
        b3 += (t0 + k)[c3[sub + 1].to_i32] + (t0 + k3)[c3[sub + 3].to_i32]
        t0 += k4
        sub += 4
      end
      r0 = a0 + b0
      r1 = a1 + b1
      r2 = a2 + b2
      r3 = a3 + b3
      while sub < m
        r0 += t0[c0[sub].to_i32]
        r1 += t0[c1[sub].to_i32]
        r2 += t0[c2[sub].to_i32]
        r3 += t0[c3[sub].to_i32]
        t0 += k
        sub += 1
      end
      {r0, r1, r2, r3}
    end

    # Evaluates the Asymmetric Distance Computation (ADC) sum for an `m`-byte PQ
    # `code` against a precomputed lookup `table` built by `#build_l2_table`,
    # `#build_dot_table`, or `#build_l1_table`.
    #
    # Raises `Error` if the quantizer has not been trained.
    # Raises `ArgumentError` if `code.size != m` or `table.size < m * actual_ksub`.
    def adc_distance(table : Array(Float32) | Slice(Float32), code : Bytes) : Float64
      raise Error.new("ProductQuantizer must be trained before ADC evaluation") unless @trained
      raise ArgumentError.new("PQ code length mismatch: expected #{@m}, got #{code.size}") unless code.size == @m
      expected_table = @m * @actual_ksub
      unless table.size >= expected_table
        raise ArgumentError.new("ADC table too small: expected at least #{expected_table}, got #{table.size}")
      end
      adc_distance(table.to_unsafe, code.to_unsafe)
    end
  end
end
