require "math"

module VectorDistance
  # ------------------------------------------------------------------
  # Fast SIMD-accelerated Float32 pointer kernels (AArch64 NEON FMA + portable fallback)
  # ------------------------------------------------------------------

  # Computes the `Float32`-accumulating inner (dot) product `sum(pa[i] * pb[i])`
  # over `n` contiguous elements starting at `pa` and `pb`.
  #
  # Accelerated with AArch64 NEON FMA (16 floats/iter + 4-float tail) with an
  # 8x-unrolled portable fallback. Performs no bounds checks; callers must ensure
  # `pa` and `pb` each reference at least `n` valid `Float32` values.
  #
  # ```
  # a = [1.0_f32, 2.0_f32, 3.0_f32]
  # b = [4.0_f32, 5.0_f32, 6.0_f32]
  # VectorDistance.dot_product_f32_ptr(a.to_unsafe, b.to_unsafe, 3) # => 32.0_f32
  # ```
  @[AlwaysInline]
  def self.dot_product_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
    i = 0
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
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fmla v0.4s, v4.4s, v6.4s\n" \
          "fmla v1.4s, v5.4s, v7.4s\n" \
          "fmla v2.4s, v16.4s, v18.4s\n" \
          "fmla v3.4s, v17.4s, v19.4s\n" \
          "b.ne 1b\n" \
          "fadd v0.4s, v0.4s, v1.4s\n" \
          "fadd v2.4s, v2.4s, v3.4s\n" \
          "fadd v0.4s, v0.4s, v2.4s\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit16
      end
      limit4 = n & ~3
      if i < limit4
        iters4 = ((limit4 - i) >> 2).to_u64
        part = 0.0_f32
        asm(
          "movi v0.4s, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldr q4, [x9], #16\n" \
          "ldr q5, [x10], #16\n" \
          "subs x11, x11, #1\n" \
          "fmla v0.4s, v4.4s, v5.4s\n" \
          "b.ne 1b\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(part)
                : "r"(pa + i), "r"(pb + i), "r"(iters4)
                : "x9", "x10", "x11", "v0", "v4", "v5", "cc", "memory"
        )
        sum += part
        i = limit4
      end
    {% else %}
      limit = n & ~7
      s0 = 0.0_f32
      s1 = 0.0_f32
      s2 = 0.0_f32
      s3 = 0.0_f32
      s4 = 0.0_f32
      s5 = 0.0_f32
      s6 = 0.0_f32
      s7 = 0.0_f32

      while i < limit
        s0 += pa[i] * pb[i]
        s1 += pa[i + 1] * pb[i + 1]
        s2 += pa[i + 2] * pb[i + 2]
        s3 += pa[i + 3] * pb[i + 3]
        s4 += pa[i + 4] * pb[i + 4]
        s5 += pa[i + 5] * pb[i + 5]
        s6 += pa[i + 6] * pb[i + 6]
        s7 += pa[i + 7] * pb[i + 7]
        i += 8
      end

      sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    {% end %}

    while i < n
      sum += pa[i] * pb[i]
      i += 1
    end
    sum
  end

  # Computes the `Float32`-accumulating squared L2 norm `sum(pa[i]^2)` over `n`
  # contiguous elements with single-stream AArch64 NEON FMA loads.
  #
  # Performs no bounds checks; `pa` must reference at least `n` valid `Float32` values.
  @[AlwaysInline]
  def self.norm_sq_f32_ptr(pa : Pointer(Float32), n : Int32) : Float32
    i = 0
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
          "mov x11, $2\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x9], #32\n" \
          "subs x11, x11, #1\n" \
          "fmla v0.4s, v4.4s, v4.4s\n" \
          "fmla v1.4s, v5.4s, v5.4s\n" \
          "fmla v2.4s, v6.4s, v6.4s\n" \
          "fmla v3.4s, v7.4s, v7.4s\n" \
          "b.ne 1b\n" \
          "fadd v0.4s, v0.4s, v1.4s\n" \
          "fadd v2.4s, v2.4s, v3.4s\n" \
          "fadd v0.4s, v0.4s, v2.4s\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(sum)
                : "r"(pa), "r"(iters)
                : "x9", "x11", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
        )
        i = limit16
      end
      limit4 = n & ~3
      if i < limit4
        iters4 = ((limit4 - i) >> 2).to_u64
        part = 0.0_f32
        asm(
          "movi v0.4s, #0\n" \
          "mov x9, $1\n" \
          "mov x11, $2\n" \
          "1:\n" \
          "ldr q4, [x9], #16\n" \
          "subs x11, x11, #1\n" \
          "fmla v0.4s, v4.4s, v4.4s\n" \
          "b.ne 1b\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(part)
                : "r"(pa + i), "r"(iters4)
                : "x9", "x11", "v0", "v4", "cc", "memory"
        )
        sum += part
        i = limit4
      end
      while i < n
        v = pa[i]
        sum += v * v
        i += 1
      end
      sum
    {% else %}
      dot_product_f32_ptr(pa, pa, n)
    {% end %}
  end

  # Batched 4-way `Float32` dot product: computes
  # `{dot(q, b0), dot(q, b1), dot(q, b2), dot(q, b3)}` over `n` elements while
  # loading `q` only once per 8 floats on AArch64 NEON (4x memory-level parallelism).
  #
  # Performs no bounds checks; each pointer must reference at least `n` valid
  # `Float32` values.
  @[AlwaysInline]
  def self.dot_product_f32_ptr_x4(
    q : Pointer(Float32),
    b0 : Pointer(Float32),
    b1 : Pointer(Float32),
    b2 : Pointer(Float32),
    b3 : Pointer(Float32),
    n : Int32,
  ) : {Float32, Float32, Float32, Float32}
    {% if flag?(:aarch64) %}
      i = 0
      r0 = 0.0_f32
      r1 = 0.0_f32
      r2 = 0.0_f32
      r3 = 0.0_f32
      limit8 = n & ~7
      if limit8 > 0
        iters = (limit8 >> 3).to_u64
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
          "ldp q18, q19, [x10], #32\n" \
          "ldp q20, q21, [x11], #32\n" \
          "ldp q22, q23, [x12], #32\n" \
          "ldp q24, q25, [x13], #32\n" \
          "subs x14, x14, #1\n" \
          "fmla v0.4s, v16.4s, v18.4s\n" \
          "fmla v1.4s, v17.4s, v19.4s\n" \
          "fmla v2.4s, v16.4s, v20.4s\n" \
          "fmla v3.4s, v17.4s, v21.4s\n" \
          "fmla v4.4s, v16.4s, v22.4s\n" \
          "fmla v5.4s, v17.4s, v23.4s\n" \
          "fmla v6.4s, v16.4s, v24.4s\n" \
          "fmla v7.4s, v17.4s, v25.4s\n" \
          "b.ne 1b\n" \
          "fadd v0.4s, v0.4s, v1.4s\n" \
          "fadd v2.4s, v2.4s, v3.4s\n" \
          "fadd v4.4s, v4.4s, v5.4s\n" \
          "fadd v6.4s, v6.4s, v7.4s\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n" \
          "faddp v2.4s, v2.4s, v2.4s\n" \
          "faddp ${1:s}, v2.2s\n" \
          "faddp v4.4s, v4.4s, v4.4s\n" \
          "faddp ${2:s}, v4.2s\n" \
          "faddp v6.4s, v6.4s, v6.4s\n" \
          "faddp ${3:s}, v6.2s\n"
                : "=&w"(r0), "=&w"(r1), "=&w"(r2), "=&w"(r3)
                : "r"(q), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(iters)
                : "x9", "x10", "x11", "x12", "x13", "x14",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "cc", "memory"
        )
        i = limit8
      end
      while i < n
        qv = q[i]
        r0 += qv * b0[i]
        r1 += qv * b1[i]
        r2 += qv * b2[i]
        r3 += qv * b3[i]
        i += 1
      end
      {r0, r1, r2, r3}
    {% else %}
      {
        dot_product_f32_ptr(q, b0, n),
        dot_product_f32_ptr(q, b1, n),
        dot_product_f32_ptr(q, b2, n),
        dot_product_f32_ptr(q, b3, n),
      }
    {% end %}
  end

  # Computes the `Float32`-accumulating squared Euclidean (L2) distance
  # `sum((pa[i] - pb[i])^2)` over `n` contiguous elements.
  #
  # Accelerated with AArch64 NEON FMA (16 floats/iter + 4-float tail) with an
  # 8x-unrolled portable fallback. Performs no bounds checks; `pa` and `pb` must
  # each reference at least `n` valid `Float32` values.
  @[AlwaysInline]
  def self.l2_squared_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
    i = 0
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
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fsub v4.4s, v4.4s, v6.4s\n" \
          "fsub v5.4s, v5.4s, v7.4s\n" \
          "fsub v16.4s, v16.4s, v18.4s\n" \
          "fsub v17.4s, v17.4s, v19.4s\n" \
          "fmla v0.4s, v4.4s, v4.4s\n" \
          "fmla v1.4s, v5.4s, v5.4s\n" \
          "fmla v2.4s, v16.4s, v16.4s\n" \
          "fmla v3.4s, v17.4s, v17.4s\n" \
          "b.ne 1b\n" \
          "fadd v0.4s, v0.4s, v1.4s\n" \
          "fadd v2.4s, v2.4s, v3.4s\n" \
          "fadd v0.4s, v0.4s, v2.4s\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit16
      end
      limit4 = n & ~3
      if i < limit4
        iters4 = ((limit4 - i) >> 2).to_u64
        part = 0.0_f32
        asm(
          "movi v0.4s, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldr q4, [x9], #16\n" \
          "ldr q5, [x10], #16\n" \
          "subs x11, x11, #1\n" \
          "fsub v4.4s, v4.4s, v5.4s\n" \
          "fmla v0.4s, v4.4s, v4.4s\n" \
          "b.ne 1b\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(part)
                : "r"(pa + i), "r"(pb + i), "r"(iters4)
                : "x9", "x10", "x11", "v0", "v4", "v5", "cc", "memory"
        )
        sum += part
        i = limit4
      end
    {% else %}
      limit = n & ~7
      s0 = 0.0_f32
      s1 = 0.0_f32
      s2 = 0.0_f32
      s3 = 0.0_f32
      s4 = 0.0_f32
      s5 = 0.0_f32
      s6 = 0.0_f32
      s7 = 0.0_f32

      while i < limit
        d0 = pa[i] - pb[i]
        d1 = pa[i + 1] - pb[i + 1]
        d2 = pa[i + 2] - pb[i + 2]
        d3 = pa[i + 3] - pb[i + 3]
        d4 = pa[i + 4] - pb[i + 4]
        d5 = pa[i + 5] - pb[i + 5]
        d6 = pa[i + 6] - pb[i + 6]
        d7 = pa[i + 7] - pb[i + 7]
        s0 += d0 * d0
        s1 += d1 * d1
        s2 += d2 * d2
        s3 += d3 * d3
        s4 += d4 * d4
        s5 += d5 * d5
        s6 += d6 * d6
        s7 += d7 * d7
        i += 8
      end

      sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    {% end %}

    while i < n
      d = pa[i] - pb[i]
      sum += d * d
      i += 1
    end
    sum
  end

  # Batched 4-way `Float32` squared L2 distance: computes
  # `{l2_sq(q, b0), l2_sq(q, b1), l2_sq(q, b2), l2_sq(q, b3)}` over `n` elements
  # while loading `q` only once per 8 floats on AArch64 NEON.
  #
  # Performs no bounds checks; each pointer must reference at least `n` valid
  # `Float32` values.
  @[AlwaysInline]
  def self.l2_squared_f32_ptr_x4(
    q : Pointer(Float32),
    b0 : Pointer(Float32),
    b1 : Pointer(Float32),
    b2 : Pointer(Float32),
    b3 : Pointer(Float32),
    n : Int32,
  ) : {Float32, Float32, Float32, Float32}
    {% if flag?(:aarch64) %}
      i = 0
      r0 = 0.0_f32
      r1 = 0.0_f32
      r2 = 0.0_f32
      r3 = 0.0_f32
      limit8 = n & ~7
      if limit8 > 0
        iters = (limit8 >> 3).to_u64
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
          "ldp q18, q19, [x10], #32\n" \
          "ldp q20, q21, [x11], #32\n" \
          "ldp q22, q23, [x12], #32\n" \
          "ldp q24, q25, [x13], #32\n" \
          "subs x14, x14, #1\n" \
          "fsub v18.4s, v16.4s, v18.4s\n" \
          "fsub v19.4s, v17.4s, v19.4s\n" \
          "fsub v20.4s, v16.4s, v20.4s\n" \
          "fsub v21.4s, v17.4s, v21.4s\n" \
          "fsub v22.4s, v16.4s, v22.4s\n" \
          "fsub v23.4s, v17.4s, v23.4s\n" \
          "fsub v24.4s, v16.4s, v24.4s\n" \
          "fsub v25.4s, v17.4s, v25.4s\n" \
          "fmla v0.4s, v18.4s, v18.4s\n" \
          "fmla v1.4s, v19.4s, v19.4s\n" \
          "fmla v2.4s, v20.4s, v20.4s\n" \
          "fmla v3.4s, v21.4s, v21.4s\n" \
          "fmla v4.4s, v22.4s, v22.4s\n" \
          "fmla v5.4s, v23.4s, v23.4s\n" \
          "fmla v6.4s, v24.4s, v24.4s\n" \
          "fmla v7.4s, v25.4s, v25.4s\n" \
          "b.ne 1b\n" \
          "fadd v0.4s, v0.4s, v1.4s\n" \
          "fadd v2.4s, v2.4s, v3.4s\n" \
          "fadd v4.4s, v4.4s, v5.4s\n" \
          "fadd v6.4s, v6.4s, v7.4s\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n" \
          "faddp v2.4s, v2.4s, v2.4s\n" \
          "faddp ${1:s}, v2.2s\n" \
          "faddp v4.4s, v4.4s, v4.4s\n" \
          "faddp ${2:s}, v4.2s\n" \
          "faddp v6.4s, v6.4s, v6.4s\n" \
          "faddp ${3:s}, v6.2s\n"
                : "=&w"(r0), "=&w"(r1), "=&w"(r2), "=&w"(r3)
                : "r"(q), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(iters)
                : "x9", "x10", "x11", "x12", "x13", "x14",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "cc", "memory"
        )
        i = limit8
      end
      while i < n
        qv = q[i]
        d0 = qv - b0[i]
        d1 = qv - b1[i]
        d2 = qv - b2[i]
        d3 = qv - b3[i]
        r0 += d0 * d0
        r1 += d1 * d1
        r2 += d2 * d2
        r3 += d3 * d3
        i += 1
      end
      {r0, r1, r2, r3}
    {% else %}
      {
        l2_squared_f32_ptr(q, b0, n),
        l2_squared_f32_ptr(q, b1, n),
        l2_squared_f32_ptr(q, b2, n),
        l2_squared_f32_ptr(q, b3, n),
      }
    {% end %}
  end

  # Computes the `Float32`-accumulating Manhattan (L1) distance
  # `sum(|pa[i] - pb[i]|)` over `n` contiguous elements.
  #
  # Accelerated with AArch64 NEON `fabd` (16 floats/iter + 4-float tail) with an
  # 8x-unrolled portable fallback. Performs no bounds checks; `pa` and `pb` must
  # each reference at least `n` valid `Float32` values.
  @[AlwaysInline]
  def self.l1_distance_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
    i = 0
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
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fabd v4.4s, v4.4s, v6.4s\n" \
          "fabd v5.4s, v5.4s, v7.4s\n" \
          "fabd v16.4s, v16.4s, v18.4s\n" \
          "fabd v17.4s, v17.4s, v19.4s\n" \
          "fadd v0.4s, v0.4s, v4.4s\n" \
          "fadd v1.4s, v1.4s, v5.4s\n" \
          "fadd v2.4s, v2.4s, v16.4s\n" \
          "fadd v3.4s, v3.4s, v17.4s\n" \
          "b.ne 1b\n" \
          "fadd v0.4s, v0.4s, v1.4s\n" \
          "fadd v2.4s, v2.4s, v3.4s\n" \
          "fadd v0.4s, v0.4s, v2.4s\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit16
      end
      limit4 = n & ~3
      if i < limit4
        iters4 = ((limit4 - i) >> 2).to_u64
        part = 0.0_f32
        asm(
          "movi v0.4s, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldr q4, [x9], #16\n" \
          "ldr q5, [x10], #16\n" \
          "subs x11, x11, #1\n" \
          "fabd v4.4s, v4.4s, v5.4s\n" \
          "fadd v0.4s, v0.4s, v4.4s\n" \
          "b.ne 1b\n" \
          "faddp v0.4s, v0.4s, v0.4s\n" \
          "faddp ${0:s}, v0.2s\n"
                : "=&w"(part)
                : "r"(pa + i), "r"(pb + i), "r"(iters4)
                : "x9", "x10", "x11", "v0", "v4", "v5", "cc", "memory"
        )
        sum += part
        i = limit4
      end
    {% else %}
      limit = n & ~7
      s0 = 0.0_f32
      s1 = 0.0_f32
      s2 = 0.0_f32
      s3 = 0.0_f32
      s4 = 0.0_f32
      s5 = 0.0_f32
      s6 = 0.0_f32
      s7 = 0.0_f32

      while i < limit
        s0 += (pa[i] - pb[i]).abs
        s1 += (pa[i + 1] - pb[i + 1]).abs
        s2 += (pa[i + 2] - pb[i + 2]).abs
        s3 += (pa[i + 3] - pb[i + 3]).abs
        s4 += (pa[i + 4] - pb[i + 4]).abs
        s5 += (pa[i + 5] - pb[i + 5]).abs
        s6 += (pa[i + 6] - pb[i + 6]).abs
        s7 += (pa[i + 7] - pb[i + 7]).abs
        i += 8
      end

      sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    {% end %}

    while i < n
      sum += (pa[i] - pb[i]).abs
      i += 1
    end
    sum
  end

  # Computes the coordinate-wise Hamming distance (number of indices where
  # `pa[i] != pb[i]`) over `n` contiguous `Float32` elements.
  #
  # Accelerated with AArch64 NEON `fcmeq` (16 floats/iter) with an 8x-unrolled
  # portable fallback. Performs no bounds checks; `pa` and `pb` must each
  # reference at least `n` valid `Float32` values.
  @[AlwaysInline]
  def self.hamming_distance_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
    i = 0
    cnt = 0
    {% if flag?(:aarch64) %}
      limit16 = n & ~15
      if limit16 > 0
        iters = (limit16 >> 4).to_u64
        eq_cnt = 0
        asm(
          "movi v0.4s, #0\n" \
          "movi v1.4s, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fcmeq v4.4s, v4.4s, v6.4s\n" \
          "fcmeq v5.4s, v5.4s, v7.4s\n" \
          "fcmeq v16.4s, v16.4s, v18.4s\n" \
          "fcmeq v17.4s, v17.4s, v19.4s\n" \
          "sub v0.4s, v0.4s, v4.4s\n" \
          "sub v1.4s, v1.4s, v5.4s\n" \
          "sub v0.4s, v0.4s, v16.4s\n" \
          "sub v1.4s, v1.4s, v17.4s\n" \
          "b.ne 1b\n" \
          "add v0.4s, v0.4s, v1.4s\n" \
          "addv s0, v0.4s\n" \
          "fmov ${0:w}, s0\n"
                : "=&r"(eq_cnt)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        cnt = limit16 - eq_cnt
        i = limit16
      end
    {% else %}
      limit = n & ~7
      c0 = 0
      c1 = 0
      c2 = 0
      c3 = 0
      c4 = 0
      c5 = 0
      c6 = 0
      c7 = 0

      while i < limit
        c0 += 1 if pa[i] != pb[i]
        c1 += 1 if pa[i + 1] != pb[i + 1]
        c2 += 1 if pa[i + 2] != pb[i + 2]
        c3 += 1 if pa[i + 3] != pb[i + 3]
        c4 += 1 if pa[i + 4] != pb[i + 4]
        c5 += 1 if pa[i + 5] != pb[i + 5]
        c6 += 1 if pa[i + 6] != pb[i + 6]
        c7 += 1 if pa[i + 7] != pb[i + 7]
        i += 8
      end

      cnt = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))
    {% end %}

    while i < n
      cnt += 1 if pa[i] != pb[i]
      i += 1
    end
    cnt.to_f32
  end

  # Computes the Chebyshev (L-infinity) distance `max_i |pa[i] - pb[i]|` over `n`
  # contiguous `Float32` elements. Returns `0.0_f32` when `n == 0`.
  #
  # Accelerated with AArch64 NEON `fabd` + `fmaxnm` (16 floats/iter) with a
  # 4x-unrolled portable fallback. Performs no bounds checks; `pa` and `pb` must
  # each reference at least `n` valid `Float32` values.
  @[AlwaysInline]
  def self.chebyshev_distance_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
    return 0.0_f32 if n == 0
    i = 0
    best = 0.0_f32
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
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fabd v4.4s, v4.4s, v6.4s\n" \
          "fabd v5.4s, v5.4s, v7.4s\n" \
          "fabd v16.4s, v16.4s, v18.4s\n" \
          "fabd v17.4s, v17.4s, v19.4s\n" \
          "fmaxnm v0.4s, v0.4s, v4.4s\n" \
          "fmaxnm v1.4s, v1.4s, v5.4s\n" \
          "fmaxnm v2.4s, v2.4s, v16.4s\n" \
          "fmaxnm v3.4s, v3.4s, v17.4s\n" \
          "b.ne 1b\n" \
          "fmaxnm v0.4s, v0.4s, v1.4s\n" \
          "fmaxnm v2.4s, v2.4s, v3.4s\n" \
          "fmaxnm v0.4s, v0.4s, v2.4s\n" \
          "fmaxnmv ${0:s}, v0.4s\n"
                : "=&w"(best)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit16
      end
    {% else %}
      limit = n & ~3
      m0 = 0.0_f32
      m1 = 0.0_f32
      m2 = 0.0_f32
      m3 = 0.0_f32

      while i < limit
        d0 = (pa[i] - pb[i]).abs
        d1 = (pa[i + 1] - pb[i + 1]).abs
        d2 = (pa[i + 2] - pb[i + 2]).abs
        d3 = (pa[i + 3] - pb[i + 3]).abs
        m0 = d0 if d0 > m0
        m1 = d1 if d1 > m1
        m2 = d2 if d2 > m2
        m3 = d3 if d3 > m3
        i += 4
      end

      m01 = m0 > m1 ? m0 : m1
      m23 = m2 > m3 ? m2 : m3
      best = m01 > m23 ? m01 : m23
    {% end %}

    while i < n
      d = (pa[i] - pb[i]).abs
      best = d if d > best
      i += 1
    end
    best
  end

  # Computes the L2 (Euclidean) norm `sqrt(sum(pa[i]^2))` of `n` contiguous
  # `Float32` elements using `norm_sq_f32_ptr`.
  #
  # Performs no bounds checks; `pa` must reference at least `n` valid `Float32` values.
  @[AlwaysInline]
  def self.norm_f32_ptr(pa : Pointer(Float32), n : Int32) : Float64
    Math.sqrt(norm_sq_f32_ptr(pa, n).to_f64)
  end

  # ------------------------------------------------------------------
  # Fast SIMD-accelerated Float64-accumulating similarity kernels
  # ------------------------------------------------------------------

  # Computes the `Float64`-accumulating inner (dot) product `sum(a[i] * b[i])`
  # of two equal-length `Float32` slices (AArch64 NEON FMA accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # a = [1.0_f32, 2.0_f32, 3.0_f32]
  # b = [4.0_f32, 5.0_f32, 6.0_f32]
  # VectorDistance.dot_product(a, b) # => 32.0
  # ```
  def self.dot_product(a : Slice(Float32), b : Slice(Float32)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fcvtl v16.2d, v4.2s\n" \
          "fcvtl2 v17.2d, v4.4s\n" \
          "fcvtl v18.2d, v5.2s\n" \
          "fcvtl2 v19.2d, v5.4s\n" \
          "fcvtl v20.2d, v6.2s\n" \
          "fcvtl2 v21.2d, v6.4s\n" \
          "fcvtl v22.2d, v7.2s\n" \
          "fcvtl2 v23.2d, v7.4s\n" \
          "fmla v0.2d, v16.2d, v20.2d\n" \
          "fmla v1.2d, v17.2d, v21.2d\n" \
          "fmla v2.2d, v18.2d, v22.2d\n" \
          "fmla v3.2d, v19.2d, v23.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                  "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        s0 += pa[i].to_f64 * pb[i].to_f64
        s1 += pa[i + 1].to_f64 * pb[i + 1].to_f64
        s2 += pa[i + 2].to_f64 * pb[i + 2].to_f64
        s3 += pa[i + 3].to_f64 * pb[i + 3].to_f64
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      sum += pa[i].to_f64 * pb[i].to_f64
      i += 1
    end
    sum
  end

  # Computes the inner (dot) product `sum(a[i] * b[i])` of two equal-length
  # `Float64` slices (AArch64 NEON FMA accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  def self.dot_product(a : Slice(Float64), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fmla v0.2d, v4.2d, v6.2d\n" \
          "fmla v1.2d, v5.2d, v7.2d\n" \
          "fmla v2.2d, v16.2d, v18.2d\n" \
          "fmla v3.2d, v17.2d, v19.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        s0 += pa[i] * pb[i]
        s1 += pa[i + 1] * pb[i + 1]
        s2 += pa[i + 2] * pb[i + 2]
        s3 += pa[i + 3] * pb[i + 3]
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      sum += pa[i] * pb[i]
      i += 1
    end
    sum
  end

  # Computes the inner (dot) product of a `Float32` slice and a `Float64` slice
  # in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.dot_product(a : Slice(Float32), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    limit = n & ~3
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0

    while i < limit
      s0 += pa[i].to_f64 * pb[i]
      s1 += pa[i + 1].to_f64 * pb[i + 1]
      s2 += pa[i + 2].to_f64 * pb[i + 2]
      s3 += pa[i + 3].to_f64 * pb[i + 3]
      i += 4
    end

    sum = (s0 + s1) + (s2 + s3)
    while i < n
      sum += pa[i].to_f64 * pb[i]
      i += 1
    end
    sum
  end

  # Computes the inner (dot) product of a `Float64` slice and a `Float32` slice
  # in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.dot_product(a : Slice(Float64), b : Slice(Float32)) : Float64
    dot_product(b, a)
  end

  @[AlwaysInline]
  private def self.as_slice(a : Array(Float32)) : Slice(Float32)
    Slice.new(a.to_unsafe, a.size)
  end

  @[AlwaysInline]
  private def self.as_slice(a : Array(Float64)) : Slice(Float64)
    Slice.new(a.to_unsafe, a.size)
  end

  # Computes the `Float64`-accumulating inner (dot) product of two equal-length
  # `Array(Float32)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.dot_product(a : Array(Float32), b : Array(Float32)) : Float64
    dot_product(as_slice(a), as_slice(b))
  end

  # Computes the inner (dot) product of two equal-length `Array(Float64)` vectors.
  # Raises `ArgumentError` on dimension mismatch.
  def self.dot_product(a : Array(Float64), b : Array(Float64)) : Float64
    dot_product(as_slice(a), as_slice(b))
  end

  # Alias for `dot_product`.
  def self.inner_product(a, b) : Float64
    dot_product(a, b)
  end

  # Computes the `Float64`-accumulating squared Euclidean distance
  # `sum((a[i] - b[i])^2)` over two equal-length `Float32` slices (AArch64 NEON
  # FMA accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # VectorDistance.l2_squared([1.0_f32, 2.0_f32], [4.0_f32, 6.0_f32]) # => 25.0
  # ```
  def self.l2_squared(a : Slice(Float32), b : Slice(Float32)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fcvtl v16.2d, v4.2s\n" \
          "fcvtl2 v17.2d, v4.4s\n" \
          "fcvtl v18.2d, v5.2s\n" \
          "fcvtl2 v19.2d, v5.4s\n" \
          "fcvtl v20.2d, v6.2s\n" \
          "fcvtl2 v21.2d, v6.4s\n" \
          "fcvtl v22.2d, v7.2s\n" \
          "fcvtl2 v23.2d, v7.4s\n" \
          "fsub v16.2d, v16.2d, v20.2d\n" \
          "fsub v17.2d, v17.2d, v21.2d\n" \
          "fsub v18.2d, v18.2d, v22.2d\n" \
          "fsub v19.2d, v19.2d, v23.2d\n" \
          "fmla v0.2d, v16.2d, v16.2d\n" \
          "fmla v1.2d, v17.2d, v17.2d\n" \
          "fmla v2.2d, v18.2d, v18.2d\n" \
          "fmla v3.2d, v19.2d, v19.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                  "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        d0 = pa[i].to_f64 - pb[i].to_f64
        d1 = pa[i + 1].to_f64 - pb[i + 1].to_f64
        d2 = pa[i + 2].to_f64 - pb[i + 2].to_f64
        d3 = pa[i + 3].to_f64 - pb[i + 3].to_f64
        s0 += d0 * d0
        s1 += d1 * d1
        s2 += d2 * d2
        s3 += d3 * d3
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      d = pa[i].to_f64 - pb[i].to_f64
      sum += d * d
      i += 1
    end
    sum
  end

  # Computes squared Euclidean distance `sum((a[i] - b[i])^2)` over two
  # equal-length `Float64` slices (AArch64 NEON FMA accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  def self.l2_squared(a : Slice(Float64), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fsub v4.2d, v4.2d, v6.2d\n" \
          "fsub v5.2d, v5.2d, v7.2d\n" \
          "fsub v16.2d, v16.2d, v18.2d\n" \
          "fsub v17.2d, v17.2d, v19.2d\n" \
          "fmla v0.2d, v4.2d, v4.2d\n" \
          "fmla v1.2d, v5.2d, v5.2d\n" \
          "fmla v2.2d, v16.2d, v16.2d\n" \
          "fmla v3.2d, v17.2d, v17.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        d0 = pa[i] - pb[i]
        d1 = pa[i + 1] - pb[i + 1]
        d2 = pa[i + 2] - pb[i + 2]
        d3 = pa[i + 3] - pb[i + 3]
        s0 += d0 * d0
        s1 += d1 * d1
        s2 += d2 * d2
        s3 += d3 * d3
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      d = pa[i] - pb[i]
      sum += d * d
      i += 1
    end
    sum
  end

  # Computes squared Euclidean distance over a `Float32` slice and a `Float64`
  # slice in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.l2_squared(a : Slice(Float32), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    limit = n & ~3
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0

    while i < limit
      d0 = pa[i].to_f64 - pb[i]
      d1 = pa[i + 1].to_f64 - pb[i + 1]
      d2 = pa[i + 2].to_f64 - pb[i + 2]
      d3 = pa[i + 3].to_f64 - pb[i + 3]
      s0 += d0 * d0
      s1 += d1 * d1
      s2 += d2 * d2
      s3 += d3 * d3
      i += 4
    end

    sum = (s0 + s1) + (s2 + s3)
    while i < n
      d = pa[i].to_f64 - pb[i]
      sum += d * d
      i += 1
    end
    sum
  end

  # Computes squared Euclidean distance over a `Float64` slice and a `Float32`
  # slice in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.l2_squared(a : Slice(Float64), b : Slice(Float32)) : Float64
    l2_squared(b, a)
  end

  # Computes `Float64`-accumulating squared Euclidean distance over two
  # equal-length `Array(Float32)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.l2_squared(a : Array(Float32), b : Array(Float32)) : Float64
    l2_squared(as_slice(a), as_slice(b))
  end

  # Computes squared Euclidean distance over two equal-length `Array(Float64)`
  # vectors. Raises `ArgumentError` on dimension mismatch.
  def self.l2_squared(a : Array(Float64), b : Array(Float64)) : Float64
    l2_squared(as_slice(a), as_slice(b))
  end

  # Computes Euclidean (L2) distance `sqrt(l2_squared(a, b))` over two
  # equal-length `Float32` slices. Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # VectorDistance.l2_distance([1.0_f32, 2.0_f32], [4.0_f32, 6.0_f32]) # => 5.0
  # ```
  def self.l2_distance(a : Slice(Float32), b : Slice(Float32)) : Float64
    Math.sqrt(l2_squared(a, b))
  end

  # Computes Euclidean (L2) distance `sqrt(l2_squared(a, b))` over two
  # equal-length `Float64` slices. Raises `ArgumentError` on dimension mismatch.
  def self.l2_distance(a : Slice(Float64), b : Slice(Float64)) : Float64
    Math.sqrt(l2_squared(a, b))
  end

  # Computes Euclidean (L2) distance over a `Float32` slice and a `Float64`
  # slice. Raises `ArgumentError` on dimension mismatch.
  def self.l2_distance(a : Slice(Float32), b : Slice(Float64)) : Float64
    Math.sqrt(l2_squared(a, b))
  end

  # Computes Euclidean (L2) distance over a `Float64` slice and a `Float32`
  # slice. Raises `ArgumentError` on dimension mismatch.
  def self.l2_distance(a : Slice(Float64), b : Slice(Float32)) : Float64
    Math.sqrt(l2_squared(a, b))
  end

  # Computes Euclidean (L2) distance over two equal-length `Array(Float32)`
  # vectors. Raises `ArgumentError` on dimension mismatch.
  def self.l2_distance(a : Array(Float32), b : Array(Float32)) : Float64
    Math.sqrt(l2_squared(as_slice(a), as_slice(b)))
  end

  # Computes Euclidean (L2) distance over two equal-length `Array(Float64)`
  # vectors. Raises `ArgumentError` on dimension mismatch.
  def self.l2_distance(a : Array(Float64), b : Array(Float64)) : Float64
    Math.sqrt(l2_squared(as_slice(a), as_slice(b)))
  end

  # Computes `Float64`-accumulating Manhattan (L1) distance `sum(|a[i] - b[i]|)`
  # over two equal-length `Float32` slices (AArch64 NEON `fabd` accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # VectorDistance.l1_distance([1.0_f32, -2.0_f32], [4.0_f32, 2.0_f32]) # => 7.0
  # ```
  def self.l1_distance(a : Slice(Float32), b : Slice(Float32)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fcvtl v16.2d, v4.2s\n" \
          "fcvtl2 v17.2d, v4.4s\n" \
          "fcvtl v18.2d, v5.2s\n" \
          "fcvtl2 v19.2d, v5.4s\n" \
          "fcvtl v20.2d, v6.2s\n" \
          "fcvtl2 v21.2d, v6.4s\n" \
          "fcvtl v22.2d, v7.2s\n" \
          "fcvtl2 v23.2d, v7.4s\n" \
          "fabd v16.2d, v16.2d, v20.2d\n" \
          "fabd v17.2d, v17.2d, v21.2d\n" \
          "fabd v18.2d, v18.2d, v22.2d\n" \
          "fabd v19.2d, v19.2d, v23.2d\n" \
          "fadd v0.2d, v0.2d, v16.2d\n" \
          "fadd v1.2d, v1.2d, v17.2d\n" \
          "fadd v2.2d, v2.2d, v18.2d\n" \
          "fadd v3.2d, v3.2d, v19.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                  "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        s0 += (pa[i].to_f64 - pb[i].to_f64).abs
        s1 += (pa[i + 1].to_f64 - pb[i + 1].to_f64).abs
        s2 += (pa[i + 2].to_f64 - pb[i + 2].to_f64).abs
        s3 += (pa[i + 3].to_f64 - pb[i + 3].to_f64).abs
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      sum += (pa[i].to_f64 - pb[i].to_f64).abs
      i += 1
    end
    sum
  end

  # Computes Manhattan (L1) distance `sum(|a[i] - b[i]|)` over two equal-length
  # `Float64` slices (AArch64 NEON `fabd` accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  def self.l1_distance(a : Slice(Float64), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "mov x11, $3\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x10], #32\n" \
          "ldp q16, q17, [x9], #32\n" \
          "ldp q18, q19, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fabd v4.2d, v4.2d, v6.2d\n" \
          "fabd v5.2d, v5.2d, v7.2d\n" \
          "fabd v16.2d, v16.2d, v18.2d\n" \
          "fabd v17.2d, v17.2d, v19.2d\n" \
          "fadd v0.2d, v0.2d, v4.2d\n" \
          "fadd v1.2d, v1.2d, v5.2d\n" \
          "fadd v2.2d, v2.2d, v16.2d\n" \
          "fadd v3.2d, v3.2d, v17.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        s0 += (pa[i] - pb[i]).abs
        s1 += (pa[i + 1] - pb[i + 1]).abs
        s2 += (pa[i + 2] - pb[i + 2]).abs
        s3 += (pa[i + 3] - pb[i + 3]).abs
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      sum += (pa[i] - pb[i]).abs
      i += 1
    end
    sum
  end

  # Computes Manhattan (L1) distance over a `Float32` slice and a `Float64`
  # slice in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.l1_distance(a : Slice(Float32), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    limit = n & ~3
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0

    while i < limit
      s0 += (pa[i].to_f64 - pb[i]).abs
      s1 += (pa[i + 1].to_f64 - pb[i + 1]).abs
      s2 += (pa[i + 2].to_f64 - pb[i + 2]).abs
      s3 += (pa[i + 3].to_f64 - pb[i + 3]).abs
      i += 4
    end

    sum = (s0 + s1) + (s2 + s3)
    while i < n
      sum += (pa[i].to_f64 - pb[i]).abs
      i += 1
    end
    sum
  end

  # Computes Manhattan (L1) distance over a `Float64` slice and a `Float32`
  # slice in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.l1_distance(a : Slice(Float64), b : Slice(Float32)) : Float64
    l1_distance(b, a)
  end

  # Computes `Float64`-accumulating Manhattan (L1) distance over two equal-length
  # `Array(Float32)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.l1_distance(a : Array(Float32), b : Array(Float32)) : Float64
    l1_distance(as_slice(a), as_slice(b))
  end

  # Computes Manhattan (L1) distance over two equal-length `Array(Float64)`
  # vectors. Raises `ArgumentError` on dimension mismatch.
  def self.l1_distance(a : Array(Float64), b : Array(Float64)) : Float64
    l1_distance(as_slice(a), as_slice(b))
  end

  # Alias for `l1_distance`.
  def self.manhattan_distance(a, b) : Float64
    l1_distance(a, b)
  end

  # Single-pass cosine distance `1.0 - cosine_similarity(a, b)` in `[0.0, 2.0]`
  # over two equal-length `Float32` slices.
  #
  # Accumulates dot product and squared norms in full `Float64` precision
  # (AArch64 NEON FMA accelerated, with an 8x-unrolled portable fallback).
  # Returns `1.0` when either vector is empty or has zero L2 norm.
  # Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # a = [1.0_f32, 0.0_f32]
  # b = [0.0_f32, 1.0_f32]
  # VectorDistance.cosine_distance(a, b) # => 1.0
  # ```
  def self.cosine_distance(a : Slice(Float32), b : Slice(Float32)) : Float64
    n = check_same_dims(a.size, b.size)
    return 1.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    limit = n & ~7
    dot = 0.0
    na = 0.0
    nb = 0.0

    {% if flag?(:aarch64) %}
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "movi v4.2d, #0\n" \
          "movi v5.2d, #0\n" \
          "movi v6.2d, #0\n" \
          "movi v7.2d, #0\n" \
          "movi v16.2d, #0\n" \
          "movi v17.2d, #0\n" \
          "movi v18.2d, #0\n" \
          "movi v19.2d, #0\n" \
          "mov x9, $3\n" \
          "mov x10, $4\n" \
          "mov x11, $5\n" \
          "1:\n" \
          "ldp q20, q21, [x9], #32\n" \
          "ldp q22, q23, [x10], #32\n" \
          "subs x11, x11, #1\n" \
          "fcvtl v24.2d, v20.2s\n" \
          "fcvtl v25.2d, v22.2s\n" \
          "fcvtl2 v26.2d, v20.4s\n" \
          "fcvtl2 v27.2d, v22.4s\n" \
          "fmla v0.2d, v24.2d, v25.2d\n" \
          "fmla v4.2d, v24.2d, v24.2d\n" \
          "fmla v16.2d, v25.2d, v25.2d\n" \
          "fmla v1.2d, v26.2d, v27.2d\n" \
          "fmla v5.2d, v26.2d, v26.2d\n" \
          "fmla v17.2d, v27.2d, v27.2d\n" \
          "fcvtl v24.2d, v21.2s\n" \
          "fcvtl v25.2d, v23.2s\n" \
          "fcvtl2 v26.2d, v21.4s\n" \
          "fcvtl2 v27.2d, v23.4s\n" \
          "fmla v2.2d, v24.2d, v25.2d\n" \
          "fmla v6.2d, v24.2d, v24.2d\n" \
          "fmla v18.2d, v25.2d, v25.2d\n" \
          "fmla v3.2d, v26.2d, v27.2d\n" \
          "fmla v7.2d, v26.2d, v26.2d\n" \
          "fmla v19.2d, v27.2d, v27.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n" \
          "fadd v4.2d, v4.2d, v5.2d\n" \
          "fadd v6.2d, v6.2d, v7.2d\n" \
          "fadd v4.2d, v4.2d, v6.2d\n" \
          "faddp ${1:d}, v4.2d\n" \
          "fadd v16.2d, v16.2d, v17.2d\n" \
          "fadd v18.2d, v18.2d, v19.2d\n" \
          "fadd v16.2d, v16.2d, v18.2d\n" \
          "faddp ${2:d}, v16.2d\n"
                : "=&w"(dot), "=&w"(na), "=&w"(nb)
                : "r"(pa), "r"(pb), "r"(iters)
                : "x9", "x10", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                  "v24", "v25", "v26", "v27",
                  "cc", "memory"
        )
        i = limit
      end
    {% else %}
      dot0 = 0.0
      dot1 = 0.0
      dot2 = 0.0
      dot3 = 0.0
      dot4 = 0.0
      dot5 = 0.0
      dot6 = 0.0
      dot7 = 0.0
      na0 = 0.0
      na1 = 0.0
      na2 = 0.0
      na3 = 0.0
      na4 = 0.0
      na5 = 0.0
      na6 = 0.0
      na7 = 0.0
      nb0 = 0.0
      nb1 = 0.0
      nb2 = 0.0
      nb3 = 0.0
      nb4 = 0.0
      nb5 = 0.0
      nb6 = 0.0
      nb7 = 0.0

      while i < limit
        a0 = pa[i].to_f64
        a1 = pa[i + 1].to_f64
        a2 = pa[i + 2].to_f64
        a3 = pa[i + 3].to_f64
        a4 = pa[i + 4].to_f64
        a5 = pa[i + 5].to_f64
        a6 = pa[i + 6].to_f64
        a7 = pa[i + 7].to_f64
        b0 = pb[i].to_f64
        b1 = pb[i + 1].to_f64
        b2 = pb[i + 2].to_f64
        b3 = pb[i + 3].to_f64
        b4 = pb[i + 4].to_f64
        b5 = pb[i + 5].to_f64
        b6 = pb[i + 6].to_f64
        b7 = pb[i + 7].to_f64

        dot0 += a0 * b0
        dot1 += a1 * b1
        dot2 += a2 * b2
        dot3 += a3 * b3
        dot4 += a4 * b4
        dot5 += a5 * b5
        dot6 += a6 * b6
        dot7 += a7 * b7

        na0 += a0 * a0
        na1 += a1 * a1
        na2 += a2 * a2
        na3 += a3 * a3
        na4 += a4 * a4
        na5 += a5 * a5
        na6 += a6 * a6
        na7 += a7 * a7

        nb0 += b0 * b0
        nb1 += b1 * b1
        nb2 += b2 * b2
        nb3 += b3 * b3
        nb4 += b4 * b4
        nb5 += b5 * b5
        nb6 += b6 * b6
        nb7 += b7 * b7
        i += 8
      end

      dot = ((dot0 + dot1) + (dot2 + dot3)) + ((dot4 + dot5) + (dot6 + dot7))
      na = ((na0 + na1) + (na2 + na3)) + ((na4 + na5) + (na6 + na7))
      nb = ((nb0 + nb1) + (nb2 + nb3)) + ((nb4 + nb5) + (nb6 + nb7))
    {% end %}

    while i < n
      av = pa[i].to_f64
      bv = pb[i].to_f64
      dot += av * bv
      na += av * av
      nb += bv * bv
      i += 1
    end

    finalize_cosine_distance(dot, na, nb)
  end

  # Single-pass 4x-unrolled cosine distance `1.0 - cosine_similarity(a, b)` in
  # `[0.0, 2.0]` over two equal-length `Float64` slices.
  #
  # Returns `1.0` when either vector is empty or has zero L2 norm.
  # Raises `ArgumentError` on dimension mismatch.
  def self.cosine_distance(a : Slice(Float64), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 1.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    limit = n & ~3

    dot0 = 0.0
    dot1 = 0.0
    dot2 = 0.0
    dot3 = 0.0
    na0 = 0.0
    na1 = 0.0
    na2 = 0.0
    na3 = 0.0
    nb0 = 0.0
    nb1 = 0.0
    nb2 = 0.0
    nb3 = 0.0

    while i < limit
      a0 = pa[i]
      b0 = pb[i]
      a1 = pa[i + 1]
      b1 = pb[i + 1]
      a2 = pa[i + 2]
      b2 = pb[i + 2]
      a3 = pa[i + 3]
      b3 = pb[i + 3]

      dot0 += a0 * b0
      dot1 += a1 * b1
      dot2 += a2 * b2
      dot3 += a3 * b3

      na0 += a0 * a0
      na1 += a1 * a1
      na2 += a2 * a2
      na3 += a3 * a3

      nb0 += b0 * b0
      nb1 += b1 * b1
      nb2 += b2 * b2
      nb3 += b3 * b3
      i += 4
    end

    dot = (dot0 + dot1) + (dot2 + dot3)
    na = (na0 + na1) + (na2 + na3)
    nb = (nb0 + nb1) + (nb2 + nb3)

    while i < n
      av = pa[i]
      bv = pb[i]
      dot += av * bv
      na += av * av
      nb += bv * bv
      i += 1
    end

    finalize_cosine_distance(dot, na, nb)
  end

  # Single-pass 4x-unrolled cosine distance over a `Float32` slice and a
  # `Float64` slice in `Float64` precision.
  #
  # Returns `1.0` when either vector is empty or has zero L2 norm.
  # Raises `ArgumentError` on dimension mismatch.
  def self.cosine_distance(a : Slice(Float32), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 1.0 if n == 0

    pa = a.to_unsafe
    pb = b.to_unsafe
    i = 0
    limit = n & ~3

    dot0 = 0.0
    dot1 = 0.0
    dot2 = 0.0
    dot3 = 0.0
    na0 = 0.0
    na1 = 0.0
    na2 = 0.0
    na3 = 0.0
    nb0 = 0.0
    nb1 = 0.0
    nb2 = 0.0
    nb3 = 0.0

    while i < limit
      a0 = pa[i].to_f64
      b0 = pb[i]
      a1 = pa[i + 1].to_f64
      b1 = pb[i + 1]
      a2 = pa[i + 2].to_f64
      b2 = pb[i + 2]
      a3 = pa[i + 3].to_f64
      b3 = pb[i + 3]

      dot0 += a0 * b0
      dot1 += a1 * b1
      dot2 += a2 * b2
      dot3 += a3 * b3

      na0 += a0 * a0
      na1 += a1 * a1
      na2 += a2 * a2
      na3 += a3 * a3

      nb0 += b0 * b0
      nb1 += b1 * b1
      nb2 += b2 * b2
      nb3 += b3 * b3
      i += 4
    end

    dot = (dot0 + dot1) + (dot2 + dot3)
    na = (na0 + na1) + (na2 + na3)
    nb = (nb0 + nb1) + (nb2 + nb3)

    while i < n
      av = pa[i].to_f64
      bv = pb[i]
      dot += av * bv
      na += av * av
      nb += bv * bv
      i += 1
    end

    finalize_cosine_distance(dot, na, nb)
  end

  # Single-pass cosine distance over a `Float64` slice and a `Float32` slice
  # in `Float64` precision. Raises `ArgumentError` on dimension mismatch.
  def self.cosine_distance(a : Slice(Float64), b : Slice(Float32)) : Float64
    cosine_distance(b, a)
  end

  # Single-pass cosine distance over two equal-length `Array(Float32)` vectors.
  # Raises `ArgumentError` on dimension mismatch.
  def self.cosine_distance(a : Array(Float32), b : Array(Float32)) : Float64
    cosine_distance(as_slice(a), as_slice(b))
  end

  # Single-pass cosine distance over two equal-length `Array(Float64)` vectors.
  # Raises `ArgumentError` on dimension mismatch.
  def self.cosine_distance(a : Array(Float64), b : Array(Float64)) : Float64
    cosine_distance(as_slice(a), as_slice(b))
  end

  # Computes cosine similarity `1.0 - cosine_distance(a, b)` in `[-1.0, 1.0]`.
  #
  # Returns `0.0` when either vector is empty or has zero L2 norm.
  # Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # VectorDistance.cosine_similarity([1.0_f32, 0.0_f32], [1.0_f32, 0.0_f32]) # => 1.0
  # ```
  def self.cosine_similarity(a, b) : Float64
    1.0 - cosine_distance(a, b)
  end

  # Computes the `Float64`-accumulating L2 (Euclidean) norm `sqrt(sum(a[i]^2))`
  # of a `Float32` slice (AArch64 NEON FMA accelerated). Returns `0.0` if empty.
  #
  # ```
  # VectorDistance.norm([3.0_f32, 4.0_f32]) # => 5.0
  # ```
  def self.norm(a : Slice(Float32)) : Float64
    n = a.size
    return 0.0 if n == 0

    pa = a.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x11, $2\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "subs x11, x11, #1\n" \
          "fcvtl v16.2d, v4.2s\n" \
          "fcvtl2 v17.2d, v4.4s\n" \
          "fcvtl v18.2d, v5.2s\n" \
          "fcvtl2 v19.2d, v5.4s\n" \
          "fmla v0.2d, v16.2d, v16.2d\n" \
          "fmla v1.2d, v17.2d, v17.2d\n" \
          "fmla v2.2d, v18.2d, v18.2d\n" \
          "fmla v3.2d, v19.2d, v19.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(iters)
                : "x9", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5",
                  "v16", "v17", "v18", "v19", "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        v0 = pa[i].to_f64
        v1 = pa[i + 1].to_f64
        v2 = pa[i + 2].to_f64
        v3 = pa[i + 3].to_f64
        s0 += v0 * v0
        s1 += v1 * v1
        s2 += v2 * v2
        s3 += v3 * v3
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      v = pa[i].to_f64
      sum += v * v
      i += 1
    end
    Math.sqrt(sum)
  end

  # Computes the L2 (Euclidean) norm `sqrt(sum(a[i]^2))` of a `Float64` slice
  # (AArch64 NEON FMA accelerated). Returns `0.0` if empty.
  def self.norm(a : Slice(Float64)) : Float64
    n = a.size
    return 0.0 if n == 0

    pa = a.to_unsafe
    i = 0
    sum = 0.0

    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        asm(
          "movi v0.2d, #0\n" \
          "movi v1.2d, #0\n" \
          "movi v2.2d, #0\n" \
          "movi v3.2d, #0\n" \
          "mov x9, $1\n" \
          "mov x11, $2\n" \
          "1:\n" \
          "ldp q4, q5, [x9], #32\n" \
          "ldp q6, q7, [x9], #32\n" \
          "subs x11, x11, #1\n" \
          "fmla v0.2d, v4.2d, v4.2d\n" \
          "fmla v1.2d, v5.2d, v5.2d\n" \
          "fmla v2.2d, v6.2d, v6.2d\n" \
          "fmla v3.2d, v7.2d, v7.2d\n" \
          "b.ne 1b\n" \
          "fadd v0.2d, v0.2d, v1.2d\n" \
          "fadd v2.2d, v2.2d, v3.2d\n" \
          "fadd v0.2d, v0.2d, v2.2d\n" \
          "faddp ${0:d}, v0.2d\n"
                : "=&w"(sum)
                : "r"(pa), "r"(iters)
                : "x9", "x11",
                  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
        )
        i = limit
      end
    {% else %}
      limit = n & ~3
      s0 = 0.0
      s1 = 0.0
      s2 = 0.0
      s3 = 0.0

      while i < limit
        v0 = pa[i]
        v1 = pa[i + 1]
        v2 = pa[i + 2]
        v3 = pa[i + 3]
        s0 += v0 * v0
        s1 += v1 * v1
        s2 += v2 * v2
        s3 += v3 * v3
        i += 4
      end

      sum = (s0 + s1) + (s2 + s3)
    {% end %}

    while i < n
      v = pa[i]
      sum += v * v
      i += 1
    end
    Math.sqrt(sum)
  end

  # Computes the `Float64`-accumulating L2 (Euclidean) norm of an `Array(Float32)`.
  def self.norm(a : Array(Float32)) : Float64
    norm(as_slice(a))
  end

  # Computes the L2 (Euclidean) norm of an `Array(Float64)`.
  def self.norm(a : Array(Float64)) : Float64
    norm(as_slice(a))
  end

  # Returns a unit-length `Array(Float32)` copy of a `Float32` slice, or an
  # all-zero `Array(Float32)` of the same length when `norm(a) == 0.0`.
  #
  # ```
  # VectorDistance.normalize([3.0_f32, 4.0_f32]) # => [0.6_f32, 0.8_f32]
  # ```
  def self.normalize(a : Slice(Float32)) : Array(Float32)
    n = norm(a)
    return Array(Float32).new(a.size, 0.0_f32) if n == 0.0
    inv = 1.0 / n
    Array(Float32).new(a.size) { |i| (a.to_unsafe[i].to_f64 * inv).to_f32 }
  end

  # Returns a unit-length `Array(Float32)` copy of a `Float64` slice, or an
  # all-zero `Array(Float32)` of the same length when `norm(a) == 0.0`.
  def self.normalize(a : Slice(Float64)) : Array(Float32)
    n = norm(a)
    return Array(Float32).new(a.size, 0.0_f32) if n == 0.0
    inv = 1.0 / n
    Array(Float32).new(a.size) { |i| (a.to_unsafe[i] * inv).to_f32 }
  end

  # Returns a unit-length `Array(Float32)` copy of an `Array(Float32)`, or an
  # all-zero `Array(Float32)` of the same length when `norm(a) == 0.0`.
  def self.normalize(a : Array(Float32)) : Array(Float32)
    normalize(as_slice(a))
  end

  # Returns a unit-length `Array(Float32)` copy of an `Array(Float64)`, or an
  # all-zero `Array(Float32)` of the same length when `norm(a) == 0.0`.
  def self.normalize(a : Array(Float64)) : Array(Float32)
    normalize(as_slice(a))
  end

  # Computes coordinate-wise Hamming distance (number of positions where
  # `a[i] != b[i]`) over two equal-length `Float32` slices (AArch64 NEON
  # accelerated). Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # VectorDistance.hamming_distance([1.0_f32, 0.0_f32, 1.0_f32], [1.0_f32, 1.0_f32, 0.0_f32]) # => 2.0
  # ```
  def self.hamming_distance(a : Slice(Float32), b : Slice(Float32)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0
    hamming_distance_f32_ptr(a.to_unsafe, b.to_unsafe, n).to_f64
  end

  # Computes coordinate-wise Hamming distance over two equal-length `Float64`
  # slices. Raises `ArgumentError` on dimension mismatch.
  def self.hamming_distance(a : Slice(Float64), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0
    pa = a.to_unsafe
    pb = b.to_unsafe
    cnt = 0
    i = 0
    while i < n
      cnt += 1 if pa[i] != pb[i]
      i += 1
    end
    cnt.to_f64
  end

  # Computes coordinate-wise Hamming distance over a `Float32` slice and a
  # `Float64` slice. Raises `ArgumentError` on dimension mismatch.
  def self.hamming_distance(a : Slice(Float32), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0
    pa = a.to_unsafe
    pb = b.to_unsafe
    cnt = 0
    i = 0
    while i < n
      cnt += 1 if pa[i].to_f64 != pb[i]
      i += 1
    end
    cnt.to_f64
  end

  # Computes coordinate-wise Hamming distance over a `Float64` slice and a
  # `Float32` slice. Raises `ArgumentError` on dimension mismatch.
  def self.hamming_distance(a : Slice(Float64), b : Slice(Float32)) : Float64
    hamming_distance(b, a)
  end

  # Computes coordinate-wise Hamming distance over two equal-length
  # `Array(Float32)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.hamming_distance(a : Array(Float32), b : Array(Float32)) : Float64
    hamming_distance(as_slice(a), as_slice(b))
  end

  # Computes coordinate-wise Hamming distance over two equal-length
  # `Array(Float64)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.hamming_distance(a : Array(Float64), b : Array(Float64)) : Float64
    hamming_distance(as_slice(a), as_slice(b))
  end

  # Computes Chebyshev (L-infinity) distance `max_i |a[i] - b[i]|` over two
  # equal-length `Float32` slices (AArch64 NEON accelerated).
  #
  # Returns `0.0` for empty slices. Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # VectorDistance.chebyshev_distance([1.0_f32, -5.0_f32, 2.0_f32], [2.0_f32, 3.0_f32, 0.0_f32]) # => 8.0
  # ```
  def self.chebyshev_distance(a : Slice(Float32), b : Slice(Float32)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0
    chebyshev_distance_f32_ptr(a.to_unsafe, b.to_unsafe, n).to_f64
  end

  # Computes Chebyshev (L-infinity) distance `max_i |a[i] - b[i]|` over two
  # equal-length `Float64` slices. Raises `ArgumentError` on dimension mismatch.
  def self.chebyshev_distance(a : Slice(Float64), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0
    pa = a.to_unsafe
    pb = b.to_unsafe
    best = 0.0
    i = 0
    while i < n
      d = (pa[i] - pb[i]).abs
      best = d if d > best
      i += 1
    end
    best
  end

  # Computes Chebyshev (L-infinity) distance over a `Float32` slice and a
  # `Float64` slice. Raises `ArgumentError` on dimension mismatch.
  def self.chebyshev_distance(a : Slice(Float32), b : Slice(Float64)) : Float64
    n = check_same_dims(a.size, b.size)
    return 0.0 if n == 0
    pa = a.to_unsafe
    pb = b.to_unsafe
    best = 0.0
    i = 0
    while i < n
      d = (pa[i].to_f64 - pb[i]).abs
      best = d if d > best
      i += 1
    end
    best
  end

  # Computes Chebyshev (L-infinity) distance over a `Float64` slice and a
  # `Float32` slice. Raises `ArgumentError` on dimension mismatch.
  def self.chebyshev_distance(a : Slice(Float64), b : Slice(Float32)) : Float64
    chebyshev_distance(b, a)
  end

  # Computes Chebyshev (L-infinity) distance over two equal-length
  # `Array(Float32)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.chebyshev_distance(a : Array(Float32), b : Array(Float32)) : Float64
    chebyshev_distance(as_slice(a), as_slice(b))
  end

  # Computes Chebyshev (L-infinity) distance over two equal-length
  # `Array(Float64)` vectors. Raises `ArgumentError` on dimension mismatch.
  def self.chebyshev_distance(a : Array(Float64), b : Array(Float64)) : Float64
    chebyshev_distance(as_slice(a), as_slice(b))
  end

  # Dispatches a "smaller is closer" distance metric between two `Float32` slices.
  #
  # For `Metric::DotProduct` (`Metric::InnerProduct`), returns `-dot_product(a, b)`
  # so nearest neighbors sort ascending by distance.
  # Raises `ArgumentError` on dimension mismatch.
  #
  # ```
  # a = [1.0_f32, 0.0_f32]
  # b = [0.0_f32, 1.0_f32]
  # VectorDistance.distance(VectorDistance::Metric::Cosine, a, b) # => 1.0
  # VectorDistance.distance(VectorDistance::Metric::L2, a, b)     # => 1.4142135623730951
  # ```
  def self.distance(metric : Metric, a : Slice(Float32), b : Slice(Float32)) : Float64
    case metric
    when Metric::Cosine     then cosine_distance(a, b)
    when Metric::L2         then l2_distance(a, b)
    when Metric::DotProduct then -dot_product(a, b)
    when Metric::L1         then l1_distance(a, b)
    when Metric::Hamming    then hamming_distance(a, b)
    when Metric::Chebyshev  then chebyshev_distance(a, b)
    else                         raise ArgumentError.new("Unsupported metric: #{metric}")
    end
  end

  # Dispatches a "smaller is closer" distance metric between two `Float64` slices.
  # Raises `ArgumentError` on dimension mismatch.
  def self.distance(metric : Metric, a : Slice(Float64), b : Slice(Float64)) : Float64
    case metric
    when Metric::Cosine     then cosine_distance(a, b)
    when Metric::L2         then l2_distance(a, b)
    when Metric::DotProduct then -dot_product(a, b)
    when Metric::L1         then l1_distance(a, b)
    when Metric::Hamming    then hamming_distance(a, b)
    when Metric::Chebyshev  then chebyshev_distance(a, b)
    else                         raise ArgumentError.new("Unsupported metric: #{metric}")
    end
  end

  # Dispatches a "smaller is closer" distance metric between a `Float32` slice
  # and a `Float64` slice. Raises `ArgumentError` on dimension mismatch.
  def self.distance(metric : Metric, a : Slice(Float32), b : Slice(Float64)) : Float64
    case metric
    when Metric::Cosine     then cosine_distance(a, b)
    when Metric::L2         then l2_distance(a, b)
    when Metric::DotProduct then -dot_product(a, b)
    when Metric::L1         then l1_distance(a, b)
    when Metric::Hamming    then hamming_distance(a, b)
    when Metric::Chebyshev  then chebyshev_distance(a, b)
    else                         raise ArgumentError.new("Unsupported metric: #{metric}")
    end
  end

  # Dispatches a "smaller is closer" distance metric between a `Float64` slice
  # and a `Float32` slice. Raises `ArgumentError` on dimension mismatch.
  def self.distance(metric : Metric, a : Slice(Float64), b : Slice(Float32)) : Float64
    distance(metric, b, a)
  end

  # Dispatches a "smaller is closer" distance metric between two `Array(Float32)`
  # vectors. Raises `ArgumentError` on dimension mismatch.
  def self.distance(metric : Metric, a : Array(Float32), b : Array(Float32)) : Float64
    distance(metric, as_slice(a), as_slice(b))
  end

  # Dispatches a "smaller is closer" distance metric between two `Array(Float64)`
  # vectors. Raises `ArgumentError` on dimension mismatch.
  def self.distance(metric : Metric, a : Array(Float64), b : Array(Float64)) : Float64
    distance(metric, as_slice(a), as_slice(b))
  end

  @[AlwaysInline]
  private def self.finalize_cosine_distance(dot : Float64, na : Float64, nb : Float64) : Float64
    denom = Math.sqrt(na * nb)
    return 1.0 if denom == 0.0
    sim = (dot / denom).clamp(-1.0, 1.0)
    1.0 - sim
  end

  # ------------------------------------------------------------------
  # Vector parsing helpers (pure stdlib)
  # ------------------------------------------------------------------

  # Parses a JSON/bracket-encoded float vector from raw UTF-8 `bytes`
  # (e.g. `"[0.1, -2.5, 3e-2]"`) into an `Array(Float64)`.
  #
  # Raises `ArgumentError` if the input is missing enclosing brackets, contains
  # empty elements or trailing commas, or has an unparseable float token.
  #
  # ```
  # VectorDistance.parse_vector_f64("[0.1, -2.5, 3e-2]".to_slice) # => [0.1, -2.5, 0.03]
  # ```
  def self.parse_vector_f64(bytes : Bytes) : Array(Float64)
    ptr = bytes.to_unsafe
    len = bytes.size

    left = 0
    while left < len && ascii_space?(ptr[left])
      left += 1
    end
    right = len - 1
    while right >= left && ascii_space?(ptr[right])
      right -= 1
    end

    unless left < right && ptr[left] == '['.ord.to_u8 && ptr[right] == ']'.ord.to_u8
      raise ArgumentError.new("Invalid vector literal #{String.new(bytes).inspect}: expected '[...]'")
    end

    pos = left + 1
    end_pos = right
    while pos < end_pos && ascii_space?(ptr[pos])
      pos += 1
    end
    return [] of Float64 if pos >= end_pos

    result = [] of Float64
    while pos < end_pos
      while pos < end_pos && ascii_space?(ptr[pos])
        pos += 1
      end
      tok_start = pos
      while pos < end_pos && ptr[pos] != ','.ord.to_u8
        pos += 1
      end
      tok_end = pos
      while tok_end > tok_start && ascii_space?(ptr[tok_end - 1])
        tok_end -= 1
      end

      if tok_end == tok_start
        raise ArgumentError.new("Invalid empty element in vector literal #{String.new(bytes).inspect}")
      end

      token = String.new(Bytes.new(ptr + tok_start, tok_end - tok_start))
      val = token.to_f64?
      if val.nil?
        raise ArgumentError.new("Invalid float #{token.inspect} in vector literal")
      end
      result << val

      if pos < end_pos && ptr[pos] == ','.ord.to_u8
        pos += 1
        look = pos
        while look < end_pos && ascii_space?(ptr[look])
          look += 1
        end
        if look >= end_pos
          raise ArgumentError.new("Trailing comma in vector literal #{String.new(bytes).inspect}")
        end
      end
    end

    result
  end

  # Parses a JSON/bracket-encoded float vector `String` into an `Array(Float64)`.
  #
  # Raises `ArgumentError` on malformed syntax.
  #
  # ```
  # VectorDistance.parse_vector_f64("[0.1, -2.5, 3e-2]") # => [0.1, -2.5, 0.03]
  # ```
  def self.parse_vector_f64(str : String) : Array(Float64)
    parse_vector_f64(str.to_slice)
  end

  # Parses a JSON/bracket-encoded float vector from raw UTF-8 `bytes` into an
  # `Array(Float32)`.
  #
  # Raises `ArgumentError` on malformed syntax.
  #
  # ```
  # VectorDistance.parse_vector_f32("[1.0, 2.5, -3.0]".to_slice) # => [1.0_f32, 2.5_f32, -3.0_f32]
  # ```
  def self.parse_vector_f32(bytes : Bytes) : Array(Float32)
    parsed = parse_vector_f64(bytes)
    Array(Float32).new(parsed.size) { |i| parsed[i].to_f32 }
  end

  # Parses a JSON/bracket-encoded float vector `String` into an `Array(Float32)`.
  #
  # Raises `ArgumentError` on malformed syntax.
  #
  # ```
  # VectorDistance.parse_vector_f32("[1.0, 2.5, -3.0]") # => [1.0_f32, 2.5_f32, -3.0_f32]
  # ```
  def self.parse_vector_f32(str : String) : Array(Float32)
    parse_vector_f32(str.to_slice)
  end

  @[AlwaysInline]
  private def self.ascii_space?(b : UInt8) : Bool
    b == 0x20_u8 || b == 0x09_u8 || b == 0x0A_u8 || b == 0x0D_u8
  end
end
