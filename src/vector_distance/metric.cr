module VectorDistance
  # Distance / similarity metric used by vector kernels and downstream indexes.
  enum Metric : UInt8
    Cosine
    L2
    DotProduct
    L1
    Hamming
    Chebyshev

    InnerProduct = DotProduct
    Manhattan    = L1
  end

  # Zero-copy view over a contiguous float vector (either `Float32` or `Float64`).
  alias VectorSlice = Slice(Float32) | Slice(Float64)

  # Validates that every element of a `Float32` buffer is finite (rejects `NaN` and `Inf`).
  @[AlwaysInline]
  def self.validate_finite!(ptr : Pointer(Float32), n : Int32) : Nil
    i = 0
    {% if flag?(:aarch64) %}
      limit = n & ~15
      if limit > 0
        iters = (limit >> 4).to_u64
        non_finite = 0_u32
        asm(
          "movz w12, #0x7f80, lsl #16\n" \
          "dup v4.4s, w12\n" \
          "movi v5.16b, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "1:\n" \
          "ldp q0, q1, [x9], #32\n" \
          "ldp q2, q3, [x9], #32\n" \
          "subs x10, x10, #1\n" \
          "and v0.16b, v0.16b, v4.16b\n" \
          "and v1.16b, v1.16b, v4.16b\n" \
          "and v2.16b, v2.16b, v4.16b\n" \
          "and v3.16b, v3.16b, v4.16b\n" \
          "cmeq v0.4s, v0.4s, v4.4s\n" \
          "cmeq v1.4s, v1.4s, v4.4s\n" \
          "cmeq v2.4s, v2.4s, v4.4s\n" \
          "cmeq v3.4s, v3.4s, v4.4s\n" \
          "orr v0.16b, v0.16b, v1.16b\n" \
          "orr v2.16b, v2.16b, v3.16b\n" \
          "orr v5.16b, v5.16b, v0.16b\n" \
          "orr v5.16b, v5.16b, v2.16b\n" \
          "b.ne 1b\n" \
          "umaxv s5, v5.4s\n" \
          "fmov ${0:w}, s5\n"
                : "=&r"(non_finite)
                : "r"(ptr), "r"(iters)
                : "x9", "x10", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
        )
        if non_finite != 0_u32
          raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
        end
        i = limit
      end
    {% else %}
      limit = n & ~3
      while i < limit
        unless ptr[i].finite? && ptr[i + 1].finite? && ptr[i + 2].finite? && ptr[i + 3].finite?
          raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
        end
        i += 4
      end
    {% end %}
    while i < n
      unless ptr[i].finite?
        raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
      end
      i += 1
    end
  end

  # Validates that every element of a `Float64` buffer is finite (rejects `NaN` and `Inf`).
  @[AlwaysInline]
  def self.validate_finite!(ptr : Pointer(Float64), n : Int32) : Nil
    i = 0
    {% if flag?(:aarch64) %}
      limit = n & ~7
      if limit > 0
        iters = (limit >> 3).to_u64
        non_finite = 0_u32
        asm(
          "movz x12, #0x7ff0, lsl #48\n" \
          "dup v4.2d, x12\n" \
          "movi v5.16b, #0\n" \
          "mov x9, $1\n" \
          "mov x10, $2\n" \
          "1:\n" \
          "ldp q0, q1, [x9], #32\n" \
          "ldp q2, q3, [x9], #32\n" \
          "subs x10, x10, #1\n" \
          "and v0.16b, v0.16b, v4.16b\n" \
          "and v1.16b, v1.16b, v4.16b\n" \
          "and v2.16b, v2.16b, v4.16b\n" \
          "and v3.16b, v3.16b, v4.16b\n" \
          "cmeq v0.2d, v0.2d, v4.2d\n" \
          "cmeq v1.2d, v1.2d, v4.2d\n" \
          "cmeq v2.2d, v2.2d, v4.2d\n" \
          "cmeq v3.2d, v3.2d, v4.2d\n" \
          "orr v0.16b, v0.16b, v1.16b\n" \
          "orr v2.16b, v2.16b, v3.16b\n" \
          "orr v5.16b, v5.16b, v0.16b\n" \
          "orr v5.16b, v5.16b, v2.16b\n" \
          "b.ne 1b\n" \
          "umaxv s5, v5.4s\n" \
          "fmov ${0:w}, s5\n"
                : "=&r"(non_finite)
                : "r"(ptr), "r"(iters)
                : "x9", "x10", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
        )
        if non_finite != 0_u32
          raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
        end
        i = limit
      end
    {% else %}
      limit = n & ~3
      while i < limit
        unless ptr[i].finite? && ptr[i + 1].finite? && ptr[i + 2].finite? && ptr[i + 3].finite?
          raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
        end
        i += 4
      end
    {% end %}
    while i < n
      unless ptr[i].finite?
        raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
      end
      i += 1
    end
  end

  def self.validate_finite!(vec : Array(Float32) | Slice(Float32)) : Nil
    validate_finite!(vec.to_unsafe, vec.size)
  end

  def self.validate_finite!(vec : Array(Float64) | Slice(Float64)) : Nil
    validate_finite!(vec.to_unsafe, vec.size)
  end

  @[AlwaysInline]
  protected def self.check_same_dims(len_a : Int32, len_b : Int32) : Int32
    unless len_a == len_b
      raise ArgumentError.new("Vector dimension mismatch: #{len_a} vs #{len_b}")
    end
    len_a
  end
end
