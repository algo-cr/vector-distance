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
    limit = n & ~3
    while i < limit
      unless ptr[i].finite? && ptr[i + 1].finite? && ptr[i + 2].finite? && ptr[i + 3].finite?
        raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
      end
      i += 4
    end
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
    limit = n & ~3
    while i < limit
      unless ptr[i].finite? && ptr[i + 1].finite? && ptr[i + 2].finite? && ptr[i + 3].finite?
        raise ArgumentError.new("Vector contains non-finite value (NaN or Infinity)")
      end
      i += 4
    end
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
