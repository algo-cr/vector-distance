require "math"
require "random"

module VectorDistance
  # ------------------------------------------------------------------
  # Binary, SQ8, and Product Quantization Kernels
  # ------------------------------------------------------------------

  # 1-bit Binary Quantization: packs each coordinate `v[i] >= threshold` into
  # a single bit inside `ceil(dim / 64)` `UInt64` words (32x compression vs Float32).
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

  # Fast hardware-popcount Hamming distance between two bit-packed `UInt64` binary codes.
  def self.binary_hamming_distance(a : Slice(UInt64) | Array(UInt64), b : Slice(UInt64) | Array(UInt64)) : Int32
    n = check_same_dims(a.size, b.size)
    pa = a.to_unsafe
    pb = b.to_unsafe
    dist = 0
    i = 0
    while i < n
      dist += (pa[i] ^ pb[i]).popcount.to_i32
      i += 1
    end
    dist
  end

  # Estimates cosine distance in `[0.0, 2.0]` from a binary Hamming distance over `dim` dimensions
  # via the Goemans-Williamson angular identity: `cos(theta) ≈ cos(pi * hamming / dim)`.
  def self.binary_cosine_distance(hamming_dist : Int32, dim : Int32) : Float64
    return 1.0 if dim <= 0
    (1.0 - Math.cos(Math::PI * hamming_dist.to_f64 / dim.to_f64)).clamp(0.0, 2.0)
  end

  # Standalone 8-bit per-dimension affine Scalar Quantizer (`SQ8`: `Float32` -> `Int8`, 4x compression).
  class ScalarQuantizer
    getter dimension : Int32 = 0
    getter? trained : Bool = false
    getter mins : Array(Float32)
    getter scales : Array(Float32)
    getter inv_scales : Array(Float32)

    def initialize
      @mins = [] of Float32
      @scales = [] of Float32
      @inv_scales = [] of Float32
    end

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
      @trained = true
    end

    def encode(vec : Array(Float32) | Slice(Float32)) : Array(Int8)
      raise Error.new("ScalarQuantizer must be trained before encoding") unless @trained
      raise ArgumentError.new("Vector dimension mismatch: expected #{@dimension}, got #{vec.size}") unless vec.size == @dimension
      VectorDistance.validate_finite!(vec)
      result = Array(Int8).new(@dimension, -128_i8)
      encode_into(vec.to_unsafe, result.to_unsafe)
      result
    end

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

    # Computes asymmetric squared L2 distance between full-precision `query` and SQ8 `code`.
    def asymmetric_l2_squared(query : Array(Float32) | Slice(Float32), code : Array(Int8) | Slice(Int8)) : Float64
      raise Error.new("ScalarQuantizer must be trained before distance evaluation") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      raise ArgumentError.new("Code dimension mismatch: expected #{@dimension}, got #{code.size}") unless code.size == @dimension
      qptr = query.to_unsafe
      cptr = code.to_unsafe
      mins = @mins.to_unsafe
      scales = @scales.to_unsafe
      sum = 0.0
      d = 0
      while d < @dimension
        v = mins[d] + (cptr[d].to_i32 + 128).to_f32 * scales[d]
        diff = qptr[d].to_f64 - v.to_f64
        sum += diff * diff
        d += 1
      end
      sum
    end

    # Computes asymmetric inner product between full-precision `query` and SQ8 `code`.
    def asymmetric_dot_product(query : Array(Float32) | Slice(Float32), code : Array(Int8) | Slice(Int8)) : Float64
      raise Error.new("ScalarQuantizer must be trained before distance evaluation") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      raise ArgumentError.new("Code dimension mismatch: expected #{@dimension}, got #{code.size}") unless code.size == @dimension
      qptr = query.to_unsafe
      cptr = code.to_unsafe
      mins = @mins.to_unsafe
      scales = @scales.to_unsafe
      dot = 0.0
      d = 0
      while d < @dimension
        v = mins[d] + (cptr[d].to_i32 + 128).to_f32 * scales[d]
        dot += qptr[d].to_f64 * v.to_f64
        d += 1
      end
      dot
    end
  end

  # Product Quantizer (`PQ`): partitions `dimension`-length vectors into `m` equal
  # subspaces (`sub_dim = dimension // m`) and learns up to `ksub` (<= 256) centroids
  # per subspace via k-means++ + Lloyd's iterations. Encodes each vector into `m` bytes
  # (`4 * dimension / m`x compression) and supports fast Asymmetric Distance Computation (ADC).
  class ProductQuantizer
    getter m : Int32
    getter ksub : Int32
    getter max_iters : Int32
    getter dimension : Int32 = 0
    getter sub_dim : Int32 = 0
    getter actual_ksub : Int32 = 0
    getter? trained : Bool = false

    # Flattened codebook: `m * actual_ksub * sub_dim` Float32s.
    # Centroid `(sub, c)` starts at `(sub * actual_ksub + c) * sub_dim`.
    getter codebooks : Array(Float32)

    @rng : Random::PCG32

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

    # Trains all `m` sub-quantizer codebooks from a contiguous `n * dim` `Float32` matrix.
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
      min_d2 = Array(Float64).new(n, Float64::INFINITY)
      assign = Array(Int32).new(n, 0)
      sums = Array(Float64).new(k * @sub_dim, 0.0)
      counts = Array(Int32).new(k, 0)

      @m.times do |sub|
        sub_off = sub * @sub_dim
        n.times do |i|
          (sv_ptr + i.to_i64 * @sub_dim).copy_from(data + i.to_i64 * dim + sub_off, @sub_dim)
        end

        cptr = cb_ptr + (sub.to_i64 * k * @sub_dim)

        # k-means++ seeding for subspace `sub`
        first = (@rng.next_u % n.to_u32).to_i32
        cptr.copy_from(sv_ptr + first.to_i64 * @sub_dim, @sub_dim)

        min_d2.fill(Float64::INFINITY)
        (1...k).each do |ci|
          prev_c = cptr + (ci - 1).to_i64 * @sub_dim
          total_d2 = 0.0
          n.times do |i|
            d2 = VectorDistance.l2_squared_f32_ptr(sv_ptr + i.to_i64 * @sub_dim, prev_c, @sub_dim).to_f64
            min_d2[i] = d2 if d2 < min_d2[i]
            total_d2 += min_d2[i]
          end

          chosen = if total_d2 <= 0.0
                     ci % n
                   else
                     r = @rng.next_float * total_d2
                     acc = 0.0
                     pick = n - 1
                     n.times do |i|
                       acc += min_d2[i]
                       if acc >= r
                         pick = i
                         break
                       end
                     end
                     pick
                   end
          (cptr + ci.to_i64 * @sub_dim).copy_from(sv_ptr + chosen.to_i64 * @sub_dim, @sub_dim)
        end

        # Lloyd's iterations for subspace `sub`
        assign.fill(0)
        @max_iters.times do
          changed = false
          sums.fill(0.0)
          counts.fill(0)

          n.times do |i|
            vptr = sv_ptr + i.to_i64 * @sub_dim
            best_c = 0
            best_d = Float64::INFINITY
            k.times do |c|
              d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * @sub_dim, @sub_dim).to_f64
              if d < best_d
                best_d = d
                best_c = c
              end
            end
            if assign[i] != best_c
              assign[i] = best_c
              changed = true
            end
            counts[best_c] += 1
            sbase = best_c * @sub_dim
            @sub_dim.times { |d| sums[sbase + d] += vptr[d].to_f64 }
          end

          k.times do |c|
            cnt = counts[c]
            next if cnt == 0
            inv = 1.0 / cnt.to_f64
            cbase = cptr + c.to_i64 * @sub_dim
            sbase = c * @sub_dim
            @sub_dim.times { |d| cbase[d] = (sums[sbase + d] * inv).to_f32 }
          end

          break unless changed
        end
      end

      @trained = true
    end

    # Encodes `vec` into an `m`-byte PQ code.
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
        best_c = 0
        best_d = Float32::INFINITY
        c = 0
        while c < k
          d = VectorDistance.l2_squared_f32_ptr(vptr, cbase + c.to_i64 * sd, sd)
          if d < best_d
            best_d = d
            best_c = c
          end
          c += 1
        end
        dst[sub] = best_c.to_u8
        sub += 1
      end
    end

    # Reconstructs an approximate `Float32` vector from an `m`-byte PQ code.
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
        while c < k
          tbase[c] = VectorDistance.l2_squared_f32_ptr(qsub, cbase + c.to_i64 * sd, sd)
          c += 1
        end
        sub += 1
      end
    end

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
        while c < k
          tbase[c] = VectorDistance.dot_product_f32_ptr(qsub, cbase + c.to_i64 * sd, sd)
          c += 1
        end
        sub += 1
      end
    end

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

    def build_l1_table(query : Array(Float32) | Slice(Float32)) : Array(Float32)
      raise Error.new("ProductQuantizer must be trained before building ADC table") unless @trained
      raise ArgumentError.new("Query dimension mismatch: expected #{@dimension}, got #{query.size}") unless query.size == @dimension
      table = Array(Float32).new(@m * @actual_ksub, 0.0_f32)
      build_l1_table_into(query.to_unsafe, table.to_unsafe)
      table
    end

    # Asymmetric Distance Computation (ADC): sums precomputed subspace lookup entries
    # for an `m`-byte PQ `code` in O(m) operations.
    @[AlwaysInline]
    def adc_distance(table : Pointer(Float32), code : Pointer(UInt8)) : Float64
      k = @actual_ksub
      sum = 0.0
      sub = 0
      while sub < @m
        sum += table[sub * k + code[sub].to_i32].to_f64
        sub += 1
      end
      sum
    end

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
