require "./spec_helper"

describe VectorDistance do
  describe "distance and similarity kernels" do
    it "computes exact dot_product, l2_squared, l2_distance, l1_distance, cosine_distance, cosine_similarity, norm, and normalize on Float32 and Float64" do
      # Length 7 exercises both the 4x unrolled loop and the scalar tail.
      a32 = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32, -1.0_f32, 0.5_f32, 2.5_f32]
      b32 = [2.0_f32, -1.0_f32, 0.0_f32, 4.0_f32, 3.0_f32, 1.5_f32, -0.5_f32]
      a64 = a32.map(&.to_f64)
      b64 = b32.map(&.to_f64)

      expected_dot = 1.0 * 2.0 + 2.0 * (-1.0) + 3.0 * 0.0 + 4.0 * 4.0 + (-1.0) * 3.0 + 0.5 * 1.5 + 2.5 * (-0.5)
      expected_l2_sq = (1.0 - 2.0) ** 2 + (2.0 + 1.0) ** 2 + 3.0 ** 2 + 0.0 ** 2 + (-1.0 - 3.0) ** 2 + (0.5 - 1.5) ** 2 + (2.5 + 0.5) ** 2
      expected_l1 = (1.0 - 2.0).abs + (2.0 + 1.0).abs + 3.0 + 0.0 + (-1.0 - 3.0).abs + (0.5 - 1.5).abs + (2.5 + 0.5).abs
      expected_norm_a = Math.sqrt(a64.sum { |x| x * x })
      expected_norm_b = Math.sqrt(b64.sum { |x| x * x })
      expected_cos_dist = 1.0 - (expected_dot / (expected_norm_a * expected_norm_b))

      s_a32 = Slice.new(a32.to_unsafe, a32.size)
      s_b32 = Slice.new(b32.to_unsafe, b32.size)
      s_a64 = Slice.new(a64.to_unsafe, a64.size)
      s_b64 = Slice.new(b64.to_unsafe, b64.size)

      # VectorSlice union alias check
      v_slice : VectorDistance::VectorSlice = s_a32
      v_slice.size.should eq(7)

      VectorDistance.dot_product(s_a32, s_b32).should be_close(expected_dot, 1e-6)
      VectorDistance.dot_product(s_a64, s_b64).should be_close(expected_dot, 1e-12)
      VectorDistance.dot_product(s_a32, s_b64).should be_close(expected_dot, 1e-6)
      VectorDistance.dot_product(s_a64, s_b32).should be_close(expected_dot, 1e-6)
      VectorDistance.dot_product(a32, b32).should be_close(expected_dot, 1e-6)
      VectorDistance.dot_product(a64, b64).should be_close(expected_dot, 1e-12)
      VectorDistance.inner_product(a32, b32).should be_close(expected_dot, 1e-6)
      VectorDistance.inner_product(a64, b64).should be_close(expected_dot, 1e-12)

      VectorDistance.l2_squared(s_a32, s_b32).should be_close(expected_l2_sq, 1e-6)
      VectorDistance.l2_squared(s_a64, s_b64).should be_close(expected_l2_sq, 1e-12)
      VectorDistance.l2_squared(s_a32, s_b64).should be_close(expected_l2_sq, 1e-6)
      VectorDistance.l2_squared(s_a64, s_b32).should be_close(expected_l2_sq, 1e-6)
      VectorDistance.l2_squared(a32, b32).should be_close(expected_l2_sq, 1e-6)
      VectorDistance.l2_squared(a64, b64).should be_close(expected_l2_sq, 1e-12)

      VectorDistance.l2_distance(s_a32, s_b32).should be_close(Math.sqrt(expected_l2_sq), 1e-6)
      VectorDistance.l2_distance(s_a64, s_b64).should be_close(Math.sqrt(expected_l2_sq), 1e-12)
      VectorDistance.l2_distance(s_a32, s_b64).should be_close(Math.sqrt(expected_l2_sq), 1e-6)
      VectorDistance.l2_distance(s_a64, s_b32).should be_close(Math.sqrt(expected_l2_sq), 1e-6)
      VectorDistance.l2_distance(a32, b32).should be_close(Math.sqrt(expected_l2_sq), 1e-6)
      VectorDistance.l2_distance(a64, b64).should be_close(Math.sqrt(expected_l2_sq), 1e-12)

      VectorDistance.l1_distance(s_a32, s_b32).should be_close(expected_l1, 1e-6)
      VectorDistance.l1_distance(s_a64, s_b64).should be_close(expected_l1, 1e-12)
      VectorDistance.l1_distance(s_a32, s_b64).should be_close(expected_l1, 1e-6)
      VectorDistance.l1_distance(s_a64, s_b32).should be_close(expected_l1, 1e-6)
      VectorDistance.l1_distance(a32, b32).should be_close(expected_l1, 1e-6)
      VectorDistance.l1_distance(a64, b64).should be_close(expected_l1, 1e-12)
      VectorDistance.manhattan_distance(a32, b32).should be_close(expected_l1, 1e-6)
      VectorDistance.manhattan_distance(a64, b64).should be_close(expected_l1, 1e-12)

      VectorDistance.cosine_distance(s_a32, s_b32).should be_close(expected_cos_dist, 1e-6)
      VectorDistance.cosine_distance(s_a64, s_b64).should be_close(expected_cos_dist, 1e-12)
      VectorDistance.cosine_distance(s_a32, s_b64).should be_close(expected_cos_dist, 1e-6)
      VectorDistance.cosine_distance(s_a64, s_b32).should be_close(expected_cos_dist, 1e-6)
      VectorDistance.cosine_distance(a32, b32).should be_close(expected_cos_dist, 1e-6)
      VectorDistance.cosine_distance(a64, b64).should be_close(expected_cos_dist, 1e-12)
      VectorDistance.cosine_similarity(s_a32, s_b32).should be_close(1.0 - expected_cos_dist, 1e-6)
      VectorDistance.cosine_similarity(s_a64, s_b64).should be_close(1.0 - expected_cos_dist, 1e-12)

      VectorDistance.norm(s_a32).should be_close(expected_norm_a, 1e-6)
      VectorDistance.norm(s_a64).should be_close(expected_norm_a, 1e-12)
      VectorDistance.norm(a32).should be_close(expected_norm_a, 1e-6)
      VectorDistance.norm(a64).should be_close(expected_norm_a, 1e-12)
      VectorDistance.norm_f32_ptr(a32.to_unsafe, a32.size).should be_close(expected_norm_a, 1e-5)

      unit32 = VectorDistance.normalize(s_a32)
      unit32.size.should eq(a32.size)
      VectorDistance.norm(unit32).should be_close(1.0, 1e-6)
      VectorDistance.cosine_distance(unit32, a32).should be_close(0.0, 1e-6)

      unit64 = VectorDistance.normalize(a64)
      unit64.size.should eq(a64.size)
      VectorDistance.norm(unit64).should be_close(1.0, 1e-6)
      VectorDistance.cosine_distance(unit64, a32).should be_close(0.0, 1e-6)
    end

    it "maintains NEON vs scalar parity across every vector length 1..257" do
      rng = Random::PCG32.new(2026_u64)
      (1..257).each do |len|
        a32 = Array(Float32).new(len) { (rng.next_float * 2.0 - 1.0).to_f32 }
        b32 = Array(Float32).new(len) { (rng.next_float * 2.0 - 1.0).to_f32 }
        # Force a few equal coordinates so Hamming exercises both equal and unequal paths
        if len >= 3
          b32[0] = a32[0]
          b32[len // 2] = a32[len // 2]
        end
        a64 = a32.map(&.to_f64)
        b64 = b32.map(&.to_f64)

        sa32 = Slice.new(a32.to_unsafe, len)
        sb32 = Slice.new(b32.to_unsafe, len)
        sa64 = Slice.new(a64.to_unsafe, len)
        sb64 = Slice.new(b64.to_unsafe, len)

        ref_cos = scalar_reference_cosine_distance(sa32, sb32)
        VectorDistance.cosine_distance(sa32, sb32).should be_close(ref_cos, 1e-12)
        VectorDistance.cosine_distance(sa64, sb64).should be_close(ref_cos, 1e-12)
        VectorDistance.cosine_distance(sa32, sb64).should be_close(ref_cos, 1e-12)

        ref_dot = VectorDistance.dot_product(sa64, sb64)
        ref_l2_sq = VectorDistance.l2_squared(sa64, sb64)
        ref_l1 = VectorDistance.l1_distance(sa64, sb64)
        ref_hamming = VectorDistance.hamming_distance(sa64, sb64)
        ref_cheb = VectorDistance.chebyshev_distance(sa64, sb64)
        ref_norm = VectorDistance.norm(sa64)

        VectorDistance.dot_product(sa32, sb32).should be_close(ref_dot, 1e-11)
        VectorDistance.l2_squared(sa32, sb32).should be_close(ref_l2_sq, 1e-11)
        VectorDistance.l2_distance(sa32, sb32).should be_close(Math.sqrt(ref_l2_sq), 1e-11)
        VectorDistance.l1_distance(sa32, sb32).should be_close(ref_l1, 1e-11)
        VectorDistance.hamming_distance(sa32, sb32).should eq(ref_hamming)
        VectorDistance.chebyshev_distance(sa32, sb32).should be_close(ref_cheb, 1e-6)
        VectorDistance.norm(sa32).should be_close(ref_norm, 1e-11)

        # Pointer Float32 kernels (Float32 accumulation)
        VectorDistance.dot_product_f32_ptr(a32.to_unsafe, b32.to_unsafe, len).to_f64.should be_close(ref_dot, 1e-3)
        VectorDistance.norm_sq_f32_ptr(a32.to_unsafe, len).to_f64.should be_close(ref_norm * ref_norm, 1e-3)
        VectorDistance.l2_squared_f32_ptr(a32.to_unsafe, b32.to_unsafe, len).to_f64.should be_close(ref_l2_sq, 1e-3)
        VectorDistance.l1_distance_f32_ptr(a32.to_unsafe, b32.to_unsafe, len).to_f64.should be_close(ref_l1, 1e-3)
        VectorDistance.hamming_distance_f32_ptr(a32.to_unsafe, b32.to_unsafe, len).to_f64.should eq(ref_hamming)
        VectorDistance.chebyshev_distance_f32_ptr(a32.to_unsafe, b32.to_unsafe, len).to_f64.should be_close(ref_cheb, 1e-6)
        VectorDistance.norm_f32_ptr(a32.to_unsafe, len).should be_close(ref_norm, 1e-3)

        # Batched 4-way pointer kernels
        d0, d1, d2, d3 = VectorDistance.dot_product_f32_ptr_x4(
          a32.to_unsafe, b32.to_unsafe, a32.to_unsafe, b32.to_unsafe, a32.to_unsafe, len
        )
        d0.to_f64.should be_close(ref_dot, 1e-3)
        d1.to_f64.should be_close(ref_norm * ref_norm, 1e-3)
        d2.to_f64.should be_close(ref_dot, 1e-3)
        d3.to_f64.should be_close(ref_norm * ref_norm, 1e-3)

        l0, l1, l2, l3 = VectorDistance.l2_squared_f32_ptr_x4(
          a32.to_unsafe, b32.to_unsafe, a32.to_unsafe, b32.to_unsafe, a32.to_unsafe, len
        )
        l0.to_f64.should be_close(ref_l2_sq, 1e-3)
        l1.to_f64.should be_close(0.0, 1e-5)
        l2.to_f64.should be_close(ref_l2_sq, 1e-3)
        l3.to_f64.should be_close(0.0, 1e-5)
      end
    end

    it "supports Hamming, Chebyshev, and Metric aliases via distance dispatch on Float32, Float64, and mixed slices" do
      a32 = [1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32]
      b32 = [1.0_f32, 1.0_f32, 0.0_f32, 0.0_f32]
      a64 = a32.map(&.to_f64)
      b64 = b32.map(&.to_f64)

      VectorDistance.hamming_distance(a32, b32).should eq(2.0)
      VectorDistance.hamming_distance(a64, b64).should eq(2.0)
      VectorDistance.hamming_distance(Slice.new(a32.to_unsafe, 4), Slice.new(b64.to_unsafe, 4)).should eq(2.0)
      VectorDistance.hamming_distance(Slice.new(a64.to_unsafe, 4), Slice.new(b32.to_unsafe, 4)).should eq(2.0)
      VectorDistance.distance(VectorDistance::Metric::Hamming, a32, b32).should eq(2.0)
      VectorDistance.distance(VectorDistance::Metric::Hamming, a64, b64).should eq(2.0)

      c32 = [1.0_f32, -5.0_f32, 2.0_f32]
      d32 = [2.0_f32, 3.0_f32, 0.0_f32]
      c64 = c32.map(&.to_f64)
      d64 = d32.map(&.to_f64)

      VectorDistance.chebyshev_distance(c32, d32).should be_close(8.0, 1e-6)
      VectorDistance.chebyshev_distance(c64, d64).should be_close(8.0, 1e-12)
      VectorDistance.chebyshev_distance(Slice.new(c32.to_unsafe, 3), Slice.new(d64.to_unsafe, 3)).should be_close(8.0, 1e-6)
      VectorDistance.chebyshev_distance(Slice.new(c64.to_unsafe, 3), Slice.new(d32.to_unsafe, 3)).should be_close(8.0, 1e-6)
      VectorDistance.distance(VectorDistance::Metric::Chebyshev, c32, d32).should be_close(8.0, 1e-6)
      VectorDistance.distance(VectorDistance::Metric::Chebyshev, c64, d64).should be_close(8.0, 1e-12)

      VectorDistance::Metric::InnerProduct.should eq(VectorDistance::Metric::DotProduct)
      VectorDistance::Metric::Manhattan.should eq(VectorDistance::Metric::L1)
      VectorDistance.distance(VectorDistance::Metric::InnerProduct, c32, d32).should be_close(-VectorDistance.dot_product(c32, d32), 1e-6)
      VectorDistance.distance(VectorDistance::Metric::Manhattan, c32, d32).should be_close(VectorDistance.l1_distance(c32, d32), 1e-6)
      VectorDistance.distance(VectorDistance::Metric::Cosine, c32, d32).should be_close(VectorDistance.cosine_distance(c32, d32), 1e-12)
      VectorDistance.distance(VectorDistance::Metric::L2, c32, d32).should be_close(VectorDistance.l2_distance(c32, d32), 1e-12)
      VectorDistance.distance(VectorDistance::Metric::Cosine, Slice.new(c32.to_unsafe, 3), Slice.new(d64.to_unsafe, 3)).should be_close(VectorDistance.cosine_distance(c32, d32), 1e-12)
      VectorDistance.distance(VectorDistance::Metric::L2, Slice.new(c64.to_unsafe, 3), Slice.new(d32.to_unsafe, 3)).should be_close(VectorDistance.l2_distance(c32, d32), 1e-12)
    end

    it "handles identical, orthogonal, opposite, empty, and zero-norm vectors cleanly" do
      x = [1.0_f32, 0.0_f32, 0.0_f32]
      y = [0.0_f32, 1.0_f32, 0.0_f32]
      neg_x = [-1.0_f32, 0.0_f32, 0.0_f32]
      zero32 = [0.0_f32, 0.0_f32, 0.0_f32]
      zero64 = [0.0, 0.0, 0.0]
      zero_long = Array(Float32).new(32, 0.0_f32)
      unit_long = Array(Float32).new(32, 1.0_f32)
      empty32 = [] of Float32
      empty64 = [] of Float64

      VectorDistance.cosine_distance(x, x).should be_close(0.0, 1e-12)
      VectorDistance.cosine_distance(x, y).should be_close(1.0, 1e-12)
      VectorDistance.cosine_distance(x, neg_x).should be_close(2.0, 1e-12)
      VectorDistance.cosine_similarity(x, x).should be_close(1.0, 1e-12)
      VectorDistance.cosine_similarity(x, y).should be_close(0.0, 1e-12)
      VectorDistance.cosine_similarity(x, neg_x).should be_close(-1.0, 1e-12)

      # Zero-norm cosine (short & NEON-length >= 8)
      VectorDistance.cosine_distance(x, zero32).should eq(1.0)
      VectorDistance.cosine_distance(zero32, x).should eq(1.0)
      VectorDistance.cosine_distance(zero32, zero32).should eq(1.0)
      VectorDistance.cosine_distance(zero64, zero64).should eq(1.0)
      VectorDistance.cosine_distance(unit_long, zero_long).should eq(1.0)
      VectorDistance.cosine_distance(zero_long, zero_long).should eq(1.0)

      # Empty vectors
      VectorDistance.cosine_distance(empty32, empty32).should eq(1.0)
      VectorDistance.cosine_distance(empty64, empty64).should eq(1.0)
      VectorDistance.l2_distance(empty32, empty32).should eq(0.0)
      VectorDistance.l2_distance(empty64, empty64).should eq(0.0)
      VectorDistance.l1_distance(empty32, empty32).should eq(0.0)
      VectorDistance.dot_product(empty32, empty32).should eq(0.0)
      VectorDistance.hamming_distance(empty32, empty32).should eq(0.0)
      VectorDistance.chebyshev_distance(empty32, empty32).should eq(0.0)
      VectorDistance.chebyshev_distance_f32_ptr(empty32.to_unsafe, empty32.to_unsafe, 0).should eq(0.0_f32)
      VectorDistance.norm(empty32).should eq(0.0)
      VectorDistance.norm(empty64).should eq(0.0)
      VectorDistance.normalize(zero32).should eq([0.0_f32, 0.0_f32, 0.0_f32])
      VectorDistance.normalize(zero64).should eq([0.0_f32, 0.0_f32, 0.0_f32])
    end

    it "rejects NaN and Infinity in Float32 and Float64 vectors across unrolled and tail positions" do
      # Tail positions
      expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!([1.0_f32, Float32::NAN]) }
      expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!([1.0_f32, Float32::INFINITY]) }
      expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!([1.0_f32, -Float32::INFINITY]) }
      expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!([1.0, Float64::NAN]) }
      expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!([1.0, Float64::INFINITY]) }
      expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!([1.0, -Float64::INFINITY]) }

      # Every lane in 4x-unrolled body + tail (length 7)
      7.times do |bad_idx|
        v32 = Array(Float32).new(7, 1.0_f32)
        v32[bad_idx] = Float32::NAN
        expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!(v32) }

        v64 = Array(Float64).new(7, 1.0)
        v64[bad_idx] = Float64::INFINITY
        expect_raises(ArgumentError, /non-finite/) { VectorDistance.validate_finite!(v64) }
      end

      # Valid finite vectors pass
      VectorDistance.validate_finite!([0.0_f32, -1.5_f32, 2.5_f32, 3.0_f32, -4.0_f32])
      VectorDistance.validate_finite!([0.0, -1.5, 2.5, 3.0, -4.0])
    end

    it "raises ArgumentError on dimension mismatch across all distance metrics" do
      a32 = [1.0_f32, 2.0_f32]
      b32 = [1.0_f32]
      a64 = [1.0, 2.0]
      b64 = [1.0, 2.0, 3.0]

      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.cosine_distance(a32, b32) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.cosine_distance(a64, b64) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.cosine_distance(Slice.new(a32.to_unsafe, 2), Slice.new(b64.to_unsafe, 3)) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.dot_product(a32, b32) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.dot_product(a64, b64) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.l2_squared(a32, b32) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.l2_distance(a64, b64) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.l1_distance(a32, b32) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.hamming_distance(a32, b32) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.chebyshev_distance(a32, b32) }
      expect_raises(ArgumentError, /dimension mismatch/) { VectorDistance.distance(VectorDistance::Metric::L2, a32, b32) }
    end

    it "parses JSON/bracket vector strings and bytes and rejects invalid syntax" do
      VectorDistance.parse_vector_f64("[0.1, -2.5, 3e-2]").should eq([0.1, -2.5, 0.03])
      VectorDistance.parse_vector_f64("  [ 1.5 , -0.25 ] \n".to_slice).should eq([1.5, -0.25])
      VectorDistance.parse_vector_f32("  [ 1, 2.5, -3.0 ]  ").should eq([1.0_f32, 2.5_f32, -3.0_f32])
      VectorDistance.parse_vector_f32("[0.5, -1.25]".to_slice).should eq([0.5_f32, -1.25_f32])
      VectorDistance.parse_vector_f64("[]").should eq([] of Float64)
      VectorDistance.parse_vector_f64(" [  ] ").should eq([] of Float64)
      VectorDistance.parse_vector_f32("[]").should eq([] of Float32)

      expect_raises(ArgumentError) { VectorDistance.parse_vector_f64("0.1, 0.2") }
      expect_raises(ArgumentError) { VectorDistance.parse_vector_f64("[1.0, ]") }
      expect_raises(ArgumentError) { VectorDistance.parse_vector_f64("[1.0, , 2.0]") }
      expect_raises(ArgumentError) { VectorDistance.parse_vector_f64("[1.0, nope]") }
      expect_raises(ArgumentError) { VectorDistance.parse_vector_f32("[1.0") }
    end
  end
end
