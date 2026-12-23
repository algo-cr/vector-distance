require "./spec_helper"

describe VectorDistance do
  describe "binary quantization" do
    it "performs 1-bit binary quantization and popcount Hamming / angular cosine distance" do
      a = [1.0_f32, -2.0_f32, 0.5_f32, -0.1_f32, 0.0_f32]
      b = [0.2_f32, -0.5_f32, -0.1_f32, -3.0_f32, 2.0_f32]
      qa = VectorDistance.quantize_binary(a)
      qb = VectorDistance.quantize_binary(b)

      qa.size.should eq(1)
      # Signs (>= 0): a=[1,0,1,0,1], b=[1,0,0,0,1] -> differ at index 2 only
      VectorDistance.binary_hamming_distance(qa, qb).should eq(1)
      VectorDistance.binary_hamming_distance(qa, qa).should eq(0)

      # Custom threshold
      qc = VectorDistance.quantize_binary(a, threshold: 0.75_f32)
      qc[0].should eq(1_u64) # only index 0 (1.0 >= 0.75)

      # Empty vector
      VectorDistance.quantize_binary([] of Float32).should eq([] of UInt64)
      VectorDistance.binary_hamming_distance([] of UInt64, [] of UInt64).should eq(0)

      # Goemans-Williamson angular identity
      VectorDistance.binary_cosine_distance(0, 128).should be_close(0.0, 1e-12)
      VectorDistance.binary_cosine_distance(64, 128).should be_close(1.0, 1e-12)
      VectorDistance.binary_cosine_distance(128, 128).should be_close(2.0, 1e-12)
      VectorDistance.binary_cosine_distance(0, 0).should eq(1.0)

      # Multi-word (> 64 dims) binary quantization across 3 words (130 dims)
      v1 = Array(Float32).new(130) { |i| i.even? ? 1.0_f32 : -1.0_f32 }
      v2 = Array(Float32).new(130) { |i| i.even? ? -1.0_f32 : 1.0_f32 }
      bv1 = VectorDistance.quantize_binary(v1)
      bv2 = VectorDistance.quantize_binary(v2)
      bv1.size.should eq(3)
      VectorDistance.binary_hamming_distance(bv1, bv2).should eq(130)
      VectorDistance.binary_cosine_distance(130, 130).should be_close(2.0, 1e-12)

      expect_raises(ArgumentError, /dimension mismatch/) do
        VectorDistance.binary_hamming_distance([0_u64], [0_u64, 1_u64])
      end
      expect_raises(ArgumentError, /non-finite/) do
        VectorDistance.quantize_binary([1.0_f32, Float32::NAN])
      end
      expect_raises(ArgumentError, /non-finite/) do
        VectorDistance.quantize_binary([1.0_f32, Float32::INFINITY])
      end
    end
  end

  describe VectorDistance::ScalarQuantizer do
    it "satisfies tight per-dimension SQ8 reconstruction bounds and accurate asymmetric distances" do
      vectors = make_clustered_vectors(200, 32, clusters: 5, seed: 42_u64)
      sq = VectorDistance::ScalarQuantizer.new
      sq.trained?.should be_false

      expect_raises(VectorDistance::Error) { sq.encode(vectors[0]) }
      expect_raises(VectorDistance::Error) { sq.decode(Array(Int8).new(32, 0_i8)) }
      expect_raises(VectorDistance::Error) { sq.asymmetric_l2_squared(vectors[0], Array(Int8).new(32, 0_i8)) }
      expect_raises(VectorDistance::Error) { sq.asymmetric_dot_product(vectors[0], Array(Int8).new(32, 0_i8)) }

      sq.train(vectors)
      sq.trained?.should be_true
      sq.dimension.should eq(32)

      # Verify theoretical SQ8 reconstruction bound: |x[d] - x_hat[d]| <= scale[d] / 2 + eps
      vectors.each do |vec|
        code = sq.encode(vec)
        code.size.should eq(32)
        decoded = sq.decode(code)
        32.times do |d|
          max_err = sq.scales[d].to_f64 * 0.5 + 1e-5
          (vec[d].to_f64 - decoded[d].to_f64).abs.should be <= max_err
        end
      end

      code0 = sq.encode(vectors[0])
      decoded0 = sq.decode(code0)
      VectorDistance.l2_distance(vectors[0], decoded0).should be < 0.05

      q = vectors[1]
      # Asymmetric distance matches exact distance to decoded vector
      sq.asymmetric_l2_squared(q, code0).should be_close(VectorDistance.l2_squared(q, decoded0), 1e-5)
      sq.asymmetric_dot_product(q, code0).should be_close(VectorDistance.dot_product(q, decoded0), 1e-5)

      # And closely approximates true full-precision distance
      sq.asymmetric_l2_squared(q, code0).should be_close(VectorDistance.l2_squared(q, vectors[0]), 0.3)
      sq.asymmetric_dot_product(q, code0).should be_close(VectorDistance.dot_product(q, vectors[0]), 0.3)
    end

    it "handles constant-value dimensions and rejects invalid inputs" do
      sq = VectorDistance::ScalarQuantizer.new
      expect_raises(ArgumentError) { sq.train([] of Array(Float32)) }
      expect_raises(ArgumentError) { sq.train([[] of Float32]) }
      expect_raises(ArgumentError, /dimension mismatch/) { sq.train([[1.0_f32, 2.0_f32], [1.0_f32]]) }
      expect_raises(ArgumentError, /non-finite/) { sq.train([[1.0_f32, Float32::NAN]]) }

      # Dimension 1 is constant (span == 0)
      sq.train([[0.0_f32, 5.0_f32], [10.0_f32, 5.0_f32]])
      sq.scales[1].should eq(0.0_f32)
      sq.inv_scales[1].should eq(0.0_f32)
      decoded = sq.decode(sq.encode([5.0_f32, 5.0_f32]))
      decoded[0].should be_close(5.0_f32, 0.05_f32)
      decoded[1].should eq(5.0_f32)

      expect_raises(ArgumentError, /dimension mismatch/) { sq.encode([1.0_f32]) }
      expect_raises(ArgumentError, /non-finite/) { sq.encode([1.0_f32, Float32::INFINITY]) }
      expect_raises(ArgumentError, /dimension mismatch/) { sq.decode([0_i8]) }
      expect_raises(ArgumentError, /dimension mismatch/) { sq.asymmetric_l2_squared([1.0_f32], [0_i8, 0_i8]) }
      expect_raises(ArgumentError, /dimension mismatch/) { sq.asymmetric_dot_product([1.0_f32, 2.0_f32], [0_i8]) }
    end

    it "computes exact dot_f32_i8, dot_i16_i8, and dot_i8_i8 pointer kernels across lengths 1..131" do
      rng = Random::PCG32.new(31415_u64)
      [1, 3, 15, 16, 17, 31, 32, 33, 64, 128, 131].each do |len|
        qf = Array(Float32).new(len) { (rng.next_float * 2.0 - 1.0).to_f32 }
        q16 = Array(Int16).new(len) { (rng.rand(-2000..2000)).to_i16 }
        q8 = Array(Int8).new(len) { (rng.rand(-127..127)).to_i8 }
        c0 = Array(Int8).new(len) { (rng.rand(-128..127)).to_i8 }
        c1 = Array(Int8).new(len) { (rng.rand(-128..127)).to_i8 }
        c2 = Array(Int8).new(len) { (rng.rand(-128..127)).to_i8 }
        c3 = Array(Int8).new(len) { (rng.rand(-128..127)).to_i8 }

        ref_f = (0...len).sum { |i| qf[i].to_f64 * c0[i].to_f64 }
        VectorDistance::ScalarQuantizer.dot_f32_i8_ptr(qf.to_unsafe, c0.to_unsafe, len).to_f64.should be_close(ref_f, 1e-2)

        ref16_0 = (0...len).sum { |i| q16[i].to_i32 * c0[i].to_i32 }
        ref16_1 = (0...len).sum { |i| q16[i].to_i32 * c1[i].to_i32 }
        ref16_2 = (0...len).sum { |i| q16[i].to_i32 * c2[i].to_i32 }
        ref16_3 = (0...len).sum { |i| q16[i].to_i32 * c3[i].to_i32 }
        VectorDistance::ScalarQuantizer.dot_i16_i8_ptr(q16.to_unsafe, c0.to_unsafe, len).should eq(ref16_0)
        r0, r1, r2, r3 = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr_x4(
          q16.to_unsafe, c0.to_unsafe, c1.to_unsafe, c2.to_unsafe, c3.to_unsafe, len
        )
        {r0, r1, r2, r3}.should eq({ref16_0, ref16_1, ref16_2, ref16_3})

        ref8_0 = (0...len).sum { |i| q8[i].to_i32 * c0[i].to_i32 }
        ref8_1 = (0...len).sum { |i| q8[i].to_i32 * c1[i].to_i32 }
        ref8_2 = (0...len).sum { |i| q8[i].to_i32 * c2[i].to_i32 }
        ref8_3 = (0...len).sum { |i| q8[i].to_i32 * c3[i].to_i32 }
        VectorDistance::ScalarQuantizer.dot_i8_i8_ptr(q8.to_unsafe, c0.to_unsafe, len).should eq(ref8_0)
        s0, s1, s2, s3 = VectorDistance::ScalarQuantizer.dot_i8_i8_ptr_x4(
          q8.to_unsafe, c0.to_unsafe, c1.to_unsafe, c2.to_unsafe, c3.to_unsafe, len
        )
        {s0, s1, s2, s3}.should eq({ref8_0, ref8_1, ref8_2, ref8_3})
      end
    end
  end

  describe VectorDistance::ProductQuantizer do
    it "trains with k-means++, encodes/decodes, and computes exact ADC tables (L2, Dot, L1)" do
      vectors = make_clustered_vectors(300, 32, clusters: 8, seed: 77_u64)
      pq = VectorDistance::ProductQuantizer.new(m: 8, ksub: 32, max_iters: 15, seed: 42_u64)
      pq.trained?.should be_false

      expect_raises(VectorDistance::Error) { pq.encode(vectors[0]) }
      expect_raises(VectorDistance::Error) { pq.decode(Bytes.new(8)) }
      expect_raises(VectorDistance::Error) { pq.build_l2_table(vectors[0]) }
      expect_raises(VectorDistance::Error) { pq.build_dot_table(vectors[0]) }
      expect_raises(VectorDistance::Error) { pq.build_l1_table(vectors[0]) }

      pq.train(vectors)
      pq.trained?.should be_true
      pq.dimension.should eq(32)
      pq.sub_dim.should eq(4)
      pq.actual_ksub.should eq(32)

      code = pq.encode(vectors[0])
      code.size.should eq(8)
      decoded = pq.decode(code)
      decoded.size.should eq(32)

      q = vectors[1]

      # ADC table sums must exactly equal the corresponding distance between query and decoded vector
      l2_table = pq.build_l2_table(q)
      l2_table.size.should eq(8 * 32)
      pq.adc_distance(l2_table, code).should be_close(VectorDistance.l2_squared(q, decoded), 1e-4)

      codes4 = [pq.encode(vectors[0]), pq.encode(vectors[1]), pq.encode(vectors[2]), pq.encode(vectors[3])]
      a0, a1, a2, a3 = pq.adc_distance_f32_x4(
        l2_table.to_unsafe, codes4[0].to_unsafe, codes4[1].to_unsafe, codes4[2].to_unsafe, codes4[3].to_unsafe
      )
      a0.to_f64.should be_close(pq.adc_distance(l2_table, codes4[0]), 1e-4)
      a1.to_f64.should be_close(pq.adc_distance(l2_table, codes4[1]), 1e-4)
      a2.to_f64.should be_close(pq.adc_distance(l2_table, codes4[2]), 1e-4)
      a3.to_f64.should be_close(pq.adc_distance(l2_table, codes4[3]), 1e-4)

      dot_table = pq.build_dot_table(q)
      pq.adc_distance(dot_table, code).should be_close(VectorDistance.dot_product(q, decoded), 1e-4)

      l1_table = pq.build_l1_table(q)
      pq.adc_distance(l1_table, code).should be_close(VectorDistance.l1_distance(q, decoded), 1e-4)

      # Verify ADC preserves nearest-neighbor ranking on clustered data
      codes = vectors.map { |v| pq.encode(v) }
      true_best_idx = (0...vectors.size).min_by { |i| VectorDistance.l2_squared(q, vectors[i]) }
      adc_ranked = (0...vectors.size).to_a.sort_by { |i| pq.adc_distance(l2_table, codes[i]) }
      # True nearest neighbor (which is q itself at index 1) should be within the top 5 ADC hits
      adc_ranked.first(5).should contain(true_best_idx)
    end

    it "supports train_contiguous, clamps actual_ksub when n < ksub, and validates arguments" do
      expect_raises(ArgumentError) { VectorDistance::ProductQuantizer.new(m: 0) }
      expect_raises(ArgumentError) { VectorDistance::ProductQuantizer.new(ksub: 0) }
      expect_raises(ArgumentError) { VectorDistance::ProductQuantizer.new(ksub: 257) }
      expect_raises(ArgumentError) { VectorDistance::ProductQuantizer.new(max_iters: 0) }

      vectors = make_clustered_vectors(10, 16, clusters: 3, seed: 9_u64)
      expect_raises(ArgumentError, /evenly divisible/) do
        VectorDistance::ProductQuantizer.new(m: 5).train(vectors)
      end
      expect_raises(ArgumentError) { VectorDistance::ProductQuantizer.new(m: 4).train([] of Array(Float32)) }
      expect_raises(ArgumentError, /non-finite/) do
        bad = vectors.dup
        bad[0] = Array(Float32).new(16, Float32::NAN)
        VectorDistance::ProductQuantizer.new(m: 4).train(bad)
      end

      # n=10 < ksub=64 -> actual_ksub clamped to 10
      pq = VectorDistance::ProductQuantizer.new(m: 4, ksub: 64, max_iters: 10, seed: 11_u64)
      pq.train(vectors)
      pq.actual_ksub.should eq(10)

      # With ksub == n, each training vector should be reconstructed with very small error
      total_err = vectors.sum do |v|
        VectorDistance.l2_distance(v, pq.decode(pq.encode(v)))
      end
      (total_err / vectors.size).should be < 0.05

      expect_raises(ArgumentError, /dimension mismatch/) { pq.encode([1.0_f32]) }
      expect_raises(ArgumentError, /code length mismatch/) { pq.decode(Bytes.new(3)) }
      expect_raises(ArgumentError, /code length mismatch/) { pq.adc_distance(pq.build_l2_table(vectors[0]), Bytes.new(2)) }
    end
  end
end
