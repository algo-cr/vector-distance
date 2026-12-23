require "json"
require "../src/vector-distance"

struct BenchResult
  include JSON::Serializable

  getter name : String
  getter dims : Int32
  getter iterations : Int32
  getter min_ms : Float64
  getter median_ms : Float64
  getter p95_ms : Float64
  getter ops_per_sec : Float64
  getter unit : String

  def initialize(
    @name : String,
    @dims : Int32,
    @iterations : Int32,
    @min_ms : Float64,
    @median_ms : Float64,
    @p95_ms : Float64,
    @ops_per_sec : Float64,
    @unit : String,
  )
  end
end

struct BenchReport
  include JSON::Serializable

  getter shard : String
  getter benchmarks : Array(BenchResult)

  def initialize(@shard : String, @benchmarks : Array(BenchResult))
  end
end

def run_bench(
  name : String,
  dims : Int32,
  ops_per_iter : Int64,
  unit : String = "ops/s",
  warmup : Int32 = 2,
  iterations : Int32 = 10,
  &
) : BenchResult
  warmup.times { yield }

  samples = Array(Float64).new(iterations)
  iterations.times do
    t0 = Time.instant
    yield
    samples << (Time.instant - t0).total_milliseconds
  end

  samples.sort!
  min_ms = samples.first
  median_ms = if samples.size.odd?
                samples[samples.size // 2]
              else
                (samples[samples.size // 2 - 1] + samples[samples.size // 2]) / 2.0
              end
  p95_idx = Math.min(samples.size - 1, ((samples.size - 1) * 0.95).ceil.to_i)
  p95_ms = samples[p95_idx]

  safe_median = median_ms > 0.0 ? median_ms : 1e-6
  ops_per_sec = ops_per_iter.to_f64 * (1000.0 / safe_median)

  BenchResult.new(
    name: name,
    dims: dims,
    iterations: iterations,
    min_ms: min_ms.round(3),
    median_ms: median_ms.round(3),
    p95_ms: p95_ms.round(3),
    ops_per_sec: ops_per_sec.round(1),
    unit: unit,
  )
end

def emit_report(report : BenchReport, json_mode : Bool) : Nil
  if json_mode
    puts report.to_json
  else
    puts "Benchmark Report: #{report.shard}"
    puts sprintf("%-32s %5s %5s %9s %9s %9s %15s %-8s",
      "Name", "Dims", "Iters", "Min(ms)", "Med(ms)", "P95(ms)", "Throughput", "Unit")
    puts "-" * 100
    report.benchmarks.each do |b|
      puts sprintf("%-32s %5d %5d %9.3f %9.3f %9.3f %15.1f %-8s",
        b.name, b.dims, b.iterations, b.min_ms, b.median_ms, b.p95_ms, b.ops_per_sec, b.unit)
    end
  end
end

def make_vectors(count : Int32, dims : Int32, seed : UInt64) : Array(Array(Float32))
  rng = Random::PCG32.new(seed)
  Array(Array(Float32)).new(count) do
    Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
  end
end

json_mode = ARGV.includes?("--json")
results = [] of BenchResult
sink = 0.0

[{128, 16, 200_000}, {768, 32, 50_000}].each do |dims, pq_m, base_ops|
  vectors = make_vectors(128, dims, seed: dims.to_u64 * 17_u64 + 42_u64)
  va = vectors[0]
  vb = vectors[1]
  sa = Slice.new(va.to_unsafe, dims)
  sb = Slice.new(vb.to_unsafe, dims)

  # Cosine distance (NEON FMA on aarch64)
  results << run_bench("cosine_#{dims}d", dims, base_ops.to_i64) do
    acc = 0.0
    base_ops.times { acc += VectorDistance.cosine_distance(sa, sb) }
    sink += acc
  end

  # Dot product
  results << run_bench("dot_#{dims}d", dims, base_ops.to_i64) do
    acc = 0.0
    base_ops.times { acc += VectorDistance.dot_product(sa, sb) }
    sink += acc
  end

  # L2 distance
  results << run_bench("l2_#{dims}d", dims, base_ops.to_i64) do
    acc = 0.0
    base_ops.times { acc += VectorDistance.l2_distance(sa, sb) }
    sink += acc
  end

  # L1 distance
  results << run_bench("l1_#{dims}d", dims, base_ops.to_i64) do
    acc = 0.0
    base_ops.times { acc += VectorDistance.l1_distance(sa, sb) }
    sink += acc
  end

  # Binary Hamming (popcount)
  bin_ops = base_ops * 10
  qa_bin = VectorDistance.quantize_binary(va)
  qb_bin = VectorDistance.quantize_binary(vb)
  s_qa_bin = Slice.new(qa_bin.to_unsafe, qa_bin.size)
  s_qb_bin = Slice.new(qb_bin.to_unsafe, qb_bin.size)
  results << run_bench("binary_hamming_#{dims}d", dims, bin_ops.to_i64) do
    acc = 0_i64
    bin_ops.times { acc += VectorDistance.binary_hamming_distance(s_qa_bin, s_qb_bin) }
    sink += acc.to_f64
  end

  # SQ8 asymmetric squared L2
  sq = VectorDistance::ScalarQuantizer.new
  sq.train(vectors)
  sq_code = sq.encode(vb)
  s_sq_code = Slice.new(sq_code.to_unsafe, sq_code.size)
  results << run_bench("sq8_asymmetric_l2_#{dims}d", dims, base_ops.to_i64) do
    acc = 0.0
    base_ops.times { acc += sq.asymmetric_l2_squared(sa, s_sq_code) }
    sink += acc
  end

  # PQ ADC lookup (precomputed table)
  pq = VectorDistance::ProductQuantizer.new(m: pq_m, ksub: 64, max_iters: 8, seed: 42_u64)
  pq.train(vectors)
  pq_code = pq.encode(vb)
  pq_table = pq.build_l2_table(va)
  pq_table_ptr = pq_table.to_unsafe
  pq_code_ptr = pq_code.to_unsafe
  adc_ops = base_ops * 10
  results << run_bench("pq_adc_m#{pq_m}_#{dims}d", dims, adc_ops.to_i64) do
    acc = 0.0
    adc_ops.times { acc += pq.adc_distance(pq_table_ptr, pq_code_ptr) }
    sink += acc
  end
end

raise "Unexpected sink" if sink.nan?
emit_report(BenchReport.new("vector-distance", results), json_mode)
