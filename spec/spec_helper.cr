require "spec"
require "../src/vector-distance"

def make_clustered_vectors(
  count : Int32,
  dims : Int32,
  clusters : Int32,
  seed : UInt64,
) : Array(Array(Float32))
  rng = Random::PCG32.new(seed)
  centers = Array(Array(Float32)).new(clusters) do
    Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
  end

  Array(Array(Float32)).new(count) do |i|
    if i < (count * 4) // 5
      center = centers[i % clusters]
      Array(Float32).new(dims) do |d|
        (center[d].to_f64 + (rng.next_float - 0.5) * 0.35).to_f32
      end
    else
      Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
    end
  end
end

# Pure scalar Float64 reference cosine distance for verifying NEON / unrolled parity.
def scalar_reference_cosine_distance(a : Slice(Float32), b : Slice(Float32)) : Float64
  return 1.0 if a.empty?
  dot = 0.0
  na = 0.0
  nb = 0.0
  a.size.times do |i|
    av = a[i].to_f64
    bv = b[i].to_f64
    dot += av * bv
    na += av * av
    nb += bv * bv
  end
  denom = Math.sqrt(na * nb)
  return 1.0 if denom == 0.0
  1.0 - (dot / denom).clamp(-1.0, 1.0)
end
