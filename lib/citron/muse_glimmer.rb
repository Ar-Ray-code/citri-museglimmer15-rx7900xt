require_relative 'graph'

module Citron
  # Single-sequence Muse Glimmer text decode: a dense trunk whose layers repeat
  # three sliding-window layers with rotary positions and one full-attention
  # layer without them. Every Q4_K matrix uses the compact tile layout.
  class MuseGlimmer < Graph
    TILES = %w[Q4_K Q5_K Q6_K Q8_0].to_h { |type| [type, [32 + GGUF::TYPES.index(type), :compact]] }.freeze
    # llama.cpp normalizes the attention and FFN outputs with this epsilon.
    POST_NORM_EPS = 1e-8
    LAYERS_PER_GROUP = 4
    # Sliding-window caches hold this many positions beyond the window, so
    # that rows written ahead (verification, prompt batches) overwrite none of
    # the positions an earlier row still sees.
    RING_SLACK = 512

    def self.groups(model, capacity, greedy: true)
      count = model.metadata.fetch('muse-glimmer.block_count')
      graphs = (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity)
      end
      graphs << new(model, [], capacity, logits: true, greedy: greedy)
    end

    def initialize(model, layers, *args, **kwargs)
      @last_layer = layers.to_a.last
      super
      mark_independent_projections
    end

    private

    # Consecutive projections of one quantized input into separate outputs
    # need no barrier between them.
    def mark_independent_projections
      @dispatches.each_cons(2) do |a, b|
        next unless [a, b].all? { |kernel, _, _| kernel >= KERNELS.size }
        pa, pb = a[2], b[2]
        next unless pa[0, 2] == pb[0, 2] && pa[2] != pb[2] && pa[6].zero? && pb[6].zero?
        a[3] = true
      end
    end

    def meta(key) = @model.metadata.fetch("muse-glimmer.#{key}")
    def input_width = @emb
    def extra_inputs = []
    def decode_shader = 'decode_muse'
    def attention_shader = 'muse_attention'
    def prepare_shader = 'prepare_muse'
    def tile_formats = TILES
    def variant_loader(shader) = shader == 'tile_matvec' ? :add_wave32_variant : super

    def weight_row_bytes(t, expand)
      raise "unsupported weight format #{t.type} in #{t.name}" if expand
      Weights.row_size(t)
    end

    def upload_extra_parameters(arena)
      arena[@ones*4, @emb*4] = [1.0].pack('e') * @emb if @ones
    end

    def normalizer(x) = (@normalizer ||= {}).fetch(x, 0)

    # Block sums of squares and the weighted, quantized input run in
    # parallel. The projections apply the common RMS factor afterwards.
    def prepared_norm(x, name, eps)
      blocks = @emb / 32
      weighted, qx, sums, inv = alloc(@emb), alloc(10 * blocks), alloc(blocks), alloc(1)
      record(2, blocks, x, 0, 0, weight(name + '.weight').first, weighted, qx, sums)
      record(0, 1, 12, sums, inv, blocks, @emb, bits(eps))
      @quantized[weighted] = qx
      (@normalizer ||= {})[weighted] = inv
      [weighted, inv]
    end

    # Add a normalized branch [weighted, inverse] to the residual stream
    # while preparing the next norm's input. Returns [residual, weighted].
    def add_and_norm(residual, branch, name)
      return [residual, prepared_norm(residual, name, rms_eps).first] unless branch
      blocks = @emb / 32
      h, weighted, qx, sums, inv = alloc(@emb), alloc(@emb), alloc(10 * blocks), alloc(blocks), alloc(1)
      record(2, blocks, residual, branch.first, h, weight(name + '.weight').first, weighted, qx, sums, 0, branch.last)
      record(0, 1, 12, sums, inv, blocks, @emb, @eps)
      @quantized[weighted] = qx
      (@normalizer ||= {})[weighted] = inv
      [h, weighted]
    end

    def add_normalized(residual, branch)
      weighted, inv = branch
      y = alloc(@emb)
      record(0, (@emb + 63) / 64, 10, residual, weighted, y, inv, @emb)
      y
    end

    # llama.cpp RMS-normalizes the token embeddings without a weight.
    def embedding_norm(x)
      @ones ||= reserve(@emb)
      out = alloc(@emb)
      record(0, 1, 0, x, @ones, out, @emb, @eps)
      out
    end

    def sliding?(layer) = meta('attention.sliding_window_pattern').fetch(layer) == 1

    # A layer leaves its normalized FFN branch pending, so that the next
    # layer's attention norm also adds it. The group's last layer adds it.
    def build_layer(x, layer)
      @layer = layer
      x = embedding_norm(x) if layer.zero?
      h, y = add_and_norm(x, @pending, 'attn_norm')
      h, y = add_and_norm(h, prepared_norm(attention(y), 'post_attention_norm', POST_NORM_EPS), 'ffn_norm')
      ffn = fused_projection(y, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      @pending = prepared_norm(matrix('ffn_down', ffn), 'post_ffw_norm', POST_NORM_EPS)
      return h unless layer == @last_layer
      @checkpoints[layer] = add_normalized(h, @pending)
    end

    # A full cache keeps every position for prompt-cache transfers. A
    # sliding-window cache is a ring of `ring` slots.
    def write_attention_cache(vec, blocks, ring)
      return super(vec, blocks, nil) if ring.zero?
      cache = reserve(ring * blocks * 9)
      record(0, blocks, 6, vec, cache, @position, blocks, ring)
      cache
    end

    def head_input(x) = prepared_norm(x, 'output_norm', rms_eps).first
    def rms_eps = meta('attention.layer_norm_rms_epsilon')

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      raise 'unsupported attention geometry' unless dim == 128 && meta('attention.value_length') == dim && heads % kvheads == 0 && (heads/kvheads) % 8 == 0
      q = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      gate = matrix('attn_gate', x)
      sliding = sliding?(@layer)
      window = sliding ? meta('attention.sliding_window') : 0
      ring = sliding ? [@capacity, window + RING_SLACK].min : 0
      rot = sliding ? meta('rope.dimension_count') : 0
      freq = sliding ? meta('rope.freq_base_swa') : meta('rope.freq_base')
      blocks = kvheads * dim / 32
      # Only the K cache write depends on another of these four ops.
      vc = write_attention_cache(v, blocks, ring)
      @dispatches.last[3] = true
      qrot, krot = [[q, heads, 'q'], [k, kvheads, 'k']].map do |vec, n, name|
        y = alloc(dim * n)
        record(0, n, 5, vec, weight("attn_#{name}_norm.weight").first, y, dim, dim, rot, @position, @eps, bits(freq))
        y
      end
      @dispatches[-2][3] = true
      kc = write_attention_cache(krot, blocks, ring)
      # Longer caches give each workgroup more 32-position chunks, which keeps
      # the merge short while about 96 tiles per group of eight query heads
      # stay busy.
      positions = sliding ? ring : @capacity
      chunks = ((positions + 31) / 32 / 96.0).ceil.clamp(1, 8)
      tiles = (positions + 32*chunks - 1) / (32*chunks)
      stride = heads * tiles * (dim + 2)
      # Layers run in order, so a group's layers share one workspace per size.
      partial = (@attention_workspaces ||= {})[stride] ||= attention_workspace(stride, 1)
      @strides[partial] = stride
      @partial_slots[partial] = 1
      out = alloc(dim * heads)
      record(1, [tiles, heads/8], qrot, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles, chunks, ring, window)
      record(0, heads * (dim/16), 13, partial, gate, out, dim, @position, tiles, 32*chunks)
      matrix('attn_output', out)
    end
  end
end
