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

    def self.groups(model, capacity, greedy: true)
      count = model.metadata.fetch('muse-glimmer.block_count')
      graphs = (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity)
      end
      graphs << new(model, [], capacity, logits: true, greedy: greedy)
    end

    private

    def meta(key) = @model.metadata.fetch("muse-glimmer.#{key}")
    def input_width = @emb
    def extra_inputs = []
    def decode_shader = 'decode_muse'
    def tile_formats = TILES
    def variant_loader(shader) = shader == 'tile_matvec' ? :add_wave32_variant : super

    def weight_row_bytes(t, expand)
      raise "unsupported weight format #{t.type} in #{t.name}" if expand
      Weights.row_size(t)
    end

    def upload_extra_parameters(arena)
      arena[@ones*4, @emb*4] = [1.0].pack('e') * @emb if @ones
    end

    def scaled_norm(x, name, eps)
      out = alloc(@emb)
      record(0, 1, 0, x, weight(name + '.weight').first, out, @emb, bits(eps))
      out
    end

    # llama.cpp RMS-normalizes the token embeddings without a weight.
    def embedding_norm(x)
      @ones ||= reserve(@emb)
      out = alloc(@emb)
      record(0, 1, 0, x, @ones, out, @emb, @eps)
      out
    end

    def sliding?(layer) = meta('attention.sliding_window_pattern').fetch(layer) == 1

    def build_layer(x, layer)
      @layer = layer
      x = embedding_norm(x) if layer.zero?
      attn = scaled_norm(attention(scaled_norm(x, 'attn_norm', rms_eps)), 'post_attention_norm', POST_NORM_EPS)
      h = elementwise(4, x, attn, @emb)
      y = scaled_norm(h, 'ffn_norm', rms_eps)
      ffn = fused_projection(y, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      ffn = scaled_norm(matrix('ffn_down', ffn), 'post_ffw_norm', POST_NORM_EPS)
      @checkpoints[layer] = elementwise(4, h, ffn, @emb)
    end

    def head_input(x) = scaled_norm(x, 'output_norm', rms_eps)
    def rms_eps = meta('attention.layer_norm_rms_epsilon')

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      raise 'unsupported attention head width' unless dim <= 256 && dim % 32 == 0 && meta('attention.value_length') == dim
      q = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      gate = matrix('attn_gate', x)
      sliding = sliding?(@layer)
      # Within one window, sliding-window attention sees every position.
      raise ArgumentError, 'contexts beyond the sliding window are not supported yet' if sliding && @capacity > meta('attention.sliding_window')
      rot = sliding ? meta('rope.dimension_count') : 0
      freq = sliding ? meta('rope.freq_base_swa') : meta('rope.freq_base')
      qrot, krot = [[q, heads, 'q'], [k, kvheads, 'k']].map do |vec, n, name|
        y = alloc(dim * n)
        record(0, n, 5, vec, weight("attn_#{name}_norm.weight").first, y, dim, dim, rot, @position, @eps, bits(freq))
        y
      end
      blocks = kvheads * dim / 32
      kc, vc = [krot, v].map { |vec| write_attention_cache(vec, blocks, dim) }
      tiles = (@capacity + 15) / 16
      stride = heads * tiles * (dim + 2)
      partial = attention_workspace(stride, 1)
      @strides[partial] = stride
      @partial_slots[partial] = 1
      out = alloc(dim * heads)
      record(1, [tiles, heads], qrot, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles, 0)
      if tiles >= 64
        record(0, heads * (dim/16), 13, partial, gate, out, dim, @position, tiles)
      else
        record(0, heads, 7, partial, gate, out, dim, @position, tiles)
      end
      matrix('attn_output', out)
    end
  end
end
