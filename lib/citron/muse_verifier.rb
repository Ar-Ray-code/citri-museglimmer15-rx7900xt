require_relative 'muse_glimmer'

module Citron
  # Muse Glimmer target groups for DFlash2. Besides prompt batches, each group
  # records verification widths 2 to 8 as extra modes, numbered as Qwen4's
  # (and as CITRON_PROFILE_VERIFY_WIDTH selects them). The
  # residual stream entering each tapped layer is the drafter's feature.
  # Rows that fail verification leave K/V beyond the committed position,
  # which later rows overwrite: the sliding-window rings hold RING_SLACK
  # positions past the window for that.
  class MuseVerifierGraph < MuseGlimmer
    WIDTH_MODES = {2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4}.freeze
    attr_reader :tap

    def verification_times(ctx, width) = prompt_times(ctx, *@verify.fetch(width))

    def self.groups(model, capacity, taps:, batch:, candidates:, sampling:)
      count = model.metadata.fetch('muse-glimmer.block_count')
      graphs = (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity, batch: batch, taps: taps)
      end
      graphs << new(model, [], capacity, batch: 8, logits: true, greedy: false, candidates: candidates, sampling: sampling)
    end

    def initialize(model, layers, capacity, taps: [], **kwargs)
      @tap_layers = taps
      super(model, layers, capacity, **kwargs)
    end

    private

    def layer_input(h, layer)
      return unless @tap_layers.include?(layer)
      raise 'multiple feature taps in one group' if @tap
      @tap = h
    end

    def pinned_temporaries = super + [@tap].compact

    def relocate_extra_inputs(resolve)
      super
      @tap = resolve.call(@tap) if @tap
    end

    def extra_transfer_ranges = @tap ? [[@tap, @emb*@batch]] : []

    def record_aux_outputs(ctx, width)
      Compute.output(ctx, @tap*4, width*@emb*4) if @tap
    end

    def build_prompt_schedule
      widest = @batch
      super
      main = [@prompt_base, @prompt_params, @prompt_dispatches]
      @verify = {}
      WIDTH_MODES.each_key do |width|
        @batch = width
        super
        @verify[width] = [@prompt_base, @prompt_params, @prompt_dispatches]
      end
      @batch = widest
      @prompt_base, @prompt_params, @prompt_dispatches = main
    end

    def relocate_extra_schedules(resolve)
      super
      @verify.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @verify.each_value { |base, data, _| arena[base*4, data.bytesize] = data }
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      @verify.each do |width, (_, _, dispatches)|
        Compute.check(Compute.begin_extra(ctx, WIDTH_MODES.fetch(width)-2))
        record_prompt_rows(ctx, previous, width, dispatches)
        record_aux_outputs(ctx, width)
        Compute.output(ctx, @output*4, width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end
  end

  # The target side of DFlash2: prompt batches, scalar steps and verification,
  # and the feature rows of the last run.
  class MuseVerifier
    attr_reader :position, :device, :batch

    def self.open(model, capacity, taps:, batch:, candidates:, sampling:, gpu_index: nil)
      graphs = MuseVerifierGraph.groups(model, capacity, taps: taps, batch: batch, candidates: candidates, sampling: sampling)
      rows = Weights::MappedRows.new(model.path, model.tensors.fetch('token_embd.weight'))
      bind = lambda do |active, device|
        if active.size == graphs.size
          yield new(active, rows, model, candidates, sampling, batch, device)
        else
          graph = graphs.fetch(active.size)
          previous = [active.last[1], active.last[0].output] unless active.empty?
          graph.run(resident: true, previous: previous, gpu_index: gpu_index, readback: graph == graphs.last) do |ctx, arena, name|
            bind.call(active + [[graph, ctx, arena]], name)
          end
        end
      end
      bind.call([], nil)
    ensure
      rows&.close
    end

    def initialize(active, rows, model, candidates, sampling, batch, device)
      @active, @rows, @candidates, @batch, @device = active, rows, candidates, batch, device
      @width = model.metadata.fetch('muse-glimmer.embedding_length')
      @chain = active.map { |_, ctx, _| ctx }
      @taps = active.filter_map { |g, _, arena| [g, arena] if g.tap }
      raise 'expected five feature taps' unless @taps.size == 5
      @history = [] if sampling&.penalties?
      @position = 0
    end

    def penalty_history=(ids)
      @history = ids.last(Sampling::HISTORY) if @history
    end

    # Prompt batches of the full width, the last one padded by repeating
    # its last position, which writes no K/V. Yields each batch's position
    # and token count before the next batch replaces its features.
    def prefill(ids)
      ids.each_slice(@batch) do |slice|
        forward(slice, 1, false, pad: @batch)
        yield @position-slice.size, slice.size if block_given?
      end
    end

    # The feature rows of the last run, five taps per row.
    def features(first, count)
      layers = @taps.map { |g, arena| arena[(g.tap+first*@width)*4, count*@width*4] }
      bytes = @width*4
      count.times.map { |i| layers.map { |data| data.byteslice(i*bytes, bytes) }.join }.join
    end

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each { |g, ctx, _| g.verification_times(ctx, width).each { |name, ms| sums[name] += ms } }
      sums
    end

    def step(id) = forward([id], 0, true).first

    # Rows describe the distribution after each input (anchor first).
    def verify(ids)
      raise ArgumentError, 'verification widths are 1 to 8' unless ids.size.between?(1, 8)
      @pending = [@position, ids.dup]
      rows = forward(ids, ids.size == 1 ? 0 : MuseVerifierGraph::WIDTH_MODES.fetch(ids.size), true)
      @position = @pending.first
      rows
    end

    def commit(count)
      position, ids = @pending
      raise RangeError, 'invalid accepted prefix' unless count.between?(1, ids.size)
      @position = position + count
      @history = (@history + ids.first(count)).last(Sampling::HISTORY) if @history
      @pending = nil
    end

    private

    def forward(ids, mode, head, pad: ids.size)
      graph, _, arena = @active.first
      @rows.gather(ids) { |bytes| arena.pointer(graph.input*4, bytes) }
      positions = ((@position...@position+ids.size).to_a + [@position+ids.size-1]*(pad-ids.size)).pack('L<*')
      if pad > ids.size
        padding = (pad-ids.size)*@width*4
        arena[(graph.input+ids.size*@width)*4, padding] = "\0" * padding
      end
      @active.each do |g, _, a|
        next if !head && g == @active.last.first
        a[g.position*4, positions.bytesize] = positions
      end
      if head && @history
        g, _, a = @active.last
        history = g.write_penalty_history(a, @history, ids)
        @history = history unless @pending
      end
      Compute.check(Compute.run_chain(@chain, head ? @active.size : @active.size-1, mode))
      @position += ids.size
      return unless head
      g, _, a = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| a[g.output*4+i*bytes, bytes] }
    end
  end
end
