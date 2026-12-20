require_relative 'rx7900xtx'

class Citri::Engine::MuseGlimmer15::RX7900XT < Citri::Engine::MuseGlimmer15::RX7900XTX
  def self.valid_options
    super.merge(
      '--prefill-batch N' => 'Prompt batch width: 128, 256, 384 or 512 (default 384 for 20 GiB RX 7900 XT)'
    )
  end

  def initialize(prefill_batch: 384, **kwargs)
    super(prefill_batch: prefill_batch, **kwargs)
  end
end
