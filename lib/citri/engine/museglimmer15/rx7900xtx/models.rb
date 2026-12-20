require_relative 'base'
require_relative 'core'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Models named by -m, fetched from Meta's repository on the Hugging Face
  # Hub into its cache, with the drafter and the vision projector it ships.
  module Models
    REPO = 'meta-models/Muse-Glimmer-1.5-30B-GGUF'
    PRESETS = {
      'meta:int4' => {model: 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', draft: 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
                      mmproj: 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'}
    }.freeze
    DEFAULT = 'meta:int4'

    module_function

    # Returns local paths for the target, the drafter and the projector.
    # draft and vision: nil takes the preset's, true requires it, false
    # turns it off; a draft or mmproj path is used as given.
    def resolve(model, draft, vision, mmproj)
      preset = PRESETS[model]
      unless preset
        raise ArgumentError, "model not found: #{model} (presets: #{PRESETS.keys.join(', ')})" unless File.file?(model)
        raise ArgumentError, '--enable-draft needs a preset model; give --draft FILE' if draft == true
        raise ArgumentError, '--enable-vision needs a preset model; give --mmproj FILE' if vision == true && !mmproj
        return [model, draft.is_a?(String) ? draft : nil, vision == false ? nil : mmproj]
      end
      target = Citri::HFCache.fetch(REPO, preset[:model])
      draft = Citri::HFCache.fetch(REPO, preset[:draft]) unless draft == false || draft.is_a?(String)
      mmproj ||= Citri::HFCache.fetch(REPO, preset[:mmproj]) unless vision == false
      [target, draft || nil, vision == false ? nil : mmproj]
    end
  end
end
