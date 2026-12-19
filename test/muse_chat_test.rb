require 'minitest/autorun'
require 'minitest/mock'
require 'stringio'
require_relative '../lib/citron/server'

class MuseChatTest < Minitest::Test
  WEATHER = {'type'=>'function', 'function'=>{'name'=>'get_weather', 'description'=>'Weather now',
             'parameters'=>{'type'=>'object', 'properties'=>{'city'=>{'type'=>'string'}, 'days'=>{'type'=>'integer'}}, 'required'=>['city']}}}.freeze

  def unmarked(text) = text.b.delete(Citron::Chat::OPEN).delete(Citron::Chat::CLOSE).force_encoding('UTF-8')

  # test/fixtures/muse_chat_tools.txt is the GGUF chat template's rendering
  # (jinja2, add_generation_prompt, tojson as json.dumps) with @DATE@ for
  # the current date.
  def test_prompt_matches_the_template
    call = {'id'=>'c1', 'type'=>'function',
            'function'=>{'name'=>'get_weather', 'arguments'=>'{"city":"Paris","days":2,"opts":{"a":[1,true,null]}}'}}
    messages = [{'role'=>'system', 'content'=>'Be terse.'},
                {'role'=>'user', 'content'=>'Weather in <|Paris|>?'},
                {'role'=>'assistant', 'reasoning_content'=>'Call it.', 'content'=>'Checking.', 'tool_calls'=>[call]},
                {'role'=>'tool', 'tool_call_id'=>'c1', 'content'=>'rain'},
                {'role'=>'assistant', 'content'=>'Rain.'},
                {'role'=>'user', 'content'=>'Thanks'}]
    expected = File.read(File.expand_path('fixtures/muse_chat_tools.txt', __dir__)).sub('@DATE@', Time.now.strftime('%Y-%m-%d'))
    assert_equal expected, unmarked(Citron::MuseChat.new(messages, [WEATHER], 'auto', reasoning: 'low').prompt)
  end

  def test_reasoning_effort_in_instructions_becomes_strength
    prompt = unmarked(Citron::MuseChat.new([{'role'=>'system', 'content'=>'Reasoning effort: 3.'}, {'role'=>'user', 'content'=>'Hi'}],
                                           [], 'auto', reasoning: 'high').prompt)
    assert_includes prompt, "\n\nReasoning strength: 3.\n\n"
    refute_includes prompt, 'Reasoning strength: 256.'
    assert_raises(ArgumentError) { Citron::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], [], 'auto', reasoning: 'off') }
  end

  # An image part becomes the image's embeddings between <|image_start|> and
  # <|image_end|> (llama.cpp's mtmd); the server expands the <|patch|>.
  def test_image_parts_mark_their_images
    url = 'data:image/png;base64,' + ['PNG'].pack('m0')
    chat = Citron::MuseChat.new([{'role'=>'user', 'content'=>[{'type'=>'text', 'text'=>'See <|patch|>'},
                                                             {'type'=>'image_url', 'image_url'=>{'url'=>url}}]}], [], 'auto', reasoning: 'low')
    assert unmarked(chat.prompt).end_with?('<|start|>user<|message|>See < |patch|><|image_start|><|patch|><|image_end|><|eot|><|start|>assistant')
    assert_equal ['PNG'], chat.images
  end

  def test_parse_call
    chat = Citron::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], [WEATHER], 'auto', reasoning: 'low')
    call = chat.parse_call(%(<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">New & York</atem:parameter>\n) +
                           %(<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>))
    assert_equal 'get_weather', call.dig(:function, :name)
    assert_equal({'city'=>'New & York', 'days'=>3}, JSON.parse(call.dig(:function, :arguments)))
    assert_nil chat.parse_call(%(<atem:function_calls>\n<atem:invoke name="other">\n</atem:invoke>\n</atem:function_calls>))
    assert_nil chat.parse_call('not a call')
  end

  # The server maps a Muse turn's messages to reasoning, content and calls.
  START, BODY, ENDING = 900, 901, 902
  PIECES = {START=>'<|start|>', BODY=>'<|message|>', ENDING=>'<|eom|>'}.freeze

  def reply(tokens, pieces, tools: [])
    server = Citron::Server.allocate
    {capacity: 4096, name: 'muse', reasoning: 'low', seed: 1, sampling_options: {}, slot: Mutex.new, specials: [], muse: true,
     message_start: START, message_body: BODY, message_end: ENDING, draft: nil}.each { |k, v| server.instance_variable_set(:"@#{k}", v) }
    model = Struct.new(:metadata).new({'general.sampling.temp'=>1.0})
    server.instance_variable_set(:@model, model)
    cache = Struct.new(:cached_tokens).new(0)
    generate = lambda do |ids, limit, timings:, **, &emit|
      timings.start_prompt(ids.size, 0)
      timings.finish_prompt
      tokens.each(&emit)
    end
    cache.define_singleton_method(:generate, generate)
    server.instance_variable_set(:@cache, cache)
    res = ServerTestResponse.new(200)
    req = ServerTestRequest.new('/v1/chat/completions', 'POST', JSON.generate(messages: [{role: 'user', content: 'Hi'}], tools: tools))
    Citron::Vocab.stub(:tokens, [11, 12]) do
      Citron::Vocab.stub(:piece, ->(_, i) { PIECES[i] || pieces.fetch(i) }) { server.handle(req, res) }
    end
    JSON.parse(res.body).dig('choices', 0)
  end

  ServerTestRequest = Struct.new(:path, :request_method, :body) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
  end
  ServerTestResponse = Struct.new(:status, :body, :chunked) do
    def []=(_key, _value); end
  end

  def test_messages_become_reasoning_content_and_calls
    pieces = [' to=self', 'think', 'assistant to=commentary', 'Checking.', 'assistant to=get_weather',
              %(<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>)]
    choice = reply([0, BODY, 1, ENDING, START, 2, BODY, 3, ENDING, START, 4, BODY, 5], pieces, tools: [WEATHER])
    message = choice['message']
    assert_equal ['think', 'Checking.'], message.values_at('reasoning_content', 'content')
    assert_equal({'city'=>'Paris'}, JSON.parse(message.dig('tool_calls', 0, 'function', 'arguments')))
    assert_equal 'tool_calls', choice['finish_reason']
    choice = reply([0, BODY, 1, ENDING, START, 2, BODY, 3], [' to=self', 'think', 'assistant to=user', 'Done.'])
    assert_equal ['think', 'Done.', 'stop'], [*choice['message'].values_at('reasoning_content', 'content'), choice['finish_reason']]
  end
end
