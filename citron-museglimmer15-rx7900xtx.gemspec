Gem::Specification.new do |s|
  s.name = 'citron-museglimmer15-rx7900xtx'
  s.version = '0.1.0'
  s.summary = 'Citron engine for Muse Glimmer 1.5 on the Radeon RX 7900 XTX (Vulkan, RDNA3)'
  s.authors = ['Kazuho Oku']
  s.license = 'MIT'
  s.required_ruby_version = '>= 3.2'
  s.files = Dir['lib/**/*.rb', 'ext/**/*', 'shaders/**/*', 'src/**/*', 'Rakefile', 'LICENSE', 'README.md']
  s.add_dependency 'citron', '~> 0.1'
end
