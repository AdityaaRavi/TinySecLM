require 'xcodeproj'
Dir.chdir(__dir__)
p = Xcodeproj::Project.new('TinySecLM.xcodeproj')
p.build_configurations.each { |c| c.build_settings['TINYSEC_BUNDLE_ID'] = 'com.adityaaravi.TinySecLM' }
group = p.main_group
app = nil
%w[TinySecLM Share Filter Tests UITests].each do |name|
  main = name == 'TinySecLM'
  ui = name == 'UITests'
  tests = ui || name == 'Tests'
  dir = main ? 'App' : name
  t = p.new_target(main ? :application : ui ? :ui_test_bundle : tests ? :unit_test_bundle : :app_extension, name, :ios, '17.0')
  app = t if main
  paths = Dir["#{dir}/*.swift"]
  paths += name == 'Filter' ? ['Shared/Decision.swift', 'Shared/JointBert.swift'] : Dir['Shared/*.swift'] unless tests
  paths.each { |f| t.add_file_references([group.find_file_by_path(f) || group.new_file(f)]) }
  resources = tests ? [] : ['../../artifacts/ios-model/JointSmall.mlpackage', '../../artifacts/joint-v1/small/vocab.txt']
  if main
    resources << 'App/Assets.xcassets'
    resources << '../../artifacts/ios-model/fast.bin'
    resources << '../../artifacts/ios-model/Check with TinySecLM.shortcut'
    resources += Dir['../../artifacts/models/*Q6_K_v1/{*.gguf,LICENSE.base-model}'] + ['../../configs/prompts/phishing_binary_v1.txt']
    fw = group.new_file('../../artifacts/ios/build-apple/llama.xcframework')
    t.frameworks_build_phase.add_file_reference(fw)
    embed = t.new_copy_files_build_phase('Embed Frameworks')
    embed.symbol_dst_subfolder_spec = :frameworks
    embed.add_file_reference(fw).settings = {'ATTRIBUTES'=>%w[CodeSignOnCopy RemoveHeadersOnCopy]}
  elsif tests
    t.add_dependency(app)
  else
    app.add_dependency(t)
    embed = app.new_copy_files_build_phase('Embed ' + name)
    embed.symbol_dst_subfolder_spec = :plug_ins
    embed.add_file_reference(t.product_reference)
  end
  resources.each { |f| t.resources_build_phase.add_file_reference(group.find_file_by_path(f) || group.new_file(f)) }
  info = {'CFBundleDisplayName'=>'TinySecLM'}
  info.merge!({'UIFileSharingEnabled'=>true, 'LSSupportsOpeningDocumentsInPlace'=>true}) if main
  info['TinySecAppGroup']='group.$(TINYSEC_BUNDLE_ID)' if main || name == 'Share'
  unless main || tests
    ext = {'NSExtensionPrincipalClass'=>'$(PRODUCT_MODULE_NAME).'+name+'Controller'}
    if name == 'Share'
      ext['NSExtensionPointIdentifier']='com.apple.share-services'
      ext['NSExtensionAttributes']={'NSExtensionActivationRule'=>{'NSExtensionActivationSupportsText'=>true,'NSExtensionActivationSupportsWebURLWithMaxCount'=>1}}
    else
      ext['NSExtensionPointIdentifier']='com.apple.identitylookup.message-filter'
    end
    info['NSExtension']=ext
  end
  Xcodeproj::Plist.write_to_path(info,dir+'/Info.plist') unless tests
  t.build_configurations.each do |c|
    b=c.build_settings
    b['PRODUCT_BUNDLE_IDENTIFIER']='$(TINYSEC_BUNDLE_ID)'+(main ? '' : '.'+name)
    b['GENERATE_INFOPLIST_FILE']='YES'
    b['INFOPLIST_FILE']=dir+'/Info.plist' unless tests
    b['SWIFT_VERSION']='5.0'
    b['TARGETED_DEVICE_FAMILY']='1'
    b['MARKETING_VERSION']='0.1'
    b['CURRENT_PROJECT_VERSION']='1'
    b['CODE_SIGN_ENTITLEMENTS']='Shared/Group.entitlements' if main || name=='Share'
    b['LD_RUNPATH_SEARCH_PATHS']='$(inherited) @executable_path/Frameworks'
    if main
      b['ASSETCATALOG_COMPILER_APPICON_NAME']='AppIcon'
      b.delete('ASSETCATALOG_COMPILER_GLOBAL_ACCENT_COLOR_NAME')
      b['INFOPLIST_KEY_UILaunchScreen_Generation']='YES'
      b['INFOPLIST_KEY_UIApplicationSceneManifest_Generation']='YES'
      b['ENABLE_TESTABILITY']='YES' if c.name=='Debug'
    elsif ui
      b['TEST_TARGET_NAME']='TinySecLM'
      b['LD_RUNPATH_SEARCH_PATHS']='$(inherited) @loader_path/Frameworks @executable_path/Frameworks'
    elsif tests
      b['TEST_HOST']='$(BUILT_PRODUCTS_DIR)/TinySecLM.app/TinySecLM'
      b['BUNDLE_LOADER']='$(TEST_HOST)'
    else
      b['APPLICATION_EXTENSION_API_ONLY']='YES'
      b['SKIP_INSTALL']='YES'
    end
  end
end
p.save
s=Xcodeproj::XCScheme.new
s.configure_with_targets(app,p.targets[-2])
s.add_test_target(p.targets.last)
s.save_as(p.path,'TinySecLM',true)
