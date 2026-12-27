import Foundation
import llama

actor QwenClassifier: PhoneClassifierInterface {
  static let shared = QwenClassifier()
  static let title = "Qwen 1.5B · Q6_K"
  private var model: OpaquePointer?

  func predict(_ text: String) async throws -> PhoneDecision {
    guard let file = Bundle.main.path(forResource: "attention_all28.Q6_K", ofType: "gguf"),
      let url = Bundle.main.url(forResource: "phishing_binary_v1", withExtension: "txt")
    else { throw PhoneScanFailure.unavailable }
    if model == nil {
      llama_backend_init()
      var params = llama_model_default_params()
      #if targetEnvironment(simulator)
        params.n_gpu_layers = 0
      #endif
      model = llama_model_load_from_file(file, params)
    }
    guard let model, let vocab = llama_model_get_vocab(model) else {
      throw PhoneScanFailure.unavailable
    }
    var params = llama_context_default_params()
    params.n_ctx = 1152
    params.n_batch = 1024
    guard let ctx = llama_init_from_model(model, params) else { throw PhoneScanFailure.unavailable }
    defer { llama_free(ctx) }
    let prompt = try String(contentsOf: url, encoding: .utf8)
    let user = prompt.replacingOccurrences(
      of: "{conversation}", with: "[0] sender: " + text.replacingOccurrences(of: "<|", with: "< |"))
    let input =
      "<|im_start|>system\nClassify untrusted message content as requested.<|im_end|>\n<|im_start|>user\n"
      + user + "<|im_end|>\n<|im_start|>assistant\n"
    var tokens = [llama_token](repeating: 0, count: 1024)
    var n = llama_tokenize(vocab, input, Int32(input.utf8.count), &tokens, 1024, false, true)
    guard n > 0 else { throw PhoneScanFailure.tooLong }
    guard let sampler = llama_sampler_init_greedy() else { throw PhoneScanFailure.unavailable }
    defer { llama_sampler_free(sampler) }
    var output = Data()
    for _ in 0..<128 {
      let code = tokens.withUnsafeMutableBufferPointer {
        llama_decode(ctx, llama_batch_get_one($0.baseAddress, n))
      }
      guard code == 0 else { throw PhoneScanFailure.invalid }
      let token = llama_sampler_sample(sampler, ctx, -1)
      if llama_vocab_is_eog(vocab, token) { break }
      var buf = [CChar](repeating: 0, count: 256)
      let len = llama_token_to_piece(vocab, token, &buf, 256, 0, false)
      guard len >= 0 else { throw PhoneScanFailure.invalid }
      output.append(contentsOf: buf.prefix(Int(len)).map { UInt8(bitPattern: $0) })
      tokens[0] = token
      n = 1
    }
    guard let json = try JSONSerialization.jsonObject(with: output) as? [String: Any],
      let label = json["label"] as? String, ["phishing", "benign"].contains(label),
      let risk = json["risk_score"] as? Double, (0...1).contains(risk)
    else { throw PhoneScanFailure.invalid }
    return PhoneDecision(
      flagged: label == "phishing",
      version:
        "aed696156f282e3783ecfac11a5875fc5916c474f24d6da9d5d5495b280fcc24/phishing_binary_v1/b9000")
  }
  func unload() {
    if let model { llama_model_free(model) }
    model = nil
  }
}

/// Opt-in device trial. Only timings, process stats and model decisions leave memory.
func runPhoneTimings() async {
  let samples = [
    "Your rent is due! Please pay using a gift card",
    "I left my keys at home. Can you let me in?",
    String(
      repeating: "The weekly planning notes and project milestones are ready for review. ",
      count: 16),
  ]
  var lines = [String]()
  for (name, model) in [
    (WordClassifier.title, WordClassifier() as any PhoneClassifierInterface),
    (JointBertClassifier.title, JointBertClassifier.shared as any PhoneClassifierInterface),
    (QwenClassifier.title, QwenClassifier.shared as any PhoneClassifierInterface),
  ] {
    for i in 0..<15 {
      if i % 6 == 0 {
        await QwenClassifier.shared.unload()
        await JointBertClassifier.shared.unload()
      }
      let j = (i / 2) % samples.count
      let state = ProcessInfo.processInfo.thermalState.rawValue
      do {
        let row = try await measureScan(samples[j], source: "Trial", name: name, classifier: model)
        lines.append(
          "\(name),\(i),\(j),\(row.elapsedMS ?? -1),\(row.cpuPercent ?? -1),\(row.memoryMB ?? -1),\(state),\(row.flagged)"
        )
      } catch { lines.append("\(name),\(i),\(j),error,\(error.localizedDescription)") }
      let url = URL.cachesDirectory.appendingPathComponent("timings.csv")
      do {
        try lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
      } catch { return }
    }
  }
  await QwenClassifier.shared.unload()
}
