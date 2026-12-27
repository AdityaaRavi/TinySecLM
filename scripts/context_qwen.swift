// Run the phone's Q6_K GGUF on line-delimited JSON prompts using the macOS slice.
import Foundation
import llama

@main struct ContextQwenRunner {
  static func main() throws {
    llama_backend_init()
    defer { llama_backend_free() }
    guard
      let model = llama_model_load_from_file(
        CommandLine.arguments[1], llama_model_default_params()),
      let vocab = llama_model_get_vocab(model)
    else { fatalError("Model unavailable") }
    defer { llama_model_free(model) }
    var params = llama_context_default_params()
    params.n_ctx = 1152
    params.n_batch = 1024
    guard let context = llama_init_from_model(model, params) else {
      fatalError("Cannot create context")
    }
    defer { llama_free(context) }
    while let line = readLine() {
      let prompt = try JSONDecoder().decode(String.self, from: Data(line.utf8))
      llama_memory_clear(llama_get_memory(context), true)
      var tokens = [llama_token](repeating: 0, count: 1024)
      var n = llama_tokenize(vocab, prompt, Int32(prompt.utf8.count), &tokens, 1024, false, true)
      precondition(n > 0)
      let sampler = llama_sampler_init_greedy()!
      defer { llama_sampler_free(sampler) }
      var output = Data()
      let start = ProcessInfo.processInfo.systemUptime
      for _ in 0..<128 {
        let code = tokens.withUnsafeMutableBufferPointer {
          llama_decode(context, llama_batch_get_one($0.baseAddress, n))
        }
        precondition(code == 0)
        let token = llama_sampler_sample(sampler, context, -1)
        if llama_vocab_is_eog(vocab, token) { break }
        var buf = [CChar](repeating: 0, count: 512)
        let len = llama_token_to_piece(vocab, token, &buf, 512, 0, false)
        precondition(len >= 0)
        output.append(contentsOf: buf.prefix(Int(len)).map { UInt8(bitPattern: $0) })
        tokens[0] = token
        n = 1
      }
      let data = try JSONSerialization.data(withJSONObject: [
        "raw": String(decoding: output, as: UTF8.self),
        "ms": (ProcessInfo.processInfo.systemUptime - start) * 1000,
      ])
      print(String(decoding: data, as: UTF8.self))
      fflush(stdout)
    }
  }
}
