import CoreML
import Foundation

/// Local uncased WordPiece prototype for English messages.
struct PhoneWordPiece {
  let vocabulary: [String: Int]
  init(_ text: String) {
    vocabulary = Dictionary(
      uniqueKeysWithValues: text.split(separator: "\n").enumerated().map {
        (String($0.element), $0.offset)
      })
  }
  func encode(_ text: String) throws -> [Int] {
    var ids = [101]
    let normalized = text.lowercased().folding(options: .diacriticInsensitive, locale: nil)
    let spaced = normalized.replacingOccurrences(
      of: #"([\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E\p{P}\p{Han}])"#, with: " $1 ",
      options: .regularExpression)
    for word in spaced.split(whereSeparator: { $0.isWhitespace }) {
      var pieces = [Int]()
      var rest = word
      if rest.count > 100 {
        pieces = [100]
        rest = ""
      }
      while !rest.isEmpty {
        var end = rest.endIndex
        var found = false
        while end > rest.startIndex {
          let token = (pieces.isEmpty ? "" : "##") + String(rest[..<end])
          if let id = vocabulary[token] {
            pieces.append(id)
            rest = rest[end...]
            found = true
            break
          }
          end = rest.index(before: end)
        }
        if !found {
          pieces = [100]
          break
        }
      }
      ids += pieces
      if ids.count > 255 { throw PhoneScanFailure.tooLong }
    }
    ids.append(102)
    return ids
  }
}

actor JointBertClassifier: PhoneClassifierInterface {
  static let shared = JointBertClassifier()
  static let title = "BERT-Small"
  static let revision = "joint-v1/small/coreml-int8-v1"
  private var cached: (MLModel, PhoneWordPiece)?
  func unload() { cached = nil }

  func predict(_ text: String) async throws -> PhoneDecision {
    if cached == nil {
      guard let url = Bundle.main.url(forResource: "JointSmall", withExtension: "mlmodelc"),
        let vocab = Bundle.main.url(forResource: "vocab", withExtension: "txt")
      else { throw PhoneScanFailure.unavailable }
      // Avoid accelerator specialization and its large first-use memory spike.
      let config = MLModelConfiguration()
      config.computeUnits = .cpuOnly
      cached = (
        try MLModel(contentsOf: url, configuration: config),
        PhoneWordPiece(try String(contentsOf: vocab, encoding: .utf8))
      )
    }
    guard let (model, tokenizer) = cached else { throw PhoneScanFailure.unavailable }
    try Task.checkCancellation()
    let ids = try tokenizer.encode(text)
    guard ids.count > 2 else { throw PhoneScanFailure.invalid }
    let array = try MLMultiArray(shape: [1, 256], dataType: .int32)
    for i in 0..<256 { array[i] = NSNumber(value: i < ids.count ? ids[i] : 0) }
    let input = try MLDictionaryFeatureProvider(dictionary: ["ids": array])
    let prediction = try await model.prediction(from: input)
    guard let scores = prediction.featureValue(for: "scores")?.multiArrayValue,
      scores.count == 2, scores[0].doubleValue.isFinite, scores[1].doubleValue.isFinite
    else { throw PhoneScanFailure.invalid }
    return PhoneDecision(
      flagged: scores[1].doubleValue >= scores[0].doubleValue,
      version: Self.revision)
  }
}
