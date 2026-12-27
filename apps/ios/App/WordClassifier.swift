import CryptoKit
import Foundation

/// Research baseline for manual comparisons only.
struct WordClassifier: PhoneClassifierInterface {
  static let title = "Quick · Word model"
  static let weights: Data? = Bundle.main.url(forResource: "fast", withExtension: "bin").flatMap {
    try? Data(contentsOf: $0)
  }
  static let version =
    weights.map { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() } ?? ""

  func classify(_ text: String) throws -> PhoneDecision {
    guard let data = Self.weights, data.count == 65537 * 4 else {
      throw PhoneScanFailure.unavailable
    }
    var features = Set<UInt16>()
    var hash: UInt16?
    for byte in text.utf8 {
      let b = (65...90).contains(byte) ? byte + 32 : byte
      if (97...122).contains(b) || (48...57).contains(b) {
        hash = (hash ?? 0) &* 31 &+ UInt16(b)
      } else if let h = hash {
        features.insert(h)
        hash = nil
      }
    }
    if let hash { features.insert(hash) }
    guard !features.isEmpty else { throw PhoneScanFailure.invalid }
    let score = data.withUnsafeBytes { raw -> Double in
      let w = raw.bindMemory(to: Float.self)
      return features.reduce(Double(w[65536])) { $0 + Double(w[Int($1)]) }
    }
    return PhoneDecision(flagged: score >= 0, version: Self.version)
  }
  func predict(_ text: String) async throws -> PhoneDecision { try classify(text) }
}
