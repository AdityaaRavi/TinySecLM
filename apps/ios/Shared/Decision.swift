import CryptoKit
import Foundation
import UserNotifications

enum PhoneScanFailure: String, LocalizedError {
  case unavailable = "Model unavailable. Check the installed files."
  case tooLong = "This exceeds the model’s context. Select a shorter passage."
  case invalid = "No reliable result. Try a different model."
  case storage = "Shared storage unavailable. Check App Group signing."
  var errorDescription: String? { rawValue }
}

struct PhoneDecision {
  let flagged: Bool
  let version: String
}

protocol PhoneClassifierInterface {
  func predict(_ text: String) async throws -> PhoneDecision
}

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

enum PhoneAlerts {
  static let sampleMessage = "Your account will be suspended. Verify your password immediately."

  /// Run the same offline check for the filter extension and the synthetic preview.
  static func warning(for text: String?, sender: String?, demo: Bool = false)
    -> UNNotificationRequest?
  {
    guard let text, (try? WordClassifier().classify(text).flagged) == true else { return nil }
    return request(id: UUID(), sender: sender ?? "", demo: demo)
  }

  static let category = "REVIEW"
  static let correct = "CORRECT"
  static let falseAlarm = "FALSE_POSITIVE"

  static func request(id: UUID, sender: String? = nil, demo: Bool = false) -> UNNotificationRequest
  {
    let content = UNMutableNotificationContent()
    let digits = String((sender ?? "").filter(\.isNumber).suffix(4))
    content.title = demo ? "Sample warning" : "Possible phishing"
    content.body =
      digits.count == 4
      ? "Check the text from •••• \(digits) before acting." : "Check the message before acting."
    content.userInfo = [
      "suffix": digits, "sms": sender != nil, "demo": demo, "time": Date().timeIntervalSince1970,
    ]
    content.categoryIdentifier = category
    content.sound = .default
    return UNNotificationRequest(identifier: id.uuidString, content: content, trigger: nil)
  }
}
