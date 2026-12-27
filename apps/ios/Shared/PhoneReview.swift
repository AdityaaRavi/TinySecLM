import Foundation
import UserNotifications

struct PhoneReview: Codable, Identifiable {
  var id = UUID()
  var date = Date()
  var source: String
  var text: String?
  var model: String
  var revision: String
  var flagged: Bool
  var phishing: Bool?
  var elapsedMS: Double?
  var memoryMB: Double?
  var cpuPercent: Double?
  var readyForExport: Bool {
    guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      ["Check", "Recheck", "Share"].contains(source)
    else { return false }
    return phishing != nil
  }

  var outcome: String? {
    guard let phishing else { return nil }
    return flagged
      ? (phishing ? "True positive" : "False positive")
      : (phishing ? "False negative" : "True negative")
  }
  static func from(_ request: UNNotificationRequest) -> Self? {
    let info = request.content.userInfo
    guard request.content.categoryIdentifier == PhoneAlerts.category,
      let id = UUID(uuidString: request.identifier),
      info["sms"] as? Bool == true || info["demo"] as? Bool == true,
      let time = info["time"] as? Double
    else { return nil }
    let suffix = info["suffix"] as? String ?? ""
    let source =
      info["demo"] as? Bool == true ? "Sample" : (suffix.isEmpty ? "SMS" : "SMS •••• " + suffix)
    return Self(
      id: id, date: Date(timeIntervalSince1970: time), source: source,
      // Earlier builds did not include classifier metadata in the alert.
      model: info["model"] as? String ?? "Quick · Word model",
      revision: info["revision"] as? String ?? "legacy-unknown", flagged: true)
  }
}
