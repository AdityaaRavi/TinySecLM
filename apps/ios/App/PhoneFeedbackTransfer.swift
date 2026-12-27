import Foundation

/// Only the explicit snapshot is visible to Finder. History stays in private storage.
enum PhoneFeedbackTransfer {
  static let file = URL.documentsDirectory.appendingPathComponent("TinySecLM-feedback.jsonl")

  static func remove(at url: URL = file) throws {
    if FileManager.default.fileExists(atPath: url.path) {
      try FileManager.default.removeItem(at: url)
    }
  }

  static func prepare(_ rows: [PhoneReview], at url: URL = file) throws {
    let data = try ReviewFiles.export(rows)
    try remove(at: url)
    guard !data.isEmpty else { return }
    var destination = url
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    try data.write(to: destination, options: [.atomic, .completeFileProtection])
    do { try destination.setResourceValues(values) } catch {
      try remove(at: destination)
      throw error
    }
  }
}
