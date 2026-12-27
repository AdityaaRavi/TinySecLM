import Foundation

enum ReviewFiles {
  #if DEBUG && targetEnvironment(simulator)
    private static let demoDirectory = URL.cachesDirectory.appendingPathComponent(UUID().uuidString)
  #endif

  static func directory() throws -> URL {
    #if LOCAL_REVIEWS
      let root = URL.applicationSupportDirectory
    #else
      guard
        let group = Bundle.main.object(forInfoDictionaryKey: "TinySecAppGroup") as? String,
        let root = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group)
      else { throw PhoneScanFailure.storage }
    #endif
    var folder = root.appendingPathComponent("Reviews", isDirectory: true)
    #if DEBUG && targetEnvironment(simulator)
      if CommandLine.arguments.contains("--synthetic-demo") {
        folder = demoDirectory
      }
    #endif
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    try folder.setResourceValues(values)
    return folder
  }

  static func save(_ item: PhoneReview) throws {
    try JSONEncoder().encode(item).write(
      to: directory().appendingPathComponent(item.id.uuidString + ".json"),
      options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
  }
  static func all() throws -> [PhoneReview] {
    try FileManager.default.contentsOfDirectory(at: directory(), includingPropertiesForKeys: nil)
      .filter { $0.pathExtension == "json" }.map {
        try JSONDecoder().decode(PhoneReview.self, from: Data(contentsOf: $0))
      }.sorted { $0.date > $1.date }
  }
  static func export(_ items: [PhoneReview]) throws -> Data {
    var data = Data()
    let encoder = JSONEncoder()
    encoder.dateEncodingStrategy = .iso8601
    for row in items where row.readyForExport {
      guard let text = row.text, let phishing = row.phishing, let outcome = row.outcome,
        var json = try JSONSerialization.jsonObject(with: encoder.encode(row)) as? [String: Any]
      else { throw PhoneScanFailure.invalid }
      json["schema_version"] = "phone-feedback-v1"
      json["label"] = phishing ? "phishing" : "benign"
      json["outcome"] = outcome
      json["messages"] = [["role": "sender", "text": text]]
      json.removeValue(forKey: "text")
      data.append(try JSONSerialization.data(withJSONObject: json, options: .sortedKeys))
      data.append(10)
    }
    return data
  }
}
