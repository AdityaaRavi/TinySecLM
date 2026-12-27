import CryptoKit
import Foundation
import Security

private enum PhoneReviewStorageError: String, LocalizedError {
  case key = "Review key unavailable. Unlock your iPhone and check app signing."
  case invalid = "A saved review could not be verified."
  var errorDescription: String? { rawValue }
}

private enum PhoneReviewKeychain {
  static func key(allowCreation: Bool) throws -> SymmetricKey {
    var identity: [String: Any] = [
      kSecClass as String: kSecClassGenericPassword,
      kSecAttrService as String: "TinySecLM.Reviews",
      kSecAttrAccount as String: "AES-GCM-v1",
    ]
    #if !LOCAL_REVIEWS
      guard let group = Bundle.main.object(forInfoDictionaryKey: "TinySecAppGroup") as? String
      else { throw PhoneScanFailure.storage }
      identity[kSecAttrAccessGroup as String] = group
    #endif
    var query = identity
    query[kSecReturnData as String] = true
    var result: CFTypeRef?
    let status = SecItemCopyMatching(query as CFDictionary, &result)
    if status == errSecSuccess, let bytes = result as? Data, bytes.count == 32 {
      return SymmetricKey(data: bytes)
    }
    guard status == errSecItemNotFound, allowCreation else { throw PhoneReviewStorageError.key }

    let key = SymmetricKey(size: .bits256)
    identity[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
    identity[kSecValueData as String] = key.withUnsafeBytes { Data($0) }
    switch SecItemAdd(identity as CFDictionary, nil) {
    case errSecSuccess: return key
    // The app and Share extension may both save their first review at once.
    case errSecDuplicateItem: return try self.key(allowCreation: false)
    default: throw PhoneReviewStorageError.key
    }
  }
}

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

  // Keep the original path so each migration replaces its plaintext atomically.
  private static let header = Data("TinySecLM-Review-v1\n".utf8)
  private static let migrationMarker = ".encrypted-v1"

  private static func write(_ item: PhoneReview, to file: URL, key: SymmetricKey) throws {
    let box = try AES.GCM.seal(
      JSONEncoder().encode(item), using: key,
      authenticating: header + Data(file.lastPathComponent.utf8))
    guard let combined = box.combined else { throw PhoneReviewStorageError.invalid }
    try (header + combined).write(to: file, options: [.atomic, .completeFileProtection])
  }

  static func save(_ item: PhoneReview) throws {
    let folder = try directory()
    let migrated = FileManager.default.fileExists(
      atPath: folder.appendingPathComponent(migrationMarker).path)
    let key = try PhoneReviewKeychain.key(allowCreation: !migrated)
    try write(item, to: folder.appendingPathComponent(item.id.uuidString + ".json"), key: key)
  }

  static func all() throws -> [PhoneReview] {
    try load(from: directory())
  }

  static func load(from folder: URL) throws -> [PhoneReview] {
    let marker = folder.appendingPathComponent(migrationMarker)
    let migrating = !FileManager.default.fileExists(atPath: marker.path)
    let files = try FileManager.default.contentsOfDirectory(
      at: folder, includingPropertiesForKeys: nil
    ).filter { $0.pathExtension == "json" }
    guard !files.isEmpty else { return [] }
    let key = try PhoneReviewKeychain.key(allowCreation: migrating)
    var rows: [PhoneReview] = []
    for file in files {
      let data = try Data(contentsOf: file)
      let encrypted = data.starts(with: header)
      let plaintext: Data
      if encrypted {
        let box = try AES.GCM.SealedBox(combined: data.dropFirst(header.count))
        plaintext = try AES.GCM.open(
          box, using: key, authenticating: header + Data(file.lastPathComponent.utf8))
      } else {
        guard migrating else { throw PhoneReviewStorageError.invalid }
        plaintext = data
      }
      let item = try JSONDecoder().decode(PhoneReview.self, from: plaintext)
      guard file.lastPathComponent == item.id.uuidString + ".json" else {
        throw PhoneReviewStorageError.invalid
      }
      if !encrypted { try write(item, to: file, key: key) }
      rows.append(item)
    }
    if migrating { try Data().write(to: marker, options: [.atomic, .completeFileProtection]) }
    return rows.sorted { $0.date > $1.date }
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
