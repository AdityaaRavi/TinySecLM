import UIKit
import UniformTypeIdentifiers

/// Read only user-shared inline text and web URLs. Never follow a link or open a file.
enum SharedMessageInput {
  static func decode(_ value: Any, type: UTType) -> String? {
    let text: String?
    if let url = value as? URL {
      guard ["http", "https"].contains(url.scheme?.lowercased() ?? "") else { return nil }
      text = url.absoluteString
    } else if let data = value as? Data {
      if type.conforms(to: .rtf) {
        text = try? NSAttributedString(
          data: data, options: [.documentType: NSAttributedString.DocumentType.rtf],
          documentAttributes: nil
        ).string
      } else if type.conforms(to: .utf16PlainText) {
        text = String(data: data, encoding: .utf16)
      } else {
        text = String(data: data, encoding: .utf8)
      }
    } else {
      text = (value as? NSAttributedString)?.string ?? (value as? String)
    }
    guard let clean = text?.trimmingCharacters(in: .whitespacesAndNewlines),
      !clean.isEmpty, !clean.lowercased().hasPrefix("file:")
    else { return nil }
    return clean
  }

  static func read(_ items: [NSExtensionItem]) async -> String? {
    let providers = items.flatMap { $0.attachments ?? [] }
    for type in [UTType.plainText, .rtf, .text, .url] {
      for provider in providers {
        for id in provider.registeredTypeIdentifiers {
          guard let actual = UTType(id),
            type == .text ? actual == .text : actual.conforms(to: type),
            !actual.conforms(to: .fileURL)
          else { continue }
          if let value = try? await provider.loadItem(forTypeIdentifier: id),
            let text = decode(value, type: actual)
          {
            return text
          }
          let bytes: Data? = await withCheckedContinuation { continuation in
            provider.loadDataRepresentation(forTypeIdentifier: id) { data, _ in
              continuation.resume(returning: data)
            }
          }
          if let data = bytes,
            let text = decode(data, type: actual)
          {
            return text
          }
        }
      }
    }
    for item in items {
      if let content = item.attributedContentText,
        let text = decode(content, type: .plainText)
      {
        return text
      }
    }
    return nil
  }
}
