import AppIntents
import Combine
import Foundation

struct CheckSharedMessageIntent: AppIntent {
  static var title: LocalizedStringResource = "Check with TinySecLM"
  static var openAppWhenRun: Bool { true }
  static var authenticationPolicy: IntentAuthenticationPolicy { .requiresAuthentication }
  @Parameter(title: "Message") var message: String

  @MainActor func perform() async throws -> some IntentResult {
    guard !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw $message.needsValueError("Share some text or a link.")
    }
    SharedScanQueue.shared.append(message)
    return .result()
  }
}

@MainActor final class SharedScanQueue: ObservableObject {
  static let shared = SharedScanQueue()
  @Published private(set) var pending: [String] = []
  func append(_ text: String) { pending.append(text) }
  func take() -> String? { pending.isEmpty ? nil : pending.removeFirst() }

}
