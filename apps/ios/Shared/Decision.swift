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

enum PhoneAlerts {
  static let sampleMessage = "Your account will be suspended. Verify your password immediately."

  static let smsSample =
    "Your bank account is locked. Verify immediately at https://example.invalid/secure"

  /// Run the same offline check for the filter extension and the synthetic preview.
  static func warningRevision(
    for text: String?,
    classifier: any PhoneClassifierInterface = JointBertClassifier.shared
  ) async -> String? {
    guard let text, text.utf8.count <= 8192,
      !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      let decision = try? await classifier.predict(text), decision.flagged, !Task.isCancelled
    else { return nil }
    return decision.version
  }

  static let category = "REVIEW"
  static let correct = "CORRECT"
  static let falseAlarm = "FALSE_POSITIVE"

  static func request(id: UUID, sender: String, revision: String, demo: Bool = false)
    -> UNNotificationRequest
  {
    let content = UNMutableNotificationContent()
    let digits = String(sender.filter(\.isNumber).suffix(4))
    content.title = demo ? "Sample warning" : "Possible phishing"
    content.body =
      digits.count == 4
      ? "Check the text from •••• \(digits) before acting." : "Check the message before acting."
    content.userInfo = [
      "suffix": digits, "sms": true, "model": JointBertClassifier.title, "revision": revision,
      "demo": demo, "time": Date().timeIntervalSince1970,
    ]
    content.categoryIdentifier = category
    content.sound = .default
    return UNNotificationRequest(identifier: id.uuidString, content: content, trigger: nil)
  }
}

/// Serialize the deadline, classification result and notification callback for one query.
/// A timeout releases Messages even when Core ML or notification delivery is still pending.
enum SMSFilterCheck {
  static func run(
    text: String?, sender: String?,
    classifier: any PhoneClassifierInterface = JointBertClassifier.shared,
    budget: DispatchTimeInterval = .seconds(1),
    notify: @escaping (UNNotificationRequest, @escaping () -> Void) -> Void = { request, done in
      UNUserNotificationCenter.current().add(request) { _ in done() }
    },
    completion: @escaping () -> Void
  ) {
    let deadline = DispatchTime.now() + budget
    let state = SMSFilterResponse(completion)
    let work = Task {
      let revision = await PhoneAlerts.warningRevision(for: text, classifier: classifier)
      state.queue.async {
        guard !state.finished, let revision, DispatchTime.now() < deadline else {
          state.finish()
          return
        }
        let warning = PhoneAlerts.request(id: UUID(), sender: sender ?? "", revision: revision)
        notify(warning) { state.queue.async { state.finish() } }
      }
    }
    state.queue.asyncAfter(deadline: deadline) {
      work.cancel()
      state.finish()
    }
  }
}

// All reads and writes after initialization are confined to the per-query queue.
private final class SMSFilterResponse: @unchecked Sendable {
  let queue = DispatchQueue(label: "TinySecLM.SMSFilterResponse")
  private var completion: (() -> Void)?
  var finished: Bool { completion == nil }

  init(_ completion: @escaping () -> Void) { self.completion = completion }

  func finish() {
    dispatchPrecondition(condition: .onQueue(queue))
    let callback = completion
    completion = nil
    callback?()
  }
}
