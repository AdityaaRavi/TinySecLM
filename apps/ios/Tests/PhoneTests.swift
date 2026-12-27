import UniformTypeIdentifiers
import UserNotifications
import XCTest

@testable import TinySecLM

final class PhoneTests: XCTestCase {
  func testSharedInput() async {
    let item = NSExtensionItem()
    item.attributedContentText = NSAttributedString(string: "  Shared text  ")
    let fallback = await SharedMessageInput.read([item])
    XCTAssertEqual(fallback, "Shared text")
    let provider = NSItemProvider()
    provider.registerDataRepresentation(
      forTypeIdentifier: UTType.utf8PlainText.identifier,
      visibility: .all
    ) { finish in
      finish(Data("Data payload".utf8), nil)
      return nil
    }
    item.attachments = [NSItemProvider(), provider]
    let result = await SharedMessageInput.read([item])
    XCTAssertEqual(result, "Data payload")
    XCTAssertNil(SharedMessageInput.decode(URL(fileURLWithPath: "/tmp/fixture"), type: .url))
    XCTAssertNil(SharedMessageInput.decode("   ", type: .plainText))
    XCTAssertEqual(
      SharedMessageInput.decode(URL(string: "https://example.invalid")!, type: .url),
      "https://example.invalid")
  }
  func testJointBertTokensAndPrediction() async throws {
    let url = try XCTUnwrap(Bundle.main.url(forResource: "vocab", withExtension: "txt"))
    let tokenizer = PhoneWordPiece(try String(contentsOf: url, encoding: .utf8))
    let text = "Your rent is due! Please pay using a gift card"
    XCTAssertEqual(
      try tokenizer.encode(text),
      [101, 2115, 9278, 2003, 2349, 999, 3531, 3477, 2478, 1037, 5592, 4003, 102])
    XCTAssertThrowsError(try tokenizer.encode(String(repeating: "one ", count: 255)))
    let result = try await JointBertClassifier.shared.predict(text)
    XCTAssertEqual(result.version, "joint-v1/small/coreml-int8-v1")
  }
  @MainActor func testActionPersistence() throws {
    let inbox = ReviewInbox()
    let request = PhoneAlerts.request(
      id: UUID(), sender: "15555550123", revision: JointBertClassifier.revision)
    inbox.handle(request, action: PhoneAlerts.falseAlarm)
    let row = try XCTUnwrap(ReviewFiles.all().first { $0.id.uuidString == request.identifier })
    defer { inbox.remove(row) }
    XCTAssertEqual(row.outcome, "False positive")
    inbox.handle(request, action: PhoneAlerts.correct)
    XCTAssertEqual(try ReviewFiles.all().first { $0.id == row.id }?.outcome, "True positive")
  }
  func testEncryptedReviewMigration() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let row = PhoneReview(
      source: "Check", text: "Synthetic migration example", model: "test",
      revision: "v1", flagged: true, phishing: false)
    let file = folder.appendingPathComponent(row.id.uuidString + ".json")
    let original = try JSONEncoder().encode(row)
    try original.write(to: file)
    let migrated = try XCTUnwrap(ReviewFiles.load(from: folder).first)
    XCTAssertEqual(migrated.text, row.text)
    var sealed = try Data(contentsOf: file)
    XCTAssertNil(sealed.range(of: Data("Synthetic migration example".utf8)))
    XCTAssertNil(sealed.range(of: Data("phishing".utf8)))
    let reopened = try XCTUnwrap(ReviewFiles.load(from: folder).first)
    XCTAssertEqual(reopened.phishing, false)
    XCTAssertEqual(reopened.text, row.text)
    XCTAssertEqual(try ReviewFiles.export([reopened]), try ReviewFiles.export([row]))
    sealed[sealed.count - 1] ^= 1
    try sealed.write(to: file)
    XCTAssertThrowsError(try ReviewFiles.load(from: folder))
    XCTAssertEqual(try Data(contentsOf: file), sealed)
    try original.write(to: file)
    XCTAssertThrowsError(try ReviewFiles.load(from: folder))
  }

  func testFeedback() throws {
    for predicted in [true, false] {
      for actual in [true, false] {
        var item = PhoneReview(
          source: "Share", model: "test", revision: "v1", flagged: predicted, phishing: actual)
        XCTAssertTrue(try ReviewFiles.export([item]).isEmpty)
        item.text = "synthetic example"
        let row =
          try JSONSerialization.jsonObject(with: ReviewFiles.export([item])) as? [String: Any]
        XCTAssertEqual(row?["label"] as? String, actual ? "phishing" : "benign")
        XCTAssertEqual(
          row?["outcome"] as? String,
          (predicted == actual ? "True" : "False") + (predicted ? " positive" : " negative"))
      }
    }
  }
  func testTransferSnapshot() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? PhoneFeedbackTransfer.remove(at: url) }
    var row = PhoneReview(
      source: "Share", text: "first\nsecond 🌍", model: "test",
      revision: "v1", flagged: false, phishing: true)
    var sample = row
    sample.source = "Sample"
    var sms = row
    sms.source = "SMS •••• 0123"
    var pending = row
    pending.phishing = nil
    try PhoneFeedbackTransfer.prepare([sample, row, sms, pending], at: url)
    let data = try Data(contentsOf: url)
    XCTAssertEqual(data.filter { $0 == 10 }.count, 1)
    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    XCTAssertEqual(json["label"] as? String, "phishing")
    XCTAssertEqual(json["flagged"] as? Bool, false)
    XCTAssertEqual((json["messages"] as? [[String: String]])?.first?["text"], row.text)
    XCTAssertEqual(
      try url.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup, true)
    row.phishing = false
    try PhoneFeedbackTransfer.prepare([row], at: url)
    XCTAssertTrue(try String(contentsOf: url, encoding: .utf8).contains("True negative"))
    row.text = nil
    try PhoneFeedbackTransfer.prepare([row], at: url)
    XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
  }

  func testWarningPreview() async throws {
    for text in [
      nil, "   ", "Can you get some milk on your way home?", String(repeating: "one ", count: 255),
      String(repeating: "a", count: 8193),
    ] {
      let warning = await PhoneAlerts.warningRevision(for: text)
      XCTAssertNil(warning)
    }
    let revision = await PhoneAlerts.warningRevision(for: PhoneAlerts.smsSample)
    let request = PhoneAlerts.request(
      id: UUID(), sender: "5550100", revision: try XCTUnwrap(revision), demo: true)
    let review = try XCTUnwrap(PhoneReview.from(request))
    XCTAssertEqual(review.source, "Sample")
    XCTAssertEqual(review.model, "BERT-Small")
    XCTAssertEqual(review.revision, JointBertClassifier.revision)
    XCTAssertFalse(request.content.body.contains(PhoneAlerts.smsSample))
    XCTAssertFalse(request.content.body.contains("5550100"))
    XCTAssertTrue(request.content.body.contains("0100"))
    XCTAssertEqual(
      Set(request.content.userInfo.keys), ["sms", "demo", "suffix", "time", "model", "revision"])
  }

  func testLegacyAlert() throws {
    let content = UNMutableNotificationContent()
    content.categoryIdentifier = PhoneAlerts.category
    content.userInfo = ["sms": true, "time": 1234.0]
    let request = UNNotificationRequest(
      identifier: UUID().uuidString, content: content, trigger: nil)
    XCTAssertEqual(PhoneReview.from(request)?.model, "Quick · Word model")
  }

  func testFilterDeadlineAndFailures() async {
    struct SMSProbeClassifier: PhoneClassifierInterface {
      var delayed: Bool
      func predict(_ text: String) async throws -> PhoneDecision {
        if !delayed { throw PhoneScanFailure.unavailable }
        try? await Task.sleep(for: .seconds(1))
        return PhoneDecision(flagged: true, version: "test")
      }
    }
    for delayed in [true, false] {
      let done = expectation(description: "Complete without warning")
      done.assertForOverFulfill = true
      SMSFilterCheck.run(
        text: PhoneAlerts.smsSample, sender: nil,
        classifier: SMSProbeClassifier(delayed: delayed), budget: .milliseconds(40),
        notify: { _, _ in XCTFail("Late or failed prediction should not notify") }
      ) { done.fulfill() }
      await fulfillment(of: [done], timeout: 0.5)
    }
  }

  func testSMSFilterDecisions() async throws {
    let samples = [
      (PhoneAlerts.smsSample, true),
      ("Can you get some milk on your way home?", false),
      ("Your verification code is 123456. Do not share this code.", false),
      ("", false),
    ]
    for (text, expected) in samples {
      let done = expectation(description: "Respond once")
      done.assertForOverFulfill = true
      var warned = false
      SMSFilterCheck.run(
        text: text, sender: "5550100",
        notify: { request, finish in
          warned = true
          XCTAssertEqual(PhoneReview.from(request)?.source, "SMS •••• 0100")
          finish()
        }
      ) {
        XCTAssertEqual(warned, expected)
        done.fulfill()
      }
      await fulfillment(of: [done], timeout: 2)
    }
  }

  func testFilterNotificationTimeout() async throws {
    _ = try await JointBertClassifier.shared.predict(PhoneAlerts.smsSample)
    let warned = expectation(description: "Alert requested")
    let done = expectation(description: "Complete once even if the notification callback is late")
    done.assertForOverFulfill = true
    SMSFilterCheck.run(
      text: PhoneAlerts.smsSample, sender: "5550100", budget: .milliseconds(300),
      notify: { request, finish in
        XCTAssertEqual(PhoneReview.from(request)?.model, "BERT-Small")
        warned.fulfill()
        DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(500)) { finish() }
      }
    ) { done.fulfill() }
    await fulfillment(of: [warned, done], timeout: 0.45, enforceOrder: true)
    try await Task.sleep(for: .milliseconds(350))
  }

  func testAlert() throws {
    let request = PhoneAlerts.request(
      id: UUID(), sender: "15555550123", revision: JointBertClassifier.revision)
    let review = try XCTUnwrap(PhoneReview.from(request))
    XCTAssertEqual(review.source, "SMS •••• 0123")
    XCTAssertNil(review.text)
    XCTAssertFalse(request.content.body.contains("15555"))
  }
  func testModels() async throws {
    let sample = "Your account will be suspended. Verify your password immediately."
    let quick = try WordClassifier().classify(sample)
    XCTAssertEqual(quick.version.count, 64)
    let deep = try await QwenClassifier.shared.predict(sample)
    XCTAssertTrue(deep.flagged)
  }
}
