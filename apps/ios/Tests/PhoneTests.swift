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
    let request = PhoneAlerts.request(id: UUID(), sender: "15555550123")
    inbox.handle(request, action: PhoneAlerts.falseAlarm)
    let row = try XCTUnwrap(ReviewFiles.all().first { $0.id.uuidString == request.identifier })
    defer { inbox.remove(row) }
    XCTAssertEqual(row.outcome, "False positive")
    inbox.handle(request, action: PhoneAlerts.correct)
    XCTAssertEqual(try ReviewFiles.all().first { $0.id == row.id }?.outcome, "True positive")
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

  func testWarningPreview() throws {
    XCTAssertNil(PhoneAlerts.warning(for: nil, sender: nil))
    XCTAssertNil(PhoneAlerts.warning(for: "   ", sender: nil))
    let request = try XCTUnwrap(
      PhoneAlerts.warning(for: PhoneAlerts.sampleMessage, sender: "5550100", demo: true))
    XCTAssertEqual(PhoneReview.from(request)?.source, "Sample")
    XCTAssertFalse(request.content.body.contains(PhoneAlerts.sampleMessage))
    XCTAssertFalse(request.content.body.contains("5550100"))
    XCTAssertTrue(request.content.body.contains("0100"))
  }

  func testAlert() throws {
    let request = PhoneAlerts.request(id: UUID(), sender: "15555550123")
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
