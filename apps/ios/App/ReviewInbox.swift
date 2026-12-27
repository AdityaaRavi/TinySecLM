import SwiftUI
import UserNotifications

@MainActor final class ReviewInbox: NSObject, ObservableObject, UNUserNotificationCenterDelegate {
  @Published var rows: [PhoneReview] = []
  @Published var errorText = ""
  @Published var tab = 0
  @Published var transferReady = FileManager.default.fileExists(
    atPath: PhoneFeedbackTransfer.file.path)

  func discardTransfer() throws {
    try PhoneFeedbackTransfer.remove()
    transferReady = false
  }
  let center = UNUserNotificationCenter.current()
  override init() {
    super.init()
    center.delegate = self
    center.setNotificationCategories([
      UNNotificationCategory(
        identifier: PhoneAlerts.category,
        actions: [
          UNNotificationAction(
            identifier: PhoneAlerts.correct, title: "Correct", options: .authenticationRequired),
          UNNotificationAction(
            identifier: PhoneAlerts.falseAlarm, title: "False positive",
            options: .authenticationRequired),
        ], intentIdentifiers: [], options: .customDismissAction)
    ])
  }
  func refresh() async {
    var delivered = await center.deliveredNotifications()
    #if DEBUG && targetEnvironment(simulator)
      if CommandLine.arguments.contains("--synthetic-demo") { delivered = [] }
    #endif
    do {
      transferReady = FileManager.default.fileExists(atPath: PhoneFeedbackTransfer.file.path)
      var stored = try ReviewFiles.all()
      for alert in delivered {
        if let row = PhoneReview.from(alert.request), !stored.contains(where: { $0.id == row.id }) {
          try ReviewFiles.save(row)
          stored.append(row)
        }
      }
      rows = stored.sorted { $0.date > $1.date }
    } catch { errorText = error.localizedDescription }
  }
  func save(_ row: PhoneReview) {
    do {
      if row.readyForExport || rows.contains(where: { $0.id == row.id && $0.readyForExport }) {
        try discardTransfer()
      }
      try ReviewFiles.save(row)
      rows = try ReviewFiles.all()
    } catch { errorText = error.localizedDescription }
  }
  func remove(_ row: PhoneReview) {
    do {
      if row.readyForExport { try discardTransfer() }
      center.removeDeliveredNotifications(withIdentifiers: [row.id.uuidString])
      try FileManager.default.removeItem(
        at: ReviewFiles.directory().appendingPathComponent(row.id.uuidString + ".json"))
      rows = try ReviewFiles.all()
    } catch { errorText = error.localizedDescription }
  }
  func demo() async {
    do {
      guard try await center.requestAuthorization(options: [.alert, .sound]) else {
        errorText = "Enable notifications in iPhone Settings."
        return
      }
      guard
        let revision = await PhoneAlerts.warningRevision(for: PhoneAlerts.smsSample)
      else {
        errorText = "BERT-Small did not produce a warning for the sample."
        return
      }
      let request = PhoneAlerts.request(id: UUID(), sender: "5550100", revision: revision, demo: true)
      if let row = PhoneReview.from(request) { save(row) }
      try await center.add(request)
    } catch { errorText = error.localizedDescription }
  }
  nonisolated func userNotificationCenter(
    _ center: UNUserNotificationCenter, willPresent notification: UNNotification
  ) async -> UNNotificationPresentationOptions {
    [.banner, .list, .sound]
  }
  nonisolated func userNotificationCenter(
    _ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse
  ) async {
    await handle(response.notification.request, action: response.actionIdentifier)
  }
  func handle(_ request: UNNotificationRequest, action: String) {
    do {
      guard
        var row = try ReviewFiles.all().first(where: { $0.id.uuidString == request.identifier })
          ?? PhoneReview.from(request)
      else { return }
      if action == PhoneAlerts.correct { row.phishing = true }
      if action == PhoneAlerts.falseAlarm { row.phishing = false }
      if action == UNNotificationDefaultActionIdentifier { tab = 1 }
      save(row)
    } catch { errorText = error.localizedDescription }
  }
}
