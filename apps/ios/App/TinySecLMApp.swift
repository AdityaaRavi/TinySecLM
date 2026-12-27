import SwiftUI

@main struct TinySecLMApp: App {
  @StateObject private var inbox = ReviewInbox()
  @Environment(\.scenePhase) var phase
  var body: some Scene {
    WindowGroup {
      PhoneHome().environmentObject(inbox)
        .task {
          #if DEBUG
            if CommandLine.arguments.contains("--test-share-intent") {
              let intent = CheckSharedMessageIntent()
              intent.message = "Your rent is due! Please pay using a gift card"
              do { _ = try await intent.perform() } catch {
                inbox.errorText = error.localizedDescription
              }
            }
          #endif
          if CommandLine.arguments.contains("--timing-trial") {
            await runPhoneTimings()
          } else {
            await inbox.refresh()
          }
        }
        .onChange(of: phase) { _, value in
          if value == .active { Task { await inbox.refresh() } }
          if value == .background {
            Task {
              await QwenClassifier.shared.unload()
              await JointBertClassifier.shared.unload()
            }
          }
        }
    }
  }
}
