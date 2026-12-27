import SwiftUI

struct PhoneHome: View {
  @FocusState private var editing: Bool
  @State private var inputFrame = CGRect.zero
  @EnvironmentObject var inbox: ReviewInbox
  @State private var text = ""
  @State private var retain = false
  @State private var busy = false
  @State private var selected = JointBertClassifier.title
  @State private var current: UUID?
  @AppStorage("saveRatedText") private var saveRatedText = false
  @State private var onlyTraining = false
  @State private var pendingDeletion: PhoneReview?
  @State private var skipRetention = false
  @State private var isSample = false

  @ObservedObject private var incoming = SharedScanQueue.shared
  @Environment(\.scenePhase) private var phase

  private func receiveShare() {
    guard phase == .active, !busy, let message = incoming.take() else { return }
    inbox.tab = 0
    retain = false
    isSample = false
    text = message
    selected = QwenClassifier.title
    check(shared: message, source: "Share")
  }

  func check(shared: String? = nil, source: String = "Recheck") {
    editing = false
    busy = true
    current = nil
    let input = shared ?? text
    let name = shared == nil ? selected : QwenClassifier.title
    skipRetention = false
    let sample = shared == nil && isSample
    let keep = shared == nil && retain && !sample
    let classifier: any PhoneClassifierInterface
    switch name {
    case WordClassifier.title: classifier = WordClassifier()
    case JointBertClassifier.title: classifier = JointBertClassifier.shared
    default: classifier = QwenClassifier.shared
    }
    Task {
      defer { busy = false }
      do {
        var row = try await measureScan(
          input, source: shared == nil ? (sample ? "Sample" : "Check") : source, name: name,
          classifier: classifier)
        if keep { row.text = input }
        inbox.save(row)
        current = row.id
        retain = false
      } catch { inbox.errorText = error.localizedDescription }
    }
  }
  private var readyCount: Int { inbox.rows.filter(\.readyForExport).count }

  @ViewBuilder func card(_ row: PhoneReview) -> some View {
    let active = current == row.id
    let canSave = active && row.text == nil && row.source != "Sample"
    let automatic = saveRatedText && !skipRetention && row.phishing == nil
    if canSave && row.phishing == nil && saveRatedText {
      Toggle(
        "Save text with this rating",
        isOn: Binding(
          get: { !skipRetention }, set: { skipRetention = !$0 }))
    }
    ReviewCard(row: row, askForLabel: true) { answer in
      var copy = row
      copy.phishing = answer
      if canSave && automatic { copy.text = text }
      inbox.save(copy)
    }
    if row.text != nil {
      Text(row.readyForExport ? "Saved for training on this iPhone" : "Text saved · awaiting label")
        .font(.caption).foregroundStyle(.secondary)
      Button("Forget message text", role: .destructive) {
        var copy = row
        copy.text = nil
        if active { skipRetention = true }
        inbox.save(copy)
      }.buttonStyle(.borderless)
    } else if canSave {
      if row.phishing != nil || !saveRatedText {
        Button(row.phishing == nil ? "Save text to label later" : "Save text for training") {
          var copy = row
          copy.text = text
          inbox.save(copy)
        }.buttonStyle(.borderless)
      }
      Text(
        automatic
          ? "Rating saves this text on your iPhone." : "Text stays temporary unless you save it."
      ).font(.caption)
    } else {
      Text("Result only · no message stored").font(.caption)
    }
    if row.phishing != nil {
      Button("Clear rating") {
        var copy = row
        copy.phishing = nil
        inbox.save(copy)
      }.buttonStyle(.borderless)
    }
  }

  private var feedbackSettings: some View {
    Section("Research feedback") {
      Toggle("Save text when I rate", isOn: $saveRatedText)
      Text(
        "Private reviews are encrypted on this iPhone. Turn this on to save message text with your rating. You can opt out on each result. Turning it off keeps previously saved text."
      ).font(.footnote)
      Text(readyCount == 1 ? "1 rated message ready" : "\(readyCount) rated messages ready")
      Button("Prepare USB export") {
        do {
          inbox.transferReady = false
          try PhoneFeedbackTransfer.prepare(inbox.rows)
          inbox.transferReady = true
        } catch { inbox.errorText = error.localizedDescription }
      }.disabled(readyCount == 0)
      Text(
        "Creates a plain JSONL file with all saved, rated messages, labels and predictions. Connect to a trusted Mac and open Finder → iPhone → Files → TinySecLM, or share via AirDrop."
      ).font(.footnote)
      if inbox.transferReady {
        ShareLink(item: PhoneFeedbackTransfer.file) {
          Label("AirDrop or share export", systemImage: "square.and.arrow.up")
        }
        Button("Remove export file", role: .destructive) {
          do { try inbox.discardTransfer() } catch { inbox.errorText = error.localizedDescription }
        }
        Text("Removing the export leaves your private reviews intact.").font(.footnote)
      }
    }
  }

  var body: some View {
    TabView(selection: $inbox.tab) {
      NavigationStack {
        Form {
          Section {
            Picker("Model", selection: $selected) {
              Text("Quick").tag(WordClassifier.title)
              Text(JointBertClassifier.title).tag(JointBertClassifier.title)
              Text("Qwen 1.5B").tag(QwenClassifier.title)
            }.pickerStyle(.segmented)
            TextField(
              "Paste a message or email",
              text: Binding(
                get: { text },
                set: {
                  current = nil
                  isSample = false
                  retain = false
                  text = $0
                }), axis: .vertical
            ).lineLimit(4...9)
              .focused($editing)
              .accessibilityIdentifier("messageInput")
              .onGeometryChange(for: CGRect.self) {
                $0.frame(in: .global)
              } action: {
                inputFrame = $0
              }
            if current == nil && !isSample && !busy {
              Toggle("Keep text for training", isOn: $retain)
            }
            Button {
              check()
            } label: {
              HStack {
                Spacer()
                if busy {
                  ProgressView()
                  Text("Checking on device…")
                } else {
                  Label("Check message", systemImage: "shield")
                }
                Spacer()
              }
            }.buttonStyle(.borderedProminent).disabled(
              busy || text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
          } footer: {
            Text(
              "Checks run on this iPhone. Only results are saved unless you choose to keep the text."
            )
          }
          .disabled(busy)
          if let row = inbox.rows.first(where: { $0.id == current }) { Section { card(row) } }
          Section("Try a sample") {
            Button("Account warning") {
              isSample = true
              current = nil
              retain = false
              text = PhoneAlerts.sampleMessage
            }
            Button("Dinner plans") {
              isSample = true
              current = nil
              retain = false
              text = "Dinner at seven? I can bring the salad."
            }
            #if DEBUG
              ShareLink(
                "Share sample",
                item: PhoneAlerts.sampleMessage)
            #endif
          }.disabled(busy)
        }.scrollDismissesKeyboard(.interactively)
          .navigationTitle("Check")
          .toolbar {
            ToolbarItemGroup(placement: .keyboard) {
              Spacer()
              Button("Done") { editing = false }
            }
          }
          .onChange(of: selected) {
            current = nil
            editing = false
          }
      }.tabItem { Label("Check", systemImage: "shield") }.tag(0)
      NavigationStack {
        List {
          Toggle("Training examples only", isOn: $onlyTraining)
          if onlyTraining && readyCount == 0 {
            Text("Save a message and label it to include it here.")
          } else if inbox.rows.isEmpty {
            ContentUnavailableView(
              "No reviews yet", systemImage: "bell",
              description: Text("Saved checks and available alerts appear here."))
          }
          ForEach(inbox.rows.filter { !onlyTraining || $0.readyForExport }) { row in
            Section {
              if let saved = row.text {
                Text(saved)
                Button("Check again with Qwen") {
                  retain = false
                  isSample = false
                  text = saved
                  selected = QwenClassifier.title
                  inbox.tab = 0
                  check(shared: saved)
                }.disabled(busy)
              }
              card(row)
              Button("Delete", role: .destructive) { pendingDeletion = row }.font(.caption)
                .buttonStyle(.borderless)
            } header: {
              Text(row.source + " · " + row.date.formatted())
            }
          }
        }.navigationTitle("Notifications").task { await inbox.refresh() }.refreshable {
          await inbox.refresh()
        }
      }.tabItem { Label("Notifications", systemImage: "bell") }.tag(1)
      NavigationStack {
        Form {
          feedbackSettings
          Section("Share to Qwen") {
            Button("Add Share Sheet shortcut") {
              guard
                let url = Bundle.main.url(
                  forResource: "Check with TinySecLM", withExtension: "shortcut")
              else {
                inbox.errorText = "Shortcut missing from this build."
                return
              }
              UIApplication.shared.open(url) { success in
                if !success {
                  inbox.errorText =
                    "Unable to open the shortcut. Check that Apple Shortcuts is installed."
                }
              }
            }
            Text(
              "Tap Add Shortcut. When sharing text, swipe up past the app icons and tap Check with TinySecLM in the actions list."
            )
          }
          Section("SMS filter · sample") {
            Text(PhoneAlerts.smsSample)
            Text("Test BERT-Small and a local warning with this synthetic text.").font(
              .footnote)
            Button("Enable and send sample alert") { Task { await inbox.demo() } }
            Text(
              "In Settings → Apps → Messages, enable TinySecLM under message filtering. Unknown SMS only. Nothing is blocked. iOS may prevent alerts or history."
            ).font(.footnote)
          }
          Section("On-device models") {
            Text(
              "The shortcut runs Qwen. The SMS filter and share preview use BERT-Small. Quick is a word-based baseline for manual comparison. All models can miss scams."
            )
            Text(
              "CPU is average process usage (100% per core). RAM is resident memory after inference."
            ).font(.footnote)
          }
        }.navigationTitle("Settings")
      }.tabItem { Label("Settings", systemImage: "gearshape") }.tag(2)
    }.tint(.teal)
      .simultaneousGesture(
        SpatialTapGesture(coordinateSpace: .global).onEnded { tap in
          if editing && !inputFrame.contains(tap.location) { editing = false }
        }, including: editing ? .all : .subviews
      )
      .onChange(of: incoming.pending.count, initial: true) { receiveShare() }
      .onChange(of: phase) { receiveShare() }
      .onChange(of: busy) { receiveShare() }
      .onChange(of: inbox.tab) { editing = false }
      .confirmationDialog(
        "Delete this review and any saved text?",
        isPresented: Binding(
          get: { pendingDeletion != nil }, set: { if !$0 { pendingDeletion = nil } }
        ), titleVisibility: .visible, presenting: pendingDeletion
      ) { row in
        Button("Delete review", role: .destructive) {
          inbox.remove(row)
          if current == row.id {
            current = nil
            text = ""
          }
        }
      }
      .alert(
        "TinySecLM",
        isPresented: Binding(get: { !inbox.errorText.isEmpty }, set: { _ in inbox.errorText = "" })
      ) {
        Button("OK") {}
      } message: {
        Text(inbox.errorText)
      }
  }
}
