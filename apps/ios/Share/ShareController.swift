import SwiftUI
import UniformTypeIdentifiers

final class ShareController: UIViewController {
  override func viewDidLoad() {
    super.viewDidLoad()
    let host = UIHostingController(rootView: SharedCheck(context: extensionContext))
    addChild(host)
    host.view.frame = view.bounds
    host.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
    view.addSubview(host.view)
    host.didMove(toParent: self)
  }
}

struct SharedCheck: View {
  let context: NSExtensionContext?
  @State private var text = ""
  @State private var row: PhoneReview?
  @State private var errorText = ""
  @State private var retain = false
  @State private var busy = true
  @State private var copied = false
  @FocusState private var editing: Bool

  @MainActor func check() async {
    editing = false
    busy = true
    defer { busy = false }
    errorText = ""
    row = nil
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      errorText =
        "No readable message was shared. Select text in the original app or paste it above."
      return
    }
    do {
      row = try await measureScan(
        text, source: "Share", name: JointBertClassifier.title,
        classifier: JointBertClassifier.shared)
    } catch PhoneScanFailure.invalid {
      errorText =
        "BERT-Small could not classify this input. Edit the text or copy it for another model."
    } catch { errorText = error.localizedDescription }
  }

  var body: some View {
    NavigationStack {
      Form {
        Section("BERT-Small preview") {
          Text(
            "For Qwen, close this preview and choose Check with TinySecLM in the Share Sheet actions. Setup is in TinySecLM → Settings."
          ).font(.footnote)
          TextField(
            "Paste a message or URL",
            text: Binding(
              get: { text },
              set: {
                text = $0
                row = nil
                retain = false
                copied = false
                errorText = ""
              }), axis: .vertical
          ).lineLimit(2...6).focused($editing).disabled(busy)
          if busy {
            ProgressView("Checking on device")
          } else {
            if !errorText.isEmpty { Text(errorText) }
            Button("Check with BERT-Small") { Task { await check() } }
              .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
          }
        }
        if let row {
          ReviewCard(row: row) { answer in self.row?.phishing = answer }
          #if LOCAL_REVIEWS
            Text("Preview only. Ratings here are not saved.").font(.footnote)
          #else
            Toggle("Keep text for Qwen and training", isOn: $retain)
            Text("Save to Notifications. Text stays on this device unless you export it.").font(
              .footnote)
          #endif
        }
        Section("Try Qwen") {
          Button(copied ? "Copied for 2 minutes" : "Copy text for TinySecLM") {
            UIPasteboard.general.setItems(
              [[UTType.plainText.identifier: text]],
              options: [.localOnly: true, .expirationDate: Date().addingTimeInterval(120)])
            copied = true
            editing = false
          }.disabled(text.isEmpty || busy)
          Text(
            "Close this sheet, open TinySecLM, select a model in Check and paste the text. Copying replaces your clipboard on this device."
          ).font(.footnote)
        }
      }.scrollDismissesKeyboard(.interactively)
        .navigationTitle("TinySecLM").navigationBarTitleDisplayMode(.inline).toolbar {
          ToolbarItemGroup(placement: .keyboard) {
            Spacer()
            Button("Hide keyboard") { editing = false }
          }
          ToolbarItem(placement: .cancellationAction) {
            Button("Cancel") { context?.cancelRequest(withError: CocoaError(.userCancelled)) }
          }
          ToolbarItem(placement: .confirmationAction) {
            #if LOCAL_REVIEWS
              Button("Done") { context?.completeRequest(returningItems: nil) }
            #else
              Button("Save") {
                guard var row else { return }
                if retain { row.text = text }
                do {
                  try ReviewFiles.save(row)
                  context?.completeRequest(returningItems: nil)
                } catch { errorText = error.localizedDescription }
              }.disabled(row == nil)
            #endif
          }
        }
    }.task {
      text = await SharedMessageInput.read(context?.inputItems as? [NSExtensionItem] ?? []) ?? ""
      busy = false
    }
  }
}
