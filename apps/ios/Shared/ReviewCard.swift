import SwiftUI

struct ReviewCard: View {
  let row: PhoneReview
  var askForLabel = false
  let rate: (Bool) -> Void
  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      Label(
        row.flagged ? "Possible phishing" : "No warning signs detected",
        systemImage: row.flagged ? "exclamationmark.triangle.fill" : "shield"
      )
      .font(.headline).foregroundStyle(row.flagged ? Color.orange : .teal)
      Text(
        row.flagged
          ? "Verify the sender independently before acting."
          : "The model can miss scams. Check sensitive requests independently."
      ).font(.subheadline)
      Text(row.model).font(.caption.bold())
      if let ms = row.elapsedMS {
        Text(
          String(
            format: "%.2f ms  ·  CPU %.0f%%  ·  RAM %.0f MiB", ms, row.cpuPercent ?? 0,
            row.memoryMB ?? 0)
        ).font(.caption.monospacedDigit())
      }
      Text(row.outcome ?? "How did it do?").font(.caption).foregroundStyle(.secondary)
      if askForLabel {
        Text("What was this message?").font(.subheadline.bold())
        HStack {
          ForEach([true, false], id: \.self) { phishing in
            Button(phishing ? "Phishing" : "Benign") { rate(phishing) }
              .buttonStyle(.bordered).tint(row.phishing == phishing ? .green : .blue)
          }
        }
      } else {
        HStack {
          ForEach([true, false], id: \.self) { correct in
            let verdict = correct == row.flagged
            Button(
              correct
                ? (row.flagged ? "True positive" : "True negative")
                : (row.flagged ? "False positive" : "False negative")
            ) { rate(verdict) }
            .buttonStyle(.bordered).tint(row.phishing == verdict ? .green : .blue)
          }
        }
      }
    }.frame(maxWidth: .infinity, alignment: .leading)
  }
}
