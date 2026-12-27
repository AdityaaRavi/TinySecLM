import Foundation

func measureScan(
  _ text: String, source: String, name: String, classifier: any PhoneClassifierInterface
) async throws -> PhoneReview {
  guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
    throw PhoneScanFailure.invalid
  }
  let start = ProcessInfo.processInfo.systemUptime
  let cpu = clock()
  let result = try await classifier.predict(text)
  let elapsed = max(0.000001, ProcessInfo.processInfo.systemUptime - start)
  let percent = Double(clock() - cpu) / Double(CLOCKS_PER_SEC) / elapsed * 100
  var stats = mach_task_basic_info()
  var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: stats) / 4)
  let status = withUnsafeMutablePointer(to: &stats) { ptr in
    ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
    }
  }
  return PhoneReview(
    source: source, model: name, revision: result.version, flagged: result.flagged,
    elapsedMS: elapsed * 1000,
    memoryMB: status == KERN_SUCCESS ? Double(stats.resident_size) / 1_048_576 : nil,
    cpuPercent: percent)
}
