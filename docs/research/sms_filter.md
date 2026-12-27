# Why I chose BERT-Small for incoming SMS

For the iOS message filter, I wanted to keep false alarms low and finish a check quickly even when the model had to load from scratch. I chose [BERT-Small](../../README.md#bert-small) for the beta. It flagged fewer ordinary texts than [Quick](../../README.md#quick) in my historical SMS test, and every timed check finished within the one-second budget I set. I kept [Qwen 1.5B](../../README.md#qwen-15b) for messages people explicitly share.

## How often did the models raise false alarms?

I tested all three models on the same 132 legitimate texts from the [UCI SMS collection](../../README.md#uci-sms). The [historical study](historical.md#results) excluded duplicates and training overlaps. This subset tells me how often the models interrupted ordinary conversations. It contains no phishing attempts.

| Model           | False alarms | False alarm rate |
| --------------- | -----------: | ---------------: |
| Quick           |    81 of 132 |            61.4% |
| BERT-Small INT8 |     2 of 132 |             1.5% |
| Qwen 1.5B Q6_K  |    65 of 132 |            49.2% |

On [SmishX](../../README.md#smishx), a separate collection with both phishing and legitimate texts, BERT-Small caught **164 of 170** phishing attempts but also flagged **50 of 69** legitimate messages. Qwen caught 160 and flagged 40 legitimate messages. That [second test](scam_transfer.md#results) is why I’m tracking false alarms during the beta. The research INT8 and iPhone Core ML versions of BERT-Small can disagree.

## Could the filter finish in time?

Quick took less than a millisecond on its first check in the [foreground iPhone trial](../decisions.md#005--keep-deep-review-available-on-iphone). Qwen took 2.02 seconds, already over my budget. It handled the [context challenge](context_challenge.md) best, so I use it when someone asks for a closer look.

The biggest improvement for BERT-Small came from running Core ML on the CPU. On my iPhone 16, I measured the time to the first prediction and the peak physical memory of the entire test process.

| BERT-Small configuration    | First prediction | Peak memory |
| --------------------------- | ---------------: | ----------: |
| Core ML default, one launch |         2,683 ms |     850 MiB |
| CPU only, three launches    |        93–156 ms |   24–25 MiB |

I then ran the CPU-only filter code in three fresh processes with 14 synthetic inputs each. **All 42 checks finished within one second.** The first check took 126–231 ms, subsequent checks took a median of 3.66 ms, and peak memory was 25 MiB.

These [timing tests](../decisions.md#sms-filter-timing) included creating the warning. They excluded startup by Messages and delivery of the notification. The one-second deadline is my own safeguard. I still need to verify performance with a [live SMS](../../apps/ios/README.md#testing-the-sms-filter).
