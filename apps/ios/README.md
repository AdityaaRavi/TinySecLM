# TinySecLM for iPhone

The native research client runs [Quick](../../README.md#quick), [BERT-Small](../../README.md#bert-small) and [Qwen2.5-1.5B-Instruct](../../README.md#qwen-15b) on the device. It uses neither the web API nor a hosted model. Check defaults to BERT-Small. Quick is available for manual comparisons only.

<p align="center">
  <img src="../../docs/pics/ios-share.png" width="30%" alt="Safari sharing a synthetic example from a local webpage via Check with TinySecLM">
  <img src="../../docs/pics/ios-check.png" width="30%" alt="A warning from Qwen on a synthetic account message">
  <img src="../../docs/pics/ios-history.png" width="30%" alt="Sample SMS alert with a masked fictional sender and no message body">
</p>

## Try the installed beta

1. In TinySecLM open **Settings → Add Share Sheet shortcut → Add Shortcut** once.
2. Select text in a compatible app, tap **Share**, then look below the app icons for **Check with TinySecLM**. Allow sharing if prompted. The shortcut brings the main app forward, selects Qwen and runs a check. Select the email body when possible. A shared link provides only its URL.
3. The **TinySecLM icon** in the app row opens the BERT-Small preview instead. It accepts text, attributed text, RTF and web URLs. Edit or paste missing content before checking. The optional Copy action replaces the local clipboard for up to two minutes. With local-only signing, the extension preview and its ratings are temporary.
4. For the SMS demo, use **Settings → Enable and send sample alert**. This checks a synthetic account warning with the same BERT-Small decision code as the extension, then requests a local notification. The simulator does not establish live SMS delivery.

On a device, enable the filter under **Settings → Apps → Messages**. The [filter](Filter/FilterController.swift) handles eligible unknown-sender queries, returns `.none` even on errors, and never stores the body. A warning includes at most the last four sender digits. iOS may suppress it. The app imports delivered alerts and supports corrections. Clearing an alert before import can lose it. The filter cannot see iMessage, email or message-open events. See [Apple’s filtering API](https://developer.apple.com/documentation/identitylookup/sms-and-mms-message-filtering).

### Testing the SMS filter

The [CPU-only benchmark](../../docs/decisions.md#sms-filter-timing) motivated a one-second response budget for this beta. The timer includes notification submission. If prediction finishes late, the extension skips the alert. It also skips empty input, messages over 8,192 UTF-8 bytes or 254 WordPieces, and inference errors. It never falls back to Quick or sends the text off-device. A missing alert tells you nothing about the safety of the message.

To test live delivery, authorize notifications with the sample above and select TinySecLM as the active filter. Use a separate number outside Contacts to send the following synthetic carrier SMS. Avoid iMessage and RCS for this check.

```text
Your bank account is locked. Verify immediately at https://example.invalid/secure
```

Look for **Possible phishing** with the sender’s last four digits. **Sample warning** comes from the in-app demo. Also try a benign control such as “Can you get some milk on your way home?” and confirm both messages arrive. An absent banner alone cannot distinguish an ineligible sender, a failed check or a suppressed notification.

## Collecting real examples offline

Use **Check with TinySecLM** in the Share Sheet actions or paste into Check. Choose **Phishing** or **Benign** for the actual message. Skip uncertain examples. The app compares your answer with the original prediction. To keep individual examples, tap **Save text for training** after rating or **Save text to label later** before leaving the result. Once a new message replaces unsaved text, its history entry has only the assessment.

For one-tap collection, enable **Settings → Save text when I rate**. It starts off. On the current result, turn off **Save text with this rating** before labeling anything sensitive. In **Notifications**, use **Training examples only** to inspect what will export. Change labels, clear a rating, forget the text or delete a review. Clearing a rating keeps any saved text for later review. Built-in Check samples, SMS alerts and unlabeled rows are excluded.

The app encrypts each private review with CryptoKit AES-256-GCM, including saved text, your label, the prediction and other metadata. The UUID filename, file size and filesystem timestamps remain visible. Files use complete iOS Data Protection. The random Keychain key is available only when unlocked and stays on this device. With App Groups enabled, the app and Share extension use the same group for both files and key. Losing the key makes encrypted history unreadable.

Open the updated app while unlocked to migrate existing history. The app replaces each valid JSON record atomically in place, keeping its original filename. If interrupted, reopen the app to resume. Once migration finishes, the reader rejects plaintext. Older builds cannot read encrypted history. Previously exported files remain unchanged.

1. Tap **Settings → Prepare USB export**. This writes a complete plaintext snapshot to the app’s Documents folder, separate from private history. No server or account is involved.
2. In Finder select the connected iPhone → Files → TinySecLM and drag `TinySecLM-feedback.jsonl` to a private, unsynced directory. Alternatively tap **AirDrop or share export** and choose your own Mac. Other share destinations may upload the file.
3. Tap **Remove export file** after copying. Changing a qualifying review also clears the phone snapshot. Copies elsewhere remain unchanged. Review history and the snapshot are excluded from backups. Deleting the app can erase the only copy.

Each export is a snapshot. Reconcile by review ID and honor corrections and deletions before training. Never concatenate successive exports blindly. The JSONL label is the human judgment and `flagged` is the original model decision.

<p align="center">
  <img src="../../docs/pics/ios-review.png" width="30%" alt="Saved synthetic example and editable rating">
  <img src="../../docs/pics/ios-export.png" width="30%" alt="Manual export settings">
</p>

The `phone-feedback-v1` JSONL includes ID, date, source, model and revision, original decision, human label, outcome, sender message and timing. This is a research intake format. Review consent, redact identifiers and check duplicates and held-out overlap before converting to [canonical examples](../../packages/core/src/tinyseclm_core/schemas.py). The planned [federated study](../../docs/research/federated_learning.md) is separate.

## Local build inputs

**A fresh clone lacks the model files.** For the mock web client see [Quick start](../../README.md#quick-start). For the full phone build, use macOS, Xcode (tested with 26.6), an iOS 17+ target and the repository's Python research environment. Run from the repo root. The checked-in Xcode project includes both extensions, tests and app resources.

| Required input under `artifacts/`                               | Preparation                                                                                                                                                                                                                                                                    |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ios-model/fast.bin`                                            | Run the Quick script below with the frozen 87,012-row [MeAJOR](../../README.md#meajor) training JSONL and [validation inputs and labels](../../docs/modal_validation.md#prepare-and-run). It expects the exact experiment layout documented in [train_fast.py](train_fast.py). |
| `models/qwen2_5_1_5b_attention_all28_nf4_merged_Q6_K_v1/`       | [Selected quantization](../../docs/quantization.md) with `attention_all28.Q6_K.gguf` and `LICENSE.base-model`.                                                                                                                                                                 |
| `ios/build-apple/llama.xcframework`                             | Download and verify the b9000 archive below.                                                                                                                                                                                                                                   |
| `joint-v1/small/vocab.txt` and `ios-model/JointSmall.mlpackage` | Follow the [joint experiment](../../docs/decisions.md#reproduction) with the [2022 SMS dataset](../../README.md#mishra-soni), then the Core ML steps below.                                                                                                                    |
| `ios-model/Check with TinySecLM.shortcut`                       | Sign the single-action shortcut locally with the same team and bundle ID as Xcode.                                                                                                                                                                                             |

Set `DEVELOPMENT_TEAM` to your ten-character Apple team ID. For a fork, set `TINYSEC_BUNDLE_ID` to a unique base identifier in the shell and the Xcode project build settings. Regenerate the signed shortcut whenever either changes. The project derives extension IDs and the optional App Group from this base.

```sh
.venv/bin/python apps/ios/train_fast.py
python3 scripts/phone_shortcut.py "${DEVELOPMENT_TEAM:?Set your Apple team ID}"
curl -fLsS https://github.com/ggml-org/llama.cpp/releases/download/b9000/llama-b9000-xcframework.zip -o artifacts/llama-b9000.zip
echo 'bb1e87e44543dd22dd9a9b344d529c3146e3f6a0364bef0570c407d5d69a3b0c  artifacts/llama-b9000.zip' | shasum -a 256 -c -
unzip -q artifacts/llama-b9000.zip -d artifacts/ios
```

The local Q6_K export and its license must be present under artifacts/models/qwen2_5_1_5b_attention_all28_nf4_merged_Q6_K_v1 as described in [quantization](../../docs/quantization.md). Its SHA-256 is aed696156f282e3783ecfac11a5875fc5916c474f24d6da9d5d5495b280fcc24. The app uses the frozen benchmark system turn, rendered phishing_binary_v1 user prompt and Qwen template, greedy decoding up to 128 tokens, and rejects inputs over 1,024 tokens. It escapes special-token delimiters in user text. Simulator runs on CPU. Test physical device memory and GPU activity in Instruments. CPU percentages are process averages per core and short samples are noisy. RAM is a snapshot, not peak usage.

## Quick experiment

Uses MeAJOR v2.0 (CC BY 4.0 per repository manifest), pinned 87,012-row train file and frozen email validation 15d25c77f4e10a4dcd1e. Lowercase ASCII alphanumeric runs map to binary features via a 16-bit rolling hash, with float32 logistic weights, intercept and zero logit threshold. No generation or tokenizer download. See artifacts/ios-model/metrics.json for runtime, seed and hashes. The script overwrites these local outputs on regeneration. Initial Python validation yielded 98.66% accuracy, phishing precision 99.03%, recall 98.28%, F1 0.9865, FPR 0.96%, FNR 1.72%, all rows scored. No protected test use. This is an email-specific baseline, with substantially more training examples than the prior adapter. No SMS quality or generalization claim. Non-ASCII-only messages without supported features return no decision.

See the [paired diagnostic](../../README.md#context-challenge) for examples of where word features fail.

## Joint BERT-Small and device timing

Prepare the [joint study](../../docs/decisions.md) checkpoint, then run from the repository root with the local Torch and Transformers environment. The converter uses a fixed 256-token graph and checks it against the frozen network before Core ML quantization. The phone uses a prototype English WordPiece tokenizer and rejects overlength text. The macOS parity check uses the reference tokenizer, so it does not check Swift tokenization.

```sh
uv pip install --target artifacts/phone-tools --no-deps coremltools==9.0 numpy==1.26.4 pyaml==26.7.0 attrs==26.1.0 cattrs==26.2.1 protobuf==7.37.1 packaging==26.4
PYTHONPATH=artifacts/phone-tools HF_HUB_OFFLINE=1 .venv/bin/python scripts/phone_bert.py
PYTHONPATH=artifacts/phone-tools HF_HUB_OFFLINE=1 .venv/bin/python scripts/phone_parity.py
```

The app target also requires artifacts/joint-v1/small/vocab.txt and artifacts/ios-model/JointSmall.mlpackage. Run with the Xcode launch argument `--timing-trial` for fixed in-memory probes. Remove it for normal use. Only the explicitly requested trial writes Library/Caches/timings.csv in the app container. Columns are model, iteration, sample index, milliseconds, CPU percent, resident MiB, thermal state and decision. Failure rows give the error instead of metrics. No personal text is used.

## Build and test

For local-only reviews, use the simulator command below. Replace the destination with an installed simulator. To exercise the shortcut test, install the signed shortcut in that simulator first. The test skips if the action is missing. Use a clean simulator containing only synthetic data. A test can request notification access and prepare a temporary export.

```sh
xcodebuild -project apps/ios/TinySecLM.xcodeproj -scheme TinySecLM \
  -destination 'platform=iOS Simulator,name=iPhone 17' \
  -derivedDataPath artifacts/ios-build -parallel-testing-enabled NO \
  CODE_SIGN_ENTITLEMENTS='' SWIFT_ACTIVE_COMPILATION_CONDITIONS='DEBUG LOCAL_REVIEWS' test
```

For hardware, sign all three executable targets with one team. Without App Groups, set `CODE_SIGN_ENTITLEMENTS` empty and add `LOCAL_REVIEWS` to Active Compilation Conditions for the app and extensions. This uses app-local Application Support. With App Groups, provision `group.<your base identifier>` for the app and Share extension. The preview can then save to shared review storage. Switching modes does not migrate history. Installation alone enables neither filter nor notifications.

The [app entry point](App/TinySecLMApp.swift) manages lifecycle, the [intent](App/CheckSharedMessageIntent.swift) queues shared text in memory, [PhoneHome](App/PhoneHome.swift) presents checks, and [ReviewInbox](App/ReviewInbox.swift) handles local alerts and reviews. [ReviewFiles](Shared/ReviewFiles.swift) stores records privately and [PhoneFeedbackTransfer](App/PhoneFeedbackTransfer.swift) prepares the explicit snapshot. The filter uses only [Decision.swift](Shared/Decision.swift) and [JointBert.swift](Shared/JointBert.swift) from Shared. Both extensions bundle the compiled Core ML model and vocabulary. Only the main app includes Quick and Qwen. The optional project generator `project.rb` uses xcodeproj 1.27.0 and regenerates project IDs.

[Physical-device measurements](../../docs/decisions.md#share-sheet-timing) use a release build. Simulator timing is CPU-only and can be much slower.
