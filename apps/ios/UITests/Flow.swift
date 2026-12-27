import XCTest

final class PhoneFlowTests: XCTestCase {
  func testInstalledShareShortcut() throws {
    #if targetEnvironment(simulator)
      let app = XCUIApplication()
      app.launchArguments = ["--synthetic-demo", "-saveRatedText", "NO"]
      app.launch()
      sleep(2)
      app.buttons["Share sample"].coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)).tap()
      sleep(2)
      app.swipeUp()
      let action = app.descendants(matching: .any).matching(
        NSPredicate(format: "label CONTAINS[c] 'Check with TinySecLM'")
      ).firstMatch
      guard action.waitForExistence(timeout: 4) else {
        throw XCTSkip("Install the signed shortcut in Simulator first.")
      }
      action.tap()
      let system = XCUIApplication(bundleIdentifier: "com.apple.springboard")
      let allow = system.buttons["Allow"].firstMatch
      if allow.waitForExistence(timeout: 10),
        system.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Check with TinySecLM'"))
          .firstMatch.exists
      {
        allow.tap()
      }
      XCTAssertTrue(app.staticTexts["How did it do?"].waitForExistence(timeout: 90))
      XCTAssertTrue(app.buttons["Qwen 1.5B"].firstMatch.isSelected)
      sleep(2)
      app.swipeUp()
      app.buttons["Phishing"].firstMatch.tap()
      sleep(1)
      app.buttons["Save text for training"].tap()
      sleep(2)
      app.tabBars.buttons["Notifications"].tap()
      sleep(2)
      app.tabBars.buttons["Settings"].tap()
      sleep(2)
      app.swipeUp()
      sleep(2)
      app.buttons["Enable and send sample alert"].tap()
      let notification = system.alerts.containing(
        .staticText, identifier: "“TinySecLM” Would Like to Send You Notifications"
      ).firstMatch
      if notification.waitForExistence(timeout: 2) { notification.buttons["Allow"].tap() }
      sleep(3)
      app.tabBars.buttons["Notifications"].tap()
      XCTAssertTrue(
        app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH[c] 'Sample'")).firstMatch
          .waitForExistence(timeout: 4))
      sleep(2)
    #else
      throw XCTSkip("Simulator only")
    #endif
  }

  func testSetupButton() {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Settings"].tap()
    app.buttons["Add Share Sheet shortcut"].tap()
    let shortcuts = XCUIApplication(bundleIdentifier: "com.apple.shortcuts")
    XCTAssertTrue(shortcuts.wait(for: .runningForeground, timeout: 5))
  }

  func testIntent() {
    let app = XCUIApplication()
    app.launchArguments = ["--test-share-intent", "-saveRatedText", "YES"]
    app.launch()
    XCTAssertTrue(app.buttons["Qwen 1.5B"].firstMatch.waitForExistence(timeout: 8))
    XCTAssertTrue(app.buttons["Qwen 1.5B"].firstMatch.isSelected)
    XCTAssertTrue(app.staticTexts["How did it do?"].waitForExistence(timeout: 90))
    // Scroll the rating controls clear of the tab bar once the result appears.
    app.swipeUp()
    app.buttons["Phishing"].firstMatch.tap()
    XCTAssertTrue(app.staticTexts["Saved for training on this iPhone"].waitForExistence(timeout: 3))
    app.terminate()
    app.launchArguments = []
    app.launch()
    app.tabBars.buttons["Notifications"].tap()
    XCTAssertTrue(
      app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH[c] 'Share ·'")).firstMatch
        .waitForExistence(timeout: 5))
    XCTAssertTrue(
      app.staticTexts["Your rent is due! Please pay using a gift card"].firstMatch.exists)
    XCTAssertTrue(app.staticTexts["True positive"].firstMatch.exists)
    app.buttons["Clear rating"].firstMatch.tap()
    XCTAssertTrue(
      app.staticTexts["Text saved · awaiting label"].firstMatch.waitForExistence(timeout: 3))
    app.buttons["Forget message text"].firstMatch.tap()
  }

  func testLocalFeedback() {
    let app = XCUIApplication()
    app.launchArguments = ["-saveRatedText", "NO"]
    app.launch()
    let field = app.descendants(matching: .any)["messageInput"].firstMatch
    field.tap()
    field.typeText("Synthetic feedback example")
    app.buttons["Check message"].tap()
    XCTAssertTrue(app.buttons["Benign"].waitForExistence(timeout: 5))
    app.buttons["Benign"].tap()
    app.buttons["Save text for training"].tap()
    XCTAssertTrue(app.staticTexts["Saved for training on this iPhone"].waitForExistence(timeout: 3))
    app.tabBars.buttons["Settings"].tap()
    app.buttons["Prepare USB export"].tap()
    XCTAssertTrue(app.buttons["Remove export file"].waitForExistence(timeout: 3))
    app.tabBars.buttons["Check"].tap()
    app.buttons["Phishing"].tap()
    app.tabBars.buttons["Settings"].tap()
    XCTAssertFalse(app.buttons["Remove export file"].exists)
    app.tabBars.buttons["Check"].tap()
    app.buttons["Forget message text"].tap()
    XCTAssertTrue(app.buttons["Save text for training"].waitForExistence(timeout: 3))
  }

  func testDismissKeyboard() {
    let app = XCUIApplication()
    app.launch()
    let field = app.descendants(matching: .any)["messageInput"].firstMatch
    field.tap()
    field.typeText("Test message")
    let keyboard = app.keyboards.firstMatch
    XCTAssertTrue(keyboard.waitForExistence(timeout: 3))
    app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Checks run'")).firstMatch.tap()
    XCTAssertTrue(keyboard.waitForNonExistence(timeout: 3))
    field.tap()
    XCTAssertTrue(keyboard.waitForExistence(timeout: 3))
    app.buttons["Check message"].tap()
    XCTAssertTrue(keyboard.waitForNonExistence(timeout: 3))
    XCTAssertTrue(app.staticTexts["How did it do?"].waitForExistence(timeout: 3))
  }
  func testCheckAndReview() {
    let app = XCUIApplication()
    app.launch()
    app.buttons["Account warning"].tap()
    app.buttons["Check message"].tap()
    let positive = app.staticTexts["Possible phishing"].waitForExistence(timeout: 3)
    let button = positive ? "False positive" : "False negative"
    app.buttons[positive ? "Benign" : "Phishing"].firstMatch.tap()
    app.tabBars.buttons["Notifications"].tap()
    XCTAssertTrue(app.staticTexts[button].firstMatch.waitForExistence(timeout: 3))
    app.tabBars.buttons["Settings"].tap()
    app.swipeUp()
    app.buttons["Enable and send sample alert"].tap()
    let spring = XCUIApplication(bundleIdentifier: "com.apple.springboard")
    if spring.buttons["Allow"].waitForExistence(timeout: 2) { spring.buttons["Allow"].tap() }
    app.tabBars.buttons["Notifications"].tap()
    XCTAssertTrue(
      app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH[c] 'Sample'")).firstMatch
        .waitForExistence(timeout: 5))
  }
  func testShare() {
    let app = XCUIApplication()
    app.launch()
    app.buttons["Share sample"].coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)).tap()
    let link = app.descendants(matching: .any).matching(NSPredicate(format: "label == 'TinySecLM'"))
      .firstMatch
    if !link.waitForExistence(timeout: 4) {
      let more = app.buttons["More"].firstMatch
      if more.exists { more.tap() }
    }
    guard link.waitForExistence(timeout: 3) else {
      XCTFail("Share missing")
      return
    }
    link.tap()
    XCTAssertTrue(app.buttons["Check with BERT-Small"].waitForExistence(timeout: 5))
    app.buttons["Check with BERT-Small"].tap()
    // The preview currently misses this synthetic password request.
    XCTAssertTrue(app.buttons["False negative"].firstMatch.waitForExistence(timeout: 5))
    app.buttons["False negative"].firstMatch.tap()
    #if LOCAL_REVIEWS
      XCTAssertTrue(app.buttons["Copy text for TinySecLM"].exists)
      app.buttons["Done"].tap()
      XCTAssertTrue(app.buttons["Share sample"].waitForExistence(timeout: 4))
    #else
      app.switches["Keep text for Qwen and training"].firstMatch.coordinate(
        withNormalizedOffset: CGVector(dx: 0.9, dy: 0.5)
      ).tap()
      app.buttons["Save"].tap()
      app.tabBars.buttons["Notifications"].tap()
      XCTAssertTrue(
        app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH[c] 'Share'")).firstMatch
          .waitForExistence(timeout: 4))
      XCTAssertTrue(app.buttons["Check again with Qwen"].firstMatch.waitForExistence(timeout: 3))
      XCTAssertTrue(app.staticTexts["False negative"].firstMatch.exists)
    #endif
  }
}
