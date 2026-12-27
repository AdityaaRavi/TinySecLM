import IdentityLookup
import UserNotifications

final class FilterController: ILMessageFilterExtension, ILMessageFilterQueryHandling {
  func handle(
    _ queryRequest: ILMessageFilterQueryRequest, context: ILMessageFilterExtensionContext,
    completion: @escaping (ILMessageFilterQueryResponse) -> Void
  ) {
    let response = ILMessageFilterQueryResponse()
    response.action = .none
    guard
      let request = PhoneAlerts.warning(for: queryRequest.messageBody, sender: queryRequest.sender)
    else {
      completion(response)
      return
    }
    // No shared container, message body or network. Delivery depends on iOS.
    UNUserNotificationCenter.current().add(request) { _ in completion(response) }
  }
}
