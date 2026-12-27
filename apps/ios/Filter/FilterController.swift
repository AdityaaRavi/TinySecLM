import IdentityLookup

final class FilterController: ILMessageFilterExtension, ILMessageFilterQueryHandling {
  func handle(
    _ queryRequest: ILMessageFilterQueryRequest, context: ILMessageFilterExtensionContext,
    completion: @escaping (ILMessageFilterQueryResponse) -> Void
  ) {
    SMSFilterCheck.run(text: queryRequest.messageBody, sender: queryRequest.sender) {
      let response = ILMessageFilterQueryResponse()
      response.action = .none
      completion(response)
    }
  }
}
