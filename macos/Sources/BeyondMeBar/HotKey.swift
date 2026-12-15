import Carbon.HIToolbox
import Foundation

/// A system-wide keyboard shortcut (Option-Space by default).
///
/// Uses the Carbon hot-key API, which needs no accessibility permission:
/// the app only learns that its own shortcut was pressed, never other keys.
@MainActor
final class HotKey {
    private var reference: EventHotKeyRef?
    private var handlerReference: EventHandlerRef?
    private let action: @MainActor () -> Void

    init?(keyCode: Int = kVK_Space, modifiers: Int = optionKey, action: @escaping @MainActor () -> Void) {
        self.action = action
        var eventType = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let context = Unmanaged.passUnretained(self).toOpaque()
        let installed = InstallEventHandler(GetApplicationEventTarget(), { _, _, context in
            guard let context else { return noErr }
            let hotKey = Unmanaged<HotKey>.fromOpaque(context).takeUnretainedValue()
            MainActor.assumeIsolated { hotKey.action() }  // Carbon delivers events on the main thread
            return noErr
        }, 1, &eventType, context, &handlerReference)
        let id = EventHotKeyID(signature: OSType(0x42594E44), id: 1)  // "BYND"
        let registered = RegisterEventHotKey(UInt32(keyCode), UInt32(modifiers), id, GetApplicationEventTarget(),
                                             0, &reference)
        guard installed == noErr, registered == noErr else {
            if let handlerReference { RemoveEventHandler(handlerReference) }
            return nil
        }
    }

    func unregister() {
        if let reference { UnregisterEventHotKey(reference) }
        if let handlerReference { RemoveEventHandler(handlerReference) }
        reference = nil
        handlerReference = nil
    }
}
