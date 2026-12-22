import AVFoundation
import Capacitor
import UIKit

/// The few things of the phone that the game needs and no ready-made plugin offers. The other side is src/core/platform.js.
///
/// - keepAwake({ on }): the screen stays on during a ride
/// - event "quiet" { why: "call" | "headphones" }: stand still and be silent
/// - event "loud": the call is over
///
/// Which app may sound is decided in platform.js with navigator.audioSession.
@objc(DikHost)
public class DikHost: CAPPlugin, CAPBridgedPlugin {
    public let identifier = "DikHost"
    public let jsName = "DikHost"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "keepAwake", returnType: CAPPluginReturnPromise)
    ]

    override public func load() {
        let center = NotificationCenter.default
        center.addObserver(self, selector: #selector(interrupted(_:)), name: AVAudioSession.interruptionNotification, object: nil)
        center.addObserver(self, selector: #selector(routeChanged(_:)), name: AVAudioSession.routeChangeNotification, object: nil)
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    @objc func keepAwake(_ call: CAPPluginCall) {
        let on = call.getBool("on") ?? false
        DispatchQueue.main.async {
            UIApplication.shared.isIdleTimerDisabled = on
            call.resolve()
        }
    }

    // A phone call or an alarm
    @objc private func interrupted(_ note: Notification) {
        guard let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
        if type == .began {
            notifyListeners("quiet", data: ["why": "call"])
        } else {
            notifyListeners("loud", data: [:])
        }
    }

    // Headphones pulled out: the music must not go on through the loudspeaker
    @objc private func routeChanged(_ note: Notification) {
        guard let raw = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
              AVAudioSession.RouteChangeReason(rawValue: raw) == .oldDeviceUnavailable else { return }
        notifyListeners("quiet", data: ["why": "headphones"])
    }
}

/// The view of the game. Plugins that live in the app itself have to be handed to the bridge here.
class GameViewController: CAPBridgeViewController {
    override func capacitorDidLoad() {
        bridge?.registerPluginInstance(DikHost())
    }

    // A swipe from the lower edge must be made twice, so that nobody leaves the game while steering
    override var preferredScreenEdgesDeferringSystemGestures: UIRectEdge { .bottom }
}
