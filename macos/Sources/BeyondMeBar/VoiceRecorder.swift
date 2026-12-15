import AVFoundation
import Foundation

/// Records a spoken question as 16 kHz mono WAV (what whisper.cpp reads directly)
/// into a private temporary file. The file is deleted after it was turned into text.
@MainActor
final class VoiceRecorder {
    enum Problem: Error, CustomStringConvertible {
        case denied
        case failed(String)

        var description: String {
            switch self {
            case .denied:
                return "Microphone access is off. Allow it in System Settings > Privacy & Security > Microphone."
            case .failed(let text): return "Recording failed: \(text)"
            }
        }
    }

    private var recorder: AVAudioRecorder?
    static let maxSeconds: TimeInterval = 120

    var isRecording: Bool { recorder?.isRecording == true }

    func start() async throws {
        guard await AVAudioApplication.requestRecordPermission() else { throw Problem.denied }
        let folder = FileManager.default.temporaryDirectory.appending(path: "BeyondMe", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let file = folder.appending(path: "recording-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16_000, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
        ]
        do {
            let recorder = try AVAudioRecorder(url: file, settings: settings)
            guard recorder.record(forDuration: Self.maxSeconds) else { throw Problem.failed("could not start") }
            self.recorder = recorder
        } catch let problem as Problem {
            throw problem
        } catch {
            throw Problem.failed(error.localizedDescription)
        }
    }

    /// Stops and returns the recording (nil when nothing was recorded).
    func stop() -> URL? {
        guard let recorder else { return nil }
        recorder.stop()
        self.recorder = nil
        return recorder.url
    }
}
