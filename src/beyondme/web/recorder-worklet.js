// Collects microphone samples for voice input. Runs in the browser's audio thread;
// the samples go only to the BeyondMe page, which sends them to the local server.
class BeyondMeRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor("beyondme-recorder", BeyondMeRecorder);
