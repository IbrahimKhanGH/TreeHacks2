import pyaudio
import speechmatics
from speechmatics.models import ConnectionSettings, TranscriptionConfig, AudioSettings
from speechmatics.client import WebsocketClient

# Your Speechmatics API key
API_KEY = "REDACTED"
LANGUAGE = "en"

# Audio settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

class MicrophoneStream:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK
        )
        print("Microphone initialized")

    def read(self, size=-1):
        try:
            data = self.stream.read(CHUNK, exception_on_overflow=False)
            return data
        except Exception as e:
            print(f"Error reading from stream: {e}")
            return b''

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()

def print_partial_transcript(msg):
    transcript = msg.get('metadata', {}).get('transcript', '').strip()
    if transcript:
        print(f"\rPartial: {transcript}", end='', flush=True)

def print_transcript(msg):
    transcript = msg.get('metadata', {}).get('transcript', '').strip()
    if transcript:
        print(f"\nFinal: {transcript}")

def main():
    # Create a websocket client
    ws = WebsocketClient(
        ConnectionSettings(
            url="wss://eu2.rt.speechmatics.com/v2",
            auth_token=API_KEY
        )
    )

    # Register the event handlers
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddPartialTranscript,
        event_handler=print_partial_transcript
    )
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddTranscript,
        event_handler=print_transcript
    )

    # Configure transcription
    config = TranscriptionConfig(
        language=LANGUAGE,
        enable_partials=True,
        max_delay=1
    )

    # Create audio settings with correct parameters
    audio_settings = AudioSettings(
        sample_rate=RATE,
        chunk_size=CHUNK,
        encoding="pcm_s16le"  # Removed invalid 'channels' parameter
    )

    # Create microphone stream
    mic_stream = MicrophoneStream()

    print("Starting transcription... (Press Ctrl+C to stop)")
    print("Speak into your microphone:")
    
    try:
        ws.run_synchronously(mic_stream, config, audio_settings)
    except KeyboardInterrupt:
        print("\nTranscription stopped by user")
    except Exception as e:
        print(f"\nError occurred: {e}")
        if "401" in str(e):
            print("Authentication failed. Please check your API key.")
        elif "H.264" in str(e):
            print("Audio format error. Trying to adjust settings...")
    finally:
        mic_stream.close()

if __name__ == "__main__":
    main() 