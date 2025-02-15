import pyaudio
import speechmatics
import sounddevice as sd
import numpy as np
from speechmatics.models import ConnectionSettings, TranscriptionConfig, AudioSettings
from speechmatics.client import WebsocketClient

# Your Speechmatics API key
API_KEY = "REDACTED"
LANGUAGE = "en"

# Audio settings - adjusted for better quality
CHUNK = 16384  # Increased for better context
FORMAT = pyaudio.paFloat32
CHANNELS = 2
RATE = 44100

class BlackHoleStream:
    def __init__(self):
        # Find BlackHole device
        devices = sd.query_devices()
        self.blackhole_device = None
        for i, device in enumerate(devices):
            if 'BlackHole 2ch' in device['name']:
                self.blackhole_device = i
                print(f"Found BlackHole at index {i}")
                break
        
        if self.blackhole_device is None:
            raise Exception("BlackHole 2ch not found!")

        # Initialize PyAudio stream from BlackHole
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            input_device_index=self.blackhole_device,
            frames_per_buffer=CHUNK
        )
        print("BlackHole audio capture initialized")

    def read(self, size=-1):
        try:
            data = self.stream.read(CHUNK, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.float32)
            audio_data = audio_data.reshape(-1, CHANNELS)
            
            # Improved audio processing
            mono_data = audio_data.mean(axis=1)
            # Normalize audio to reduce noise
            mono_data = np.clip(mono_data, -1.0, 1.0)
            return mono_data.tobytes()
        except Exception as e:
            print(f"Error reading from BlackHole: {e}")
            return b''

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()

def print_partial_transcript(msg):
    transcript = msg.get('metadata', {}).get('transcript', '').strip()
    if transcript and len(transcript) > 10:  # Only print longer phrases
        print(f"\rPartial: {transcript}", end='', flush=True)

def print_transcript(msg):
    transcript = msg.get('metadata', {}).get('transcript', '').strip()
    if transcript and len(transcript) > 10:  # Only print meaningful chunks
        print(f"\n[FINAL] {transcript}")
        print("-" * 80)

def main():
    ws = WebsocketClient(
        ConnectionSettings(
            url="wss://eu2.rt.speechmatics.com/v2",
            auth_token=API_KEY
        )
    )

    # Register handlers
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddPartialTranscript,
        event_handler=print_partial_transcript
    )
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddTranscript,
        event_handler=print_transcript
    )

    # Improved transcription config
    config = TranscriptionConfig(
        language=LANGUAGE,
        enable_partials=True,
        max_delay=5,  # Increased for better sentence completion
        operating_point="enhanced",  # Use enhanced model
        diarization="speaker",  # Enable speaker detection
        punctuation_overrides={
            "permitted_marks": [".", ",", "?", "!", "-"]
        },
        enable_entities=True  # Better entity recognition
    )

    # Optimized audio settings
    audio_settings = AudioSettings(
        sample_rate=RATE,
        chunk_size=CHUNK,
        encoding="pcm_f32le"
    )

    audio_stream = BlackHoleStream()
    
    print("Starting enhanced transcription from BlackHole... (Press Ctrl+C to stop)")
    print("=" * 80)
    
    try:
        ws.run_synchronously(audio_stream, config, audio_settings)
    except KeyboardInterrupt:
        print("\nTranscription stopped by user")
    except Exception as e:
        print(f"\nError occurred: {e}")
    finally:
        audio_stream.close()

if __name__ == "__main__":
    main() 