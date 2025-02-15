import pyaudio
import speechmatics
import sounddevice as sd
import numpy as np
from gtts import gTTS
import io
from speechmatics.models import ConnectionSettings, TranscriptionConfig, AudioSettings
from speechmatics.client import WebsocketClient
from pydub import AudioSegment

# Your Speechmatics API key
API_KEY = "REDACTED"
LANGUAGE = "en"

# Audio settings
CHUNK = 4096  # Smaller chunk size for better stability
FORMAT = pyaudio.paFloat32
CHANNELS = 1  # Mono output
RATE = 48000  # Standard sample rate

class AudioSystem:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        
        # List all audio devices
        print("\nAvailable Audio Devices:")
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            print(f"{i}: {device['name']} (in={device['max_input_channels']}, out={device['max_output_channels']})")
        
        self.input_stream = self.setup_input()
        self.output_stream = self.setup_output()
        
        print("\nAudio system initialized")
        
        # Play test sound
        self.play_test_sound()

    def setup_input(self):
        # Find BlackHole 2ch for input
        devices = sd.query_devices()
        blackhole_2ch = None
        for i, device in enumerate(devices):
            if 'BlackHole 2ch' in device['name']:
                blackhole_2ch = i
                print(f"Found BlackHole 2ch (input) at index {i}")
                break
        
        if blackhole_2ch is None:
            raise Exception("BlackHole 2ch not found!")

        return self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            input_device_index=blackhole_2ch,
            frames_per_buffer=CHUNK
        )

    def setup_output(self):
        # Find Aggregate Device for output
        devices = sd.query_devices()
        aggregate_device = None
        for i, device in enumerate(devices):
            if 'TreeHacks Audio' in device['name']:
                aggregate_device = i
                print(f"Found Aggregate Device (output) at index {i}")
                break
        
        if aggregate_device is None:
            raise Exception("Aggregate Device not found!")

        # Verify device settings
        device_info = self.p.get_device_info_by_index(aggregate_device)
        print(f"\nOutput device info: {device_info}")
        
        return self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            output=True,
            output_device_index=aggregate_device,
            frames_per_buffer=CHUNK
        )

    def read(self, size=-1):
        try:
            data = self.input_stream.read(CHUNK, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.float32)
            audio_data = audio_data.reshape(-1, CHANNELS)
            mono_data = audio_data.mean(axis=1)
            mono_data = np.clip(mono_data, -1.0, 1.0)
            return mono_data.tobytes()
        except Exception as e:
            print(f"Error reading audio: {e}")
            return b''

    def play_test_sound(self):
        try:
            print("\nPlaying test sound...")
            
            # Load and process audio carefully
            audio = AudioSegment.from_mp3("goofy-ahh-car-horn-sound-effect.mp3")
            
            # Convert to exact specifications
            audio = audio.set_frame_rate(RATE)
            audio = audio.set_channels(CHANNELS)
            audio = audio.set_sample_width(4)  # 32-bit float
            
            # Reduce volume significantly
            audio = audio - 30  # Reduce by 30dB
            
            # Add fades and padding
            audio = AudioSegment.silent(duration=100) + audio.fade_in(50).fade_out(50)
            
            # Normalize to prevent clipping
            normalized = np.array(audio.get_array_of_samples()).astype(np.float32)
            normalized = normalized / np.max(np.abs(normalized))
            
            print("Playing through Aggregate Device...")
            self.output_stream.write(normalized.tobytes())
            
        except Exception as e:
            print(f"Error playing test sound: {e}")

    def speak(self, text):
        try:
            print(f"\n[SPEAKING] {text}")
            tts = gTTS(text=text, lang='en')
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            
            # Process TTS audio carefully
            audio = AudioSegment.from_mp3(fp)
            audio = audio.set_frame_rate(RATE)
            audio = audio.set_channels(CHANNELS)
            audio = audio.set_sample_width(4)  # 32-bit float
            
            # Reduce volume and add fades
            audio = audio - 30
            audio = audio.fade_in(50).fade_out(50)
            
            # Normalize
            normalized = np.array(audio.get_array_of_samples()).astype(np.float32)
            normalized = normalized / np.max(np.abs(normalized))
            
            self.output_stream.write(normalized.tobytes())
            
        except Exception as e:
            print(f"Error speaking: {e}")

    def close(self):
        self.input_stream.stop_stream()
        self.input_stream.close()
        self.output_stream.stop_stream()
        self.output_stream.close()
        self.p.terminate()

def print_transcript(msg, audio_system):
    metadata = msg.get('metadata', {})
    transcript = metadata.get('transcript', '').strip()
    speaker = metadata.get('speaker', '')
    
    if transcript:
        # Format speaker label if available
        speaker_label = f"[SPEAKER {speaker}]" if speaker else "[FINAL]"
        print(f"\n{speaker_label} {transcript}")
        
        # Trigger detection
        if "assistant" in transcript.lower():
            response = "I heard you! How can I help?"
            audio_system.speak(response)

def main():
    audio_system = AudioSystem()
    
    ws = WebsocketClient(
        ConnectionSettings(
            url="wss://eu2.rt.speechmatics.com/v2",
            auth_token=API_KEY
        )
    )

    # Event handlers with speaker detection
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddPartialTranscript,
        event_handler=lambda msg: print(
            f"\rPartial: {msg.get('metadata', {}).get('transcript', '')}", 
            end='', 
            flush=True
        )
    )
    
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddTranscript,
        event_handler=lambda msg: print_transcript(msg, audio_system)
    )

    # Configuration with speaker diarization
    config = TranscriptionConfig(
        language=LANGUAGE,
        enable_partials=True,
        max_delay=2,
        operating_point="enhanced",
        diarization="speaker",  # Enable speaker detection
        diarization_config={
            "min_speakers": 1,
            "max_speakers": 2
        }
    )

    audio_settings = AudioSettings(
        sample_rate=RATE,
        chunk_size=CHUNK,
        encoding="pcm_f32le"
    )
    
    print("\nStarting transcription... (Press Ctrl+C to stop)")
    print("Say 'Hey Assistant' to trigger a response!")
    print("=" * 50)
    
    try:
        ws.run_synchronously(audio_system, config, audio_settings)
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        audio_system.close()

if __name__ == "__main__":
    main() 