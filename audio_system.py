import pyaudio
import sounddevice as sd
import numpy as np
from gtts import gTTS
import io
from pydub import AudioSegment

# Audio Configuration Constants
CHUNK = 512      # Buffer size for audio processing
FORMAT = pyaudio.paFloat32  # 32-bit float audio format
CHANNELS = 1      # Mono audio
RATE = 48000      # Sample rate in Hz

class AudioSystem:
    """
    Handles all audio input/output operations including:
    - Capturing audio from BlackHole 2ch
    - Playing audio through Aggregate Device
    - Processing and normalizing audio data
    """
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self._list_available_devices()
        self.input_stream = self.setup_input()
        self.output_stream = self.setup_output()
        print("\nAudio system initialized")

    def _list_available_devices(self):
        """Lists all available audio devices for debugging"""
        print("\nAvailable Audio Devices:")
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            print(f"{i}: {device['name']} (in={device['max_input_channels']}, out={device['max_output_channels']})")

    def setup_input(self):
        """Sets up the input stream from BlackHole 2ch"""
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
        """Sets up the output stream to the Aggregate Device"""
        devices = sd.query_devices()
        aggregate_device = None
        for i, device in enumerate(devices):
            if 'TreeHacks Audio' in device['name']:
                aggregate_device = i
                print(f"Found Aggregate Device (output) at index {i}")
                break
        
        if aggregate_device is None:
            raise Exception("Aggregate Device not found! Please set it up in Audio MIDI Setup.")

        return self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            output=True,
            output_device_index=aggregate_device,
            frames_per_buffer=CHUNK
        )

    def play_test_sound(self):
        """Plays a test notification sound"""
        try:
            print("\nPlaying test sound...")
            audio = AudioSegment.from_mp3("notification.mp3")
            audio = self._process_audio(audio)
            self.output_stream.write(audio.tobytes())
            print("Test sound played through Aggregate Device.")
        except Exception as e:
            print(f"Error playing test sound: {e}")

    def speak(self, text):
        """Converts text to speech and plays it"""
        try:
            print(f"\n[SPEAKING] {text}")
            tts = gTTS(text=text, lang='en')
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            
            audio = AudioSegment.from_mp3(fp)
            audio = self._process_audio(audio)
            self.output_stream.write(audio.tobytes())
        except Exception as e:
            print(f"Error speaking: {e}")

    def _process_audio(self, audio):
        """Process audio for output"""
        audio = audio.set_frame_rate(RATE)
        audio = audio.set_channels(CHANNELS)
        audio = audio.set_sample_width(4)
        audio = audio - 30  # Reduce volume
        audio = audio.fade_in(50).fade_out(50)
        
        normalized = np.array(audio.get_array_of_samples()).astype(np.float32)
        normalized = normalized / np.max(np.abs(normalized))
        return normalized

    def read(self, size=-1):
        """Reads audio data from the input stream"""
        try:
            data = self.input_stream.read(CHUNK, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.float32)
            
            if np.max(np.abs(audio_data)) > 0.01:
                print("Receiving audio input...")
            
            return audio_data.tobytes()
        except Exception as e:
            print(f"Error reading from input stream: {e}")
            return b''

    def close(self):
        """Cleanly closes all audio streams"""
        self.input_stream.stop_stream()
        self.input_stream.close()
        self.output_stream.stop_stream()
        self.output_stream.close()
        self.p.terminate()