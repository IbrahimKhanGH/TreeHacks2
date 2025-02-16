import pyaudio
import speechmatics
import sounddevice as sd
import numpy as np
from gtts import gTTS
import io
from speechmatics.models import ConnectionSettings, TranscriptionConfig, AudioSettings
from speechmatics.client import WebsocketClient
from pydub import AudioSegment
from ai_handler import ConversationBuffer
from dotenv import load_dotenv
import os
import asyncio
import time

# Load environment variables
load_dotenv()

# API Configuration
API_KEY = os.getenv('SPEECHMATICS_API_KEY')
LANGUAGE = "en"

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
        """
        Sets up the input stream from BlackHole 2ch.
        Used to capture audio from the computer/call.
        """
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
        """
        Sets up the output stream to the Aggregate Device.
        Used to play TTS responses through the glasses.
        """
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
        """
        Plays a test notification sound to verify audio output is working.
        """
        try:
            print("\nPlaying test sound...")
            
            # Load and process audio
            audio = AudioSegment.from_mp3("notification.mp3")
            audio = audio.set_frame_rate(RATE)
            audio = audio.set_channels(CHANNELS)
            audio = audio.set_sample_width(4)  # 32-bit float
            
            # Reduce volume and add fades
            audio = audio - 30  # Reduce by 30dB
            audio = audio.fade_in(50).fade_out(50)
            
            # Normalize to prevent clipping
            normalized = np.array(audio.get_array_of_samples()).astype(np.float32)
            normalized = normalized / np.max(np.abs(normalized))
            
            self.output_stream.write(normalized.tobytes())
            print("Test sound played through Aggregate Device.")
            
        except Exception as e:
            print(f"Error playing test sound: {e}")

    def speak(self, text):
        """
        Converts text to speech and plays it through the output device.
        
        Args:
            text (str): The text to speak
        """
        try:
            print(f"\n[SPEAKING] {text}")
            tts = gTTS(text=text, lang='en')
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            
            # Process TTS audio
            audio = AudioSegment.from_mp3(fp)
            audio = audio.set_frame_rate(RATE)
            audio = audio.set_channels(CHANNELS)
            audio = audio.set_sample_width(4)
            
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
        """Cleanly closes all audio streams"""
        self.input_stream.stop_stream()
        self.input_stream.close()
        self.output_stream.stop_stream()
        self.output_stream.close()
        self.p.terminate()

    def read(self, size=-1):
        """
        Reads audio data from the input stream.
        Required by Speechmatics for audio capture.
        
        Args:
            size (int): Number of frames to read (not used)
            
        Returns:
            bytes: Raw audio data
        """
        try:
            data = self.input_stream.read(CHUNK, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.float32)
            
            # Add debug logging
            if np.max(np.abs(audio_data)) > 0.01:  # Check if there's significant audio
                print("Receiving audio input...")
            
            return audio_data.tobytes()
        except Exception as e:
            print(f"Error reading from input stream: {e}")
            return b''

    async def start_greeting(self, conversation):
        """
        Plays an AI-generated greeting based on conversation context
        """
        try:
            print("\nGenerating conversation starter...")
            # Use start_conversation instead of generate_opening
            await conversation.start_conversation()
        except Exception as e:
            print(f"Error generating greeting: {e}")

def print_transcript(msg, audio_system, conversation):
    # Check if this is a final transcript
    is_final = msg.get('message') == 'AddTranscript'
    
    # Get results array
    results = msg.get('results', [])
    metadata = msg.get('metadata', {})
    transcript = metadata.get('transcript', '').strip()
    
    if not transcript:
        return
        
    # Get speaker from the first word's alternatives
    speaker = 'UU'
    if results and results[0].get('alternatives'):
        speaker = results[0]['alternatives'][0].get('speaker', 'UU')
    
    # Handle partial transcripts
    if not is_final:
        # Only print new partials if they're significantly different
        if hasattr(print_transcript, 'last_partial') and transcript.startswith(print_transcript.last_partial):
            return
        print_transcript.last_partial = transcript
        print(f"\nPartial: {transcript}")
        return
        
    # Reset partial tracking on finals
    print_transcript.last_partial = ""
    
    # For final transcripts, process each word to ensure correct speaker
    final_text = transcript
    if results:
        # Get speaker from the last word (more accurate for the complete phrase)
        speaker = results[-1]['alternatives'][0].get('speaker', 'UU')
        
    # Print finals with speaker info
    print(f"\n[FINAL] [{speaker}] {final_text}")
    
    # Process finals for AI analysis
    if speaker != 'UU':  # Only process if we have a valid speaker
        conversation.add_final(final_text, speaker)

def main():
    """Main program entry point"""
    # Get conversation context
    goal = input("What's your goal for this conversation? ")
    audience = input("Who will you be speaking with? (e.g., interviewer, client, friend): ")
    
    # Initialize audio and conversation systems
    audio_system = AudioSystem()
    conversation = ConversationBuffer(goal=goal, audience=audience, audio_system=audio_system)
    
    # Generate and play opening message before starting transcription
    print("\nGenerating opening message...")
    asyncio.run(conversation.start_conversation())
    
    # Setup Speechmatics client
    ws = WebsocketClient(
        ConnectionSettings(
            url="wss://eu2.rt.speechmatics.com/v2",
            auth_token=API_KEY
        )
    )

    # Add event handlers for transcription
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddPartialTranscript,
        event_handler=lambda msg: print_transcript(msg, audio_system, conversation)
    )
    
    ws.add_event_handler(
        event_name=speechmatics.models.ServerMessageType.AddTranscript,
        event_handler=lambda msg: print_transcript(msg, audio_system, conversation)
    )

    # Configure transcription settings
    config = TranscriptionConfig(
        language=LANGUAGE,
        enable_partials=True,
        max_delay=1.0,
        operating_point="enhanced",
        diarization="speaker",
        speaker_diarization_config={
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