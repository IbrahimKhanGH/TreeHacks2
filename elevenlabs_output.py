import os
import io
import numpy as np
from pydub import AudioSegment
from elevenlabs.client import ElevenLabs

class ElevenLabsOutput:
    """
    Handles text-to-speech conversion using ElevenLabs.
    """
    def __init__(self):
        self.api_key = os.getenv('ELEVENLABS_API_KEY')
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY not found in environment variables")
        self.client = ElevenLabs(api_key=self.api_key)

    def speak(self, text: str, audio_system):
        """
        Converts text to speech and plays it through the audio system.

        Args:
            text (str): The text to be spoken.
            audio_system (AudioSystem): The audio system to play the speech.
        """
        try:
            # Clean up text before speaking
            text = text.strip()
            if text.startswith("Start by"):
                text = text.replace("Start by", "").strip()
            if not text.endswith((".", "!", "?")):
                text = text + "."
                
            print(f"\n[SPEAKING] {text}")
            
            audio_bytes = self.client.generate(
                text=text,
                voice="Rachel",
                model="eleven_monolingual_v1",  # Faster model
                optimize_streaming_latency=4,    # Max optimization
                voice_settings={
                    "stability": 0.5,           # Lower stability for faster speech
                    "similarity_boost": 0.5,     # Lower similarity for faster processing
                    "style": 0.0,               # Neutral style for speed
                    "speaking_rate": 1.5        # Speed up speech (1.0 is normal, 2.0 is double)
                }
            )
            
            # Convert generator to bytes
            audio_data = b''.join(chunk for chunk in audio_bytes)
            
            # Create BytesIO object for AudioSegment processing
            fp = io.BytesIO(audio_data)
            
            # Process audio
            audio_segment = AudioSegment.from_mp3(fp)
            
            # Speed up the audio by modifying the frame rate
            audio_segment = audio_segment.speedup(playback_speed=1.2)  # 20% faster
            
            # Set audio properties
            audio_segment = audio_segment.set_frame_rate(48000)
            audio_segment = audio_segment.set_channels(1)
            audio_segment = audio_segment.set_sample_width(4)
            
            # Reduce volume and add shorter fades
            audio_segment = audio_segment - 30
            audio_segment = audio_segment.fade_in(20).fade_out(20)  # Shorter fades
            
            # Normalize
            normalized = np.array(audio_segment.get_array_of_samples()).astype(np.float32)
            normalized = normalized / np.max(np.abs(normalized))
            
            # Play through existing audio system
            audio_system.output_stream.write(normalized.tobytes())
            
        except Exception as e:
            print(f"Error with ElevenLabs: {e}") 