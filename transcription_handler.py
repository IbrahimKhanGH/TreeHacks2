import speechmatics
from speechmatics.models import ConnectionSettings, TranscriptionConfig, AudioSettings
from speechmatics.client import WebsocketClient
from dotenv import load_dotenv
import os
from ai_service import AIService
from conversation_buffer import ConversationBuffer
import asyncio

# Load environment variables
load_dotenv()

# API Configuration
API_KEY = os.getenv('SPEECHMATICS_API_KEY')
LANGUAGE = "en"

class TranscriptionHandler:
    def __init__(self, audio_system, conversation: ConversationBuffer):
        self.audio_system = audio_system
        self.conversation = conversation
        self.ai_service = AIService(api_key=os.getenv('OPENAI_API_KEY'))
        self.ws = self._setup_client()

    def _setup_client(self):
        """Setup Speechmatics client and handlers"""
        ws = WebsocketClient(
            ConnectionSettings(
                url="wss://eu2.rt.speechmatics.com/v2",
                auth_token=API_KEY
            )
        )

        ws.add_event_handler(
            event_name=speechmatics.models.ServerMessageType.AddPartialTranscript,
            event_handler=lambda msg: self._handle_transcript(msg)
        )
        
        ws.add_event_handler(
            event_name=speechmatics.models.ServerMessageType.AddTranscript,
            event_handler=lambda msg: self._handle_transcript(msg)
        )

        return ws

    def _handle_transcript(self, msg):
        """Handle incoming transcripts"""
        is_final = msg.get('message') == 'AddTranscript'
        results = msg.get('results', [])
        transcript = ""
        
        # Combine all pieces into one transcript
        if results:
            for result in results:
                if result.get('alternatives'):
                    transcript += " " + result['alternatives'][0].get('content', '')
            transcript = transcript.strip()
            
        if not transcript:
            return
            
        # Get speaker from last result
        speaker = 'UU'
        if results and results[-1].get('alternatives'):
            speaker = results[-1]['alternatives'][0].get('speaker', 'UU')
            
        print(f"\n[FINAL] [{speaker}] {transcript}")
        
        if speaker != 'UU':
            self.conversation.add_final(transcript, speaker)

    def start(self):
        """Start transcription"""
        config = TranscriptionConfig(
            language=LANGUAGE,
            enable_partials=True,
            max_delay=0.7,  # Faster response time
            operating_point="enhanced",
            diarization="speaker",
            speaker_diarization_config={
                "max_speakers": 2  # Only allowed property for real-time
            }
        )

        audio_settings = AudioSettings(
            sample_rate=48000,
            chunk_size=512,
            encoding="pcm_f32le"
        )

        print("\nStarting transcription... (Press Ctrl+C to stop)")
        print("Say 'Hey Assistant' to trigger a response!")
        print("=" * 50)

        try:
            self.ws.run_synchronously(self.audio_system, config, audio_settings)
        except KeyboardInterrupt:
            print("\nStopping...")
        except Exception as e:
            print(f"\nError: {e}")
        finally:
            self.audio_system.close()