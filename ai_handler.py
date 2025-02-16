from openai import AsyncOpenAI
import asyncio
import time
from typing import List, Dict
from dotenv import load_dotenv
import os
from elevenlabs.client import ElevenLabs
import numpy as np
from pydub import AudioSegment
import io

# Load environment variables
load_dotenv()

class ConversationBuffer:
    """
    Manages conversation context and handles AI analysis timing.
    Buffers transcripts and triggers AI analysis at appropriate intervals.
    """
    def __init__(self, goal: str = "", audience: str = "", user_speaker_id: str = "", audio_system=None):
        self.goal = goal
        self.audience = audience
        self.context = []
        self.current_phase = "rapport"  # Track conversation phase
        self.last_analysis_time = 0
        self.MIN_ANALYSIS_INTERVAL = 2.0  # Reduced to 2 seconds
        self.client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.phase_progress = {
            "rapport": 0,
            "interest": 0,
            "value": 0,
            "ask": 0
        }
        self.last_speaker = None
        self.speaker_patterns = {
            "user": [],    # Store user's speech patterns
            "other": []    # Store other person's patterns
        }
        self.user_speaker_id = user_speaker_id  # Track who's wearing the glasses
        self.other_speaker_id = None
        self.ai_suggestions = []  # Track AI's previous suggestions
        self.audio_system = audio_system  # Store audio system reference
        self.audio_output = ElevenLabsOutput()
        
    def add_partial(self, text: str, speaker: str):
        """
        Store partial transcripts without triggering analysis.
        
        Args:
            text (str): Partial transcript text
            speaker (str): Speaker identifier
        """
        if not text.strip():
            return
            
        self.context.append({
            "type": "partial",
            "speaker": speaker,
            "text": text,
            "timestamp": time.time()
        })
    
    def add_final(self, text: str, speaker: str):
        """
        Add final transcript and potentially trigger analysis.
        
        Args:
            text (str): Final transcript text
            speaker (str): Speaker identifier
        """
        if not text.strip():
            return
            
        # Initialize speaker IDs
        if not self.user_speaker_id:
            self.user_speaker_id = speaker
            print(f"\n[System] 🎯 You are {speaker}")
        
        elif speaker != self.user_speaker_id and not self.other_speaker_id:
            self.other_speaker_id = speaker
            print(f"\n[System] 🎤 Other person is {speaker}")
        
        # Append to context
        self.context.append({
            "type": "final",
            "speaker": speaker,
            "text": text,
            "timestamp": time.time(),
            "is_speaker_change": speaker != self.last_speaker
        })
        
        self.last_speaker = speaker
        
        # Create task to check intervention
        asyncio.create_task(self._check_and_analyze())

        print(f"Added final transcript: '{text}' from Speaker: {speaker}")
    
    async def _check_and_analyze(self):
        """Checks if we should intervene and analyzes if needed"""
        print("\nDEBUG: Checking if analysis needed...")
        should_intervene = await self.should_intervene()
        print(f"DEBUG: Should intervene result: {should_intervene}")
        
        if should_intervene:
            print("DEBUG: AI is triggering analysis based on conversation state.")
            await self.analyze_conversation()
    
    async def analyze_conversation(self):
        """
        Analyzes conversation and outputs audio response
        """
        recent_context = [msg for msg in self.context[-5:] if msg["type"] == "final"]
        
        if not recent_context:
            return
            
        messages = [
            {"role": "system", "content": 
                f"""You are a strategic conversation coach helping achieve: {self.goal}
                Speaking with: {self.audience}
                
                Previous moves made:
                {self._format_previous_suggestions()}
                
                Rules:
                1. Give 7-9 word strategic suggestions
                2. Think ahead and guide conversation flow
                3. Keep suggestions actionable and quick
                4. Focus on next immediate move
                
                Example responses:
                "Ask about their weekend plans and activities"
                "Mention San Francisco's tech scene briefly"
                
                Current phase: {self.current_phase}"""
            }
        ]
        
        # Add recent conversation context
        for msg in recent_context:
            messages.append({
                "role": "user", 
                "content": f"[{msg['speaker']}] {msg['text']}"
            })
        
        try:
            response = await self.get_ai_response(messages)
            if response:
                # Store the suggestion with timestamp and strategy context
                self.ai_suggestions.append({
                    "suggestion": response,
                    "timestamp": time.time(),
                    "context": recent_context[-1]["text"],
                    "phase": self.current_phase
                })
                self.ai_suggestions = self.ai_suggestions[-10:]
                
                print(f"\n[AI COACH] 🎯 {response}")
                self.audio_output.speak(response, self.audio_system)
                self.last_analysis_time = time.time()
        except Exception as e:
            print(f"Error in analysis: {e}")
    
    async def get_ai_response(self, messages: List[Dict[str, str]]) -> str:
        try:
            stream = await self.client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                max_tokens=50,
                temperature=0.7,
                presence_penalty=0.6,
                stream=True
            )
            
            collected_message = ""
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    word = chunk.choices[0].delta.content
                    collected_message += word
                    
            return collected_message.strip()
        except Exception as e:
            print(f"OpenAI API error: {e}")
            return ""

    async def should_intervene(self) -> bool:
        """Determines if AI should intervene based on conversation state"""
        recent_msgs = [msg for msg in self.context[-3:] if msg["type"] == "final"]
        
        if not recent_msgs:
            return False
        
        # Shorter interval for more responsive coaching
        time_passed = time.time() - self.last_analysis_time > 2.0  # Reduced from 5.0
        
        # Get complete utterance by combining recent messages
        current_utterance = " ".join([msg["text"] for msg in recent_msgs])
        
        # More natural conversation triggers
        triggers = {
            "new_speaker": len(recent_msgs) >= 2 and recent_msgs[-1]["speaker"] != recent_msgs[-2]["speaker"],
            "question_detected": "?" in current_utterance,
            "greeting": any(word in current_utterance.lower() for word in ["hey", "hi", "hello", "what's up", "sup"]),
            "statement_complete": len(current_utterance.split()) >= 3,
            "pause_detected": len(recent_msgs) >= 2 and 
                             recent_msgs[-1]["timestamp"] - recent_msgs[-2]["timestamp"] > 1.5
        }
        
        # Trigger more frequently for coaching
        should_trigger = (
            time_passed and (
                triggers["new_speaker"] or
                triggers["question_detected"] or
                triggers["greeting"] or
                (triggers["statement_complete"] and triggers["pause_detected"])
            )
        )
        
        print(f"\nDEBUG: Current utterance: {current_utterance}")
        print(f"DEBUG: Triggers state: {triggers}")
        
        return should_trigger

    def _check_rapport_signals(self, recent_msgs):
        """Track rapport building progress"""
        rapport_signals = {
            "shared_laughter": any("haha" in msg["text"].lower() for msg in recent_msgs),
            "agreement": any(word in msg["text"].lower() for msg in recent_msgs 
                           for word in ["yeah", "yes", "agree", "true"]),
            "questions_asked": sum("?" in msg["text"] for msg in recent_msgs),
            "back_and_forth": len(set(msg["speaker"] for msg in recent_msgs)) > 1
        }
        
        # Update rapport progress
        rapport_score = sum(rapport_signals.values()) / len(rapport_signals)
        self.phase_progress["rapport"] = min(1.0, self.phase_progress["rapport"] + rapport_score * 0.2)
        
        # Move to next phase if rapport is strong
        if self.phase_progress["rapport"] > 0.8:
            self.current_phase = "interest"

    def _format_previous_suggestions(self) -> str:
        """Format recent AI suggestions for context"""
        if not self.ai_suggestions:
            return "No previous suggestions."
            
        recent_suggestions = self.ai_suggestions[-3:]  # Last 3 suggestions
        formatted = "\n".join([
            f"- '{s['suggestion']}' (in response to: '{s['context']}')"
            for s in recent_suggestions
        ])
        return formatted 

class ElevenLabsOutput:
    def __init__(self):
        self.api_key = os.getenv('ELEVENLABS_API_KEY')
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY not found in environment variables")
        self.client = ElevenLabs(api_key=self.api_key)

    def speak(self, text, audio_system):
        try:
            print(f"\n[SPEAKING] {text}")
            
            # Get audio bytes using the correct method signature
            audio_bytes = self.client.generate(
                text=text,
                voice="Rachel",  # Using voice name instead of ID
                model="eleven_multilingual_v2"
            )
            
            # Convert generator to bytes
            audio_data = b''.join(chunk for chunk in audio_bytes)
            
            # Create BytesIO object for AudioSegment processing
            fp = io.BytesIO(audio_data)
            
            # Process audio
            audio_segment = AudioSegment.from_mp3(fp)
            audio_segment = audio_segment.set_frame_rate(48000)
            audio_segment = audio_segment.set_channels(1)
            audio_segment = audio_segment.set_sample_width(4)
            
            # Reduce volume and add fades
            audio_segment = audio_segment - 30
            audio_segment = audio_segment.fade_in(50).fade_out(50)
            
            # Normalize
            normalized = np.array(audio_segment.get_array_of_samples()).astype(np.float32)
            normalized = normalized / np.max(np.abs(normalized))
            
            # Play through existing audio system
            audio_system.output_stream.write(normalized.tobytes())
            
        except Exception as e:
            print(f"Error with ElevenLabs: {e}")