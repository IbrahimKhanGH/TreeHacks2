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
        self.last_analysis_time = time.time()  # Initialize with current time
        self.MIN_ANALYSIS_INTERVAL = 5.0  # Increase to 5 seconds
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
        self.current_thread = None
        self.thread_start_time = None
        self.thread_timeout = 10.0  # Seconds before a thread is considered complete
        self.response_in_progress = False  # Add this flag
        self.conversation_state = {
            "stage": "initial",
            "rapport_level": 0.0,
            "resistance_signals": [],
            "positive_signals": [],
            "last_strategy": None,
            "successful_angles": []
        }
        self.conversation_history = []
        
        # Remove the async initialization
        # We'll call it explicitly from STT.py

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
        if self.response_in_progress:
            print("DEBUG: Skipping analysis - response in progress")
            return
        
        should_intervene = await self.should_intervene()
        print(f"DEBUG: Should intervene result: {should_intervene}")
        
        if should_intervene:
            self.response_in_progress = True
            print("DEBUG: AI is triggering analysis based on conversation state.")
            try:
                await self.analyze_conversation()
            finally:
                self.response_in_progress = False
                self.last_analysis_time = time.time()
    
    async def analyze_conversation(self):
        """Analyzes conversation and outputs audio response"""
        print("\n=== CONVERSATION ANALYSIS DEBUG ===")
        print(f"Current thread: {self.current_thread}")
        print(f"Last analysis: {time.time() - self.last_analysis_time:.2f}s ago")
        
        if self.current_thread:
            system_content = f"""You are a strategic conversation architect helping achieve: {self.goal}
            Current stage: {self.conversation_state['stage']}
            Rapport level: {self.conversation_state['rapport_level']}
            Previous successful angles: {', '.join(self.conversation_state['successful_angles'])}

            Conversation goal: {self.goal}
            Speaking with: {self.audience}
            Last strategy used: {self.conversation_state['last_strategy']}

            Think like a master strategist:
            1. What subtle psychological triggers are present?
            2. Which indirect path leads to the goal?
            3. How can we use previous successful angles?

            Give ONE precise tactical suggestion.
            Format: "Say/Ask: [your suggestion]"
            Keep it natural and strategic."""
        else:
            system_content = f"""You are a strategic conversation advisor helping achieve: {self.goal}
            Think like a chess player - plan several moves ahead.
            Starting phase: {self.current_phase}
            
            Consider:
            1. What opening creates the right emotional state?
            2. Which conversation path has highest success probability?
            3. How to maintain natural flow while steering toward goal?
            
            Give ONE precise tactical suggestion.
            Format: "Say/Ask: [your suggestion]"
            Keep it natural and subtle."""
        
        # Prepare messages for AI
        messages = [
            {"role": "system", "content": system_content}
        ]
    
        # Add recent context
        recent_context = [msg for msg in self.context[-5:] if msg["type"] == "final"]
        print("\nRecent context:")
        for msg in recent_context:
            print(f"- [{msg['speaker']}]: {msg['text']}")
            messages.append({
                "role": "user",
                "content": f"[{msg['speaker']}] {msg['text']}"
            })
    
        response = await self.get_ai_response(messages)
        if response:
            print(f"\nAI Response: '{response}'")
            if not self.current_thread or self._is_new_topic(response):
                self.current_thread = response
                self.thread_start_time = time.time()
                print(f"New thread started: '{self.current_thread}'")
            else:
                # Continue the existing thread
                print(f"Continuing existing thread: '{self.current_thread}'")
            
            print(f"\n[AI COACH] 🎯 {response}")
            self.audio_output.speak(response, self.audio_system)
            self.last_analysis_time = time.time()
        
        print("=" * 50)

    async def initialize_conversation(self):
        """Provides initial strategic opening for the conversation"""
        print("\n=== INITIALIZING CONVERSATION STRATEGY ===")
        print(f"Goal: {self.goal}")
        print(f"Speaking with: {self.audience}")
        
        system_content = f"""You are a strategic conversation advisor helping achieve: {self.goal}
        Think like a chess player - plan several moves ahead.
        Starting phase: {self.current_phase}
        
        Give ONE opening line that:
        1. Sets the right tone for this specific {self.audience}
        2. Opens a clear path to the goal: {self.goal}
        3. Feels natural but purposeful
        
        Format: "Say/Ask: [your suggestion]"
        Keep it under 15 words.
        
        Debug: Show your strategic reasoning after the suggestion."""
        
        messages = [{"role": "system", "content": system_content}]
        opening_suggestion = await self.get_ai_response(messages)
        
        if opening_suggestion:
            print("\n=== CONVERSATION STARTER ===")
            print(f"🎯 {opening_suggestion}")
            print("DEBUG: Strategic reasoning follows...")
            print("=" * 50)
            self.audio_output.speak(opening_suggestion, self.audio_system)

    async def get_ai_response(self, messages: List[Dict[str, str]]) -> str:
        try:
            stream = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                max_tokens=20,
                temperature=0.7,
                presence_penalty=0.6,
                stream=True
            )
            
            collected_message = ""
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    word = chunk.choices[0].delta.content
                    collected_message += word
                    
            # Clean up response to be more coach-like
            response = collected_message.strip()
            if response.startswith('['):
                response = response.split(']')[-1].strip()
            return response
        except Exception as e:
            print(f"OpenAI API error: {e}")
            return ""

    async def should_intervene(self) -> bool:
        """Determines if AI should intervene based on conversation state"""
        recent_msgs = [msg for msg in self.context[-3:] if msg["type"] == "final"]
        
        print("\n=== INTERVENTION CHECK DEBUG ===")
        print(f"Last analysis time: {time.time() - self.last_analysis_time:.2f}s ago")
        print(f"Current thread: {self.current_thread}")
        if self.current_thread:
            thread_age = time.time() - self.thread_start_time
            print(f"Thread age: {thread_age:.2f}s / {self.thread_timeout:.2f}s timeout")
            if thread_age > self.thread_timeout:
                print("DEBUG: Thread has timed out, clearing current thread.")
                self.current_thread = None
        
        if not recent_msgs:
            print("No recent messages, skipping intervention")
            return False
        
        time_since_last = time.time() - self.last_analysis_time
        if time_since_last < self.MIN_ANALYSIS_INTERVAL:
            print(f"DEBUG: Too soon since last analysis ({time_since_last:.2f}s < {self.MIN_ANALYSIS_INTERVAL}s)")
            return False
        
        current_utterance = " ".join([msg["text"] for msg in recent_msgs])
        print(f"\nDEBUG: Current utterance: '{current_utterance}'")
        
        # Enhanced triggers including conversation stall and new speaker
        triggers = {
            "new_topic": self._is_new_topic(current_utterance),
            "question_asked": "?" in current_utterance,  # Removed thread dependency
            "greeting": any(word in current_utterance.lower() for word in ["hello", "hi", "hey", "what's up"]),
            "conversation_stall": len(recent_msgs) >= 2 and 
                                  (time.time() - recent_msgs[-1]["timestamp"] > 3.0),
            "new_speaker": len(set(msg["speaker"] for msg in recent_msgs)) > 1
        }
        
        print("DEBUG: Trigger states:", triggers)
        
        # Prioritize certain triggers
        should_trigger = (
            triggers["question_asked"] or
            triggers["new_topic"] or
            triggers["greeting"] or
            triggers["conversation_stall"] or
            triggers["new_speaker"]
        )
        
        print(f"\nFinal decision: {should_trigger}")
        print("=" * 50)
        
        return should_trigger

    def _is_related_to_thread(self, utterance: str, thread: str) -> bool:
        """Check if the utterance is related to current conversation thread"""
        # Simple keyword matching for now
        thread_keywords = set(thread.lower().split())
        utterance_keywords = set(utterance.lower().split())
        return len(thread_keywords.intersection(utterance_keywords)) > 0

    def _is_new_topic(self, utterance: str) -> bool:
        """Detect if utterance introduces a new conversation topic"""
        topic_indicators = ["what about", "speaking of", "by the way", "anyway", "so"]
        return any(indicator in utterance.lower() for indicator in topic_indicators)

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

    async def start_conversation(self):
        """Starts the conversation with strategic opening"""
        # Use existing strategic prompt (from lines 158-169)
        system_content = f"""You are a strategic conversation advisor helping achieve: {self.goal}
        Think like a chess player - plan several moves ahead.
        Starting phase: {self.current_phase}
        
        Consider:
        1. What opening creates the right emotional state?
        2. Which conversation path has highest success probability?
        3. How to maintain natural flow while steering toward goal?
        
        Give ONE precise tactical suggestion.
        Format: "Say/Ask: [your suggestion]"
        Keep it natural and subtle."""
        
        messages = [{"role": "system", "content": system_content}]
        opening_suggestion = await self.get_ai_response(messages)
        
        if opening_suggestion:
            print("\n=== CONVERSATION STARTER ===")
            print(f"🎯 {opening_suggestion}")
            self.audio_output.speak(opening_suggestion, self.audio_system)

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