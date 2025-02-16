import asyncio
import time
from typing import List, Dict
import os
from dotenv import load_dotenv
from ai_service import AIService
from elevenlabs_output import ElevenLabsOutput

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
        self.ai_service = AIService(api_key=os.getenv('GROQ_API_KEY'))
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
        self.response_in_progress = False
        self.conversation_state = {
            "stage": "initial",
            "rapport_level": 0.0,
            "resistance_signals": [],
            "positive_signals": [],
            "last_strategy": None,
            "successful_angles": [],
            "progress": 0
        }
        self.conversation_history = []
        
        # Remove the async initialization
        # We'll call it explicitly from main.py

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
            system_content = f"""You are helping achieve: {self.goal}
            Target: {self.audience}
            
            Recent conversation:
            {self._format_recent_context()}
            
            Give ONE natural response:
            - Keep it casual
            - No prefixes like "Start with" or "Try"
            - Just the actual words to say
            
            Format: "[Progress:XX%] [your actual words]"
            """
        else:
            recent = self._format_recent_context()
            system_content = f"""You are an elite conversation strategist helping achieve: {self.goal}
            Current progress: {self.conversation_state.get('progress', 0)}%
            
            Give TWO moves:
            1. How to open naturally
            2. What to transition to next
            
            Format: "Start with [opener], then lead to [next move]"
            Keep under 15 words total."""
        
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

        response = await self.ai_service.get_ai_response(messages)
        if response:
            # Extract progress if provided
            if "[Progress:" in response:
                try:
                    progress = int(response.split("[Progress:")[1].split("%]")[0])
                    self.conversation_state["progress"] = progress
                    response = response.split("]")[1].strip()
                except:
                    pass
                    
            print(f"\nAI Response: '{response}'")
            print(f"Progress toward goal: {self.conversation_state.get('progress', 0)}%")
            if not self.current_thread or self._is_new_topic(response):
                self.current_thread = response
                self.thread_start_time = time.time()
                print(f"New thread started: '{self.current_thread}'")
            else:
                # Continue the existing thread
                print(f"Continuing existing thread: '{self.current_thread}'")
            
            # Store bot's response in context
            self.context.append({
                "type": "final",
                "speaker": "BOT",
                "text": response,
                "timestamp": time.time(),
                "is_bot_response": True
            })
            
            print(f"\n[AI COACH] 🎯 {response}")
            self.audio_output.speak(response, self.audio_system)
            self.last_analysis_time = time.time()
        
        print("=" * 50)

    async def initialize_conversation(self):
        """Provides initial strategic opening for the conversation"""
        print("\n=== INITIALIZING CONVERSATION STRATEGY ===")
        print(f"Goal: {self.goal}")
        print(f"Speaking with: {self.audience}")
        
        system_content = f"""You are helping achieve: {self.goal}
        Target: {self.audience}
        
        Give THREE things:
        1. A natural opening topic (something casual)
        2. How to naturally transition to your goal
        3. Key signals to watch for
        
        Format:
        Start: "[casual topic to open with]"
        Lead to: "[how to naturally bring up your goal]"
        Watch for: "[2-3 signals that show they're receptive]"
        
        Example:
        Start: "Weekend plans or recent Netflix shows"
        Lead to: "Mention your tight schedule, see if they offer help"
        Watch for: "They mention free time, offer help, share similar stress"
        """
        
        messages = [{"role": "system", "content": system_content}]
        opening_suggestion = await self.ai_service.get_ai_response(messages)
        
        if opening_suggestion:
            print("\n=== CONVERSATION STARTER ===")
            print(f"🎯 {opening_suggestion}")
            print("DEBUG: Strategic reasoning follows...")
            print("=" * 50)
            self.audio_output.speak(opening_suggestion, self.audio_system)

    async def get_ai_response(self, messages: List[Dict[str, str]]) -> str:
        """Wrapper for AIService to get responses"""
        return await self.ai_service.get_ai_response(messages)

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

    def _is_new_topic(self, utterance: str) -> bool:
        """Detect if utterance introduces a new conversation topic"""
        topic_indicators = ["what about", "speaking of", "by the way", "anyway", "so"]
        return any(indicator in utterance.lower() for indicator in topic_indicators)

    async def start_conversation(self):
        """Starts the conversation with strategic opening"""
        await self.initialize_conversation() 

    def _format_recent_context(self) -> str:
        """Format recent context for AI prompt"""
        recent = [msg for msg in self.context[-5:] if msg["type"] == "final"]
        
        # Separate human messages from bot responses
        human_messages = []
        bot_responses = []
        
        for msg in recent:
            if msg.get("is_bot_response", False):
                bot_responses.append(f"BOT: {msg['text']}")
            else:
                human_messages.append(f"{msg['speaker']}: {msg['text']}")
                
        context = "CONVERSATION:\n"
        context += "\n".join(human_messages)
        context += "\n\nPREVIOUS BOT RESPONSES:\n"
        context += "\n".join(bot_responses)
        
        return context 
