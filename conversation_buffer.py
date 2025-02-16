import asyncio
import time
from typing import List, Dict
import os
from dotenv import load_dotenv
from ai_service import AIService
from elevenlabs_output import ElevenLabsOutput
from screen_capture import ScreenCapture
from posture_recognizer import PostureRecognizer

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
        self.current_phase = "greeting"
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
            "progress": 0,
            "completion_signals": 0,  # Track how many completion indicators we've seen
            "max_suggestions": 5      # Limit total suggestions
        }
        self.conversation_history = []
        self.conversation_phases = {
            "greeting": {
                "complete": False,
                "triggers": ["hi", "hey", "hello", "how's it going"],
                "min_exchanges": 2  # Need at least 2 back-and-forth
            },
            "rapport": {
                "complete": False,
                "triggers": ["weekend", "weather", "plans", "been up to"],
                "min_exchanges": 3
            },
            "interest": {
                "complete": False,
                "triggers": ["interesting", "tell me more", "what about you"],
                "min_exchanges": 2
            },
            "transition": {
                "complete": False,
                "triggers": ["speaking of", "by the way", "actually"],
                "min_exchanges": 1
            },
            "goal": {
                "complete": False,
                "triggers": [],  # Custom based on goal
                "min_exchanges": 2
            }
        }
        self.exchanges_in_phase = 0
        
        # Add screen capture initialization
        self.screen_capture = ScreenCapture()
        self.screen_capture_task = None

        # Initialize posture recognizer
        self.recognizer = PostureRecognizer()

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
        
        # Get engagement score but don't rely on it heavily
        engagement_score = self.recognizer.get_engagement_score()
        engagement_note = ""
        
        # Only mention engagement if it's very low
        if engagement_score < 0.3:
            engagement_note = "\nNote: Visual signals suggest low engagement."
        
        system_content = f"""You are a strategic conversation coach helping achieve: {self.goal}
        Target: {self.audience}
        
        Current Progress: {self.conversation_state['progress']}%
        Previous Strategy: {self.conversation_state['last_strategy']}
        
        CONVERSATION CONTEXT:
        {self._format_recent_context()}
        
        Your role is to guide towards the goal by:
        1. Identifying conversation opportunities
        2. Suggesting specific phrases or questions
        3. Pointing out positive signals or concerns
        
        Rules:
        - Give ONE clear, actionable suggestion
        - Be specific ("Ask: What's your biggest challenge?" NOT "Ask about challenges")
        - Don't repeat previous advice
        - If they're moving towards the goal naturally, don't interrupt
        
        Format: "[Action Type] Specific suggestion"
        Action Types: [Ask] [Share] [Listen] [Transition] [Close]
        
        Example: "[Ask] What would make this project easier for you?"
        """
        
        messages = [{"role": "system", "content": system_content}]
        
        # Add recent context
        recent_context = [msg for msg in self.context[-5:] if msg["type"] == "final"]
        for msg in recent_context:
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
        
        # Check completion conditions
        if self._should_end_conversation():
            closing_message = "[Close] Great progress! We've achieved the goal. This is a good place to wrap up."
            print("\n=== CONVERSATION COMPLETE ===")
            print(f"Final Progress: {self.conversation_state['progress']}%")
            self.audio_output.speak(closing_message, self.audio_system)
            await self.cleanup()
            return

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
        current_time = time.time()
        time_since_last = current_time - self.last_analysis_time
        
        # Get recent messages excluding bot responses
        recent_msgs = [msg for msg in self.context[-3:] 
                      if msg["type"] == "final" and not msg.get("is_bot_response", False)]
        
        # Only intervene if:
        # 1. At least 8 seconds have passed AND there's new conversation
        # 2. OR a key moment is detected
        if time_since_last >= 8.0:
            # Check if there's been new conversation since last intervention
            last_human_msg_time = recent_msgs[-1]["timestamp"] if recent_msgs else 0
            if last_human_msg_time > self.last_analysis_time:
                return True
            return False
            
        # Key moment detection
        key_phrases = {
            "agreement": ["yes", "absolutely", "agree", "good point"],
            "hesitation": ["well...", "um", "not sure", "maybe"],
            "interest": ["interesting", "tell me more", "what about"],
            "objection": ["but", "however", "actually", "disagree"],
            "closing": ["need to go", "wrap up", "getting late"]
        }
        
        for msg in recent_msgs:
            text = msg["text"].lower()
            for category, phrases in key_phrases.items():
                if any(phrase in text for phrase in phrases):
                    print(f"Key moment detected: {category}")
                    return True
        
        return False

    def _is_new_topic(self, utterance: str) -> bool:
        """Detect if utterance introduces a new conversation topic"""
        topic_indicators = ["what about", "speaking of", "by the way", "anyway", "so"]
        return any(indicator in utterance.lower() for indicator in topic_indicators)

    async def start_conversation(self):
        """Starts the conversation with strategic opening and screen recording"""
        # Start screen capture in a separate task
        self.screen_capture_task = asyncio.create_task(self._run_screen_capture())
        
        # Initialize conversation as before
        await self.initialize_conversation()

    async def _run_screen_capture(self):
        """Runs screen capture in an async context"""
        try:
            await asyncio.get_event_loop().run_in_executor(None, self.screen_capture.start)
        except Exception as e:
            print(f"Screen capture error: {e}")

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

    def _get_next_phase(self):
        """Determines the next conversation phase"""
        current_phase = self.current_phase
        next_phase = None
        for phase, details in self.conversation_phases.items():
            if not details["complete"]:
                next_phase = phase
                break
        if next_phase:
            self.conversation_phases[next_phase]["complete"] = True
        else:
            # Reset all phases if no more are incomplete
            for phase in self.conversation_phases.values():
                phase["complete"] = False
            next_phase = "greeting"
        return next_phase

    # Add cleanup method
    async def cleanup(self):
        """Cleanup resources when conversation ends"""
        if self.screen_capture_task:
            self.screen_capture.stop()
            await self.screen_capture_task

    def _should_end_conversation(self) -> bool:
        """Determine if the conversation should naturally end"""
        state = self.conversation_state
        
        # End conditions:
        if (
            # Progress is complete
            state["progress"] >= 95 or
            
            # Too many suggestions given
            len(self.ai_suggestions) >= state["max_suggestions"] or
            
            # Multiple completion signals detected
            state["completion_signals"] >= 3 or
            
            # Strong resistance detected
            len(state["resistance_signals"]) > 5
        ):
            return True
        
        # Check recent messages for natural endings
        recent_msgs = [msg for msg in self.context[-3:] 
                      if msg["type"] == "final" and not msg.get("is_bot_response", False)]
                  
        completion_phrases = [
            "thanks for discussing",
            "need to go",
            "let's continue later",
            "wrap this up",
            "good talk"
        ]
        
        for msg in recent_msgs:
            if any(phrase in msg["text"].lower() for phrase in completion_phrases):
                state["completion_signals"] += 1
            
        return False
