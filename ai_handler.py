from openai import AsyncOpenAI
import asyncio
import time
from typing import List, Dict
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

class ConversationBuffer:
    """
    Manages conversation context and handles AI analysis timing.
    Buffers transcripts and triggers AI analysis at appropriate intervals.
    """
    def __init__(self, goal: str = "", user_speaker_id: str = ""):
        self.goal = goal
        self.context = []
        self.current_phase = "rapport"  # Track conversation phase
        self.last_analysis_time = 0
        self.MIN_ANALYSIS_INTERVAL = 3.0  # Reduced to 3 seconds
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
        if await self.should_intervene():
            print("DEBUG: AI is triggering analysis based on conversation state.")
            await self.analyze_conversation()
    
    async def analyze_conversation(self):
        """
        Analyzes conversation with chess-like strategic planning
        """
        recent_context = [
            msg for msg in self.context[-5:] 
            if msg["type"] == "final"
        ]
        
        if not recent_context:
            return
            
        messages = [
            {"role": "system", "content": 
                f"""You are a real-time social coach helping achieve: {self.goal}

                Conversation Strategy:
                1. Track conversation phase:
                   - Rapport Building
                   - Interest Generation
                   - Value Establishment
                   - Natural Ask
                
                2. Rules:
                   - Max 6 words per suggestion
                   - Must follow previous dialogue naturally
                   - Never skip relationship-building phases
                   - Adapt to other person's engagement level
                
                3. Example Progressive Flow:
                   [Rapport] → [Shared Interest] → [Value] → [Ask]
                   
                4. Current Goal: {self.goal}
                   Track progress and suggest next best move.
                """
            }
        ]
        
        # Add conversation state tracking
        messages.append({
            "role": "system",
            "content": "Analyze ONLY the last 2-3 exchanges to suggest next move."
        })
        
        # Add recent context
        for msg in recent_context[-3:]:  # Only last 3 messages for immediate context
            messages.append({
                "role": "user", 
                "content": f"[Speaker {msg['speaker']}] {msg['text']}"
            })
            
        try:
            response = await self.get_ai_response(messages)
            print(f"\n[AI COACH] {response}")
        except Exception as e:
            print(f"Error getting AI response: {e}")
        
        self.last_analysis_time = time.time()
    
    async def get_ai_response(self, messages: List[Dict[str, str]]) -> str:
        """Updated OpenAI API call"""
        try:
            response = await self.client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                max_tokens=25,  # Reduced for shorter responses
                temperature=0.7,
                presence_penalty=0.6
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"OpenAI API error: {e}")
            return ""

    async def should_intervene(self) -> bool:
        """Determines if AI should intervene based on conversation state"""
        recent_msgs = [msg for msg in self.context[-3:] if msg["type"] == "final"]
        
        if not recent_msgs:
            return False
            
        # Check basic timing
        time_passed = time.time() - self.last_analysis_time > self.MIN_ANALYSIS_INTERVAL
        
        # Check conversation patterns
        patterns = {
            "question_asked": any("?" in msg["text"] for msg in recent_msgs),
            "short_response": any(len(msg["text"].split()) < 4 for msg in recent_msgs),
            "long_pause": len(recent_msgs) >= 2 and 
                         recent_msgs[-1]["timestamp"] - recent_msgs[-2]["timestamp"] > 2.0,
            "user_speaking": recent_msgs[-1]["speaker"] == self.user_speaker_id
        }
        
        # Phase-specific triggers
        phase_triggers = {
            "rapport": patterns["question_asked"] or patterns["user_speaking"],
            "interest": patterns["long_pause"] or patterns["user_speaking"],
            "value": any(patterns.values()),
            "ask": patterns["user_speaking"] or patterns["short_response"]
        }
        
        return time_passed and phase_triggers.get(self.current_phase, False)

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