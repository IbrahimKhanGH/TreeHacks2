import asyncio
from typing import List, Dict
from openai import AsyncOpenAI

class AIService:
    """
    Handles interactions with the Groq API using OpenAI's client.
    """
    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key  # This should be your GROQ_API_KEY
        )

    async def get_ai_response(self, messages: List[Dict[str, str]]) -> str:
        """
        Sends messages to Groq and retrieves the response.
        """
        try:
            # Extract goal type from messages to determine length
            goal_type = messages[0]["content"].lower()
            
            # Set max tokens based on context
            if "initial strategy" in goal_type:
                max_tokens = 50  # Longer for strategy
            elif "transition" in goal_type:
                max_tokens = 25  # Medium for transitions
            else:
                max_tokens = 15  # Short for quick suggestions
            
            stream = await self.client.chat.completions.create(
                model="mixtral-8x7b-32768",
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,  # More consistent
                presence_penalty=0.5,  # Avoid repetition
                frequency_penalty=0.3,  # More varied
                stream=True
            )
            
            collected_message = ""
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    collected_message += chunk.choices[0].delta.content
            
            # Clean up response
            response = collected_message.strip()
            if not response.endswith((".", "!", "?")):
                response += "."
                
            return response
            
        except Exception as e:
            print(f"Groq API error: {e}")
            return "" 