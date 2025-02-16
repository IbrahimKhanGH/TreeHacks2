import asyncio
from audio_system import AudioSystem
from transcription_handler import TranscriptionHandler
from conversation_buffer import ConversationBuffer

def main():
    """Main program entry point"""
    # Get conversation context
    print("\n=== CONVERSATION SETUP ===")
    goal = input("What's your goal for this conversation? ")
    context = input("\nAny other relevant context? (relationship, background, current situation, etc.)\n> ")
    
    # Initialize systems
    audio_system = AudioSystem()
    conversation = ConversationBuffer(goal=goal, audience=context, audio_system=audio_system)
    
    # Generate and play opening message
    print("\nGenerating opening message...")
    asyncio.run(conversation.start_conversation())
    
    # Start transcription
    transcription = TranscriptionHandler(audio_system, conversation)
    transcription.start()

if __name__ == "__main__":
    main()