import asyncio
from audio_system import AudioSystem
from transcription_handler import TranscriptionHandler
from conversation_buffer import ConversationBuffer

def main():
    """Main program entry point"""
    # Get conversation context
    goal = input("What's your goal for this conversation? ")
    print("\nTell me about who you're speaking with:")
    audience = input("Their role (e.g., interviewer, classmate, coworker): ")
    relationship = input("Your relationship (e.g., just met, known for years): ")
    context = input("Relevant context (e.g., they control project funding, stressed about deadlines): ")
    
    # Combine audience info
    audience_info = f"{audience} | {relationship} | {context}"
    
    # Initialize systems
    audio_system = AudioSystem()
    conversation = ConversationBuffer(goal=goal, audience=audience_info, audio_system=audio_system)
    
    # Generate and play opening message
    print("\nGenerating opening message...")
    asyncio.run(conversation.start_conversation())
    
    # Start transcription
    transcription = TranscriptionHandler(audio_system, conversation)
    transcription.start()

if __name__ == "__main__":
    main()