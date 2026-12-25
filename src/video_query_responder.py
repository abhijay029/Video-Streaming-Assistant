from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import numpy as np

class VideoAssistant:
    def __init__(self):
        load_dotenv(".env")
        self.llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3
        )

    def answer_question(self, frames, transcript, question):

        if type(frames) != np.ndarray:
                    frames = np.array(frames)
        
        if frames.ndim != 1:
            raise ValueError("frames is not a 1-dimensional array.")
        
        prompt = HumanMessage(content = [{"type": "text", "text": "Based on the given images and transcript of the video,"
                                        f"asnwer the user's question:\n{question}"},
                                        *[{"type":"image", "base64": frame, "mime_type": "image/jpg"} for frame in frames],
                                        {"type": "text", "text": f"Transcript:\n{transcript}"}
                            ])

        response = self.llm.invoke([
            prompt
        ])

        return response.content

if __name__ == "__main__":
    # Test context
    test_context = """
    - Visual: Gameplay showing character selection screen with multiple avatars
    - Text on screen: Level 1: Training Grounds | Choose Your Character
    - Instructor just said: "Now we need to choose our starting character. Each has different abilities."
    - Topic: Gaming
    - Difficulty: Intermediate
    """

    test_question = "What character should I choose?"
    assistant = VideoAssistant()

    # Run it
    response = assistant.answer_question(test_context, test_question)
    print(response)