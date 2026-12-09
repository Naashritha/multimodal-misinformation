import os
import sys
import asyncio
from dotenv import load_dotenv

# Load .env file
load_dotenv(override=True)

# Make sure ADK/Google GenAI can find the key
if os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

from google.adk.runners import InMemoryRunner
from google.genai import types

from misinformation_agent.agent import root_agent


async def main():

    # Get input from command line
    if len(sys.argv) < 2:
        print(
            '\nUsage:\n'
            'python agents\\adk_runner.py "<text>" "<image_path>"\n'
        )
        return

    text_input = sys.argv[1]
    image_path = sys.argv[2] if len(sys.argv) > 2 else ""

    runner = InMemoryRunner(
        agent=root_agent,
        app_name="multimodal_misinformation"
    )

    user_id = "test_user"
    session_id = "test_session"

    # Create session
    session = await runner.session_service.create_session(
        app_name="multimodal_misinformation",
        user_id=user_id,
        session_id=session_id
    )

    print("ADK session created.")
    print("Session ID:", session.id)

    # Build request based on whether an image was provided
    if image_path.strip():

        prompt = f"""
Analyze this multimodal post for misinformation.

Text:
{text_input}

Image path:
{image_path}

Use the available analysis tools.
The image at the given path must be analyzed along with the text.
Call fact_verify with the original post text and set image_path to
the exact path shown above. Do not call fact_verify with text alone.
"""

    else:

        prompt = f"""
{text_input}

If the user is asking to verify a factual claim, use the
fact_verify tool for evidence-based fact verification.

Do not verify the claim using your own knowledge.
Clearly report the verification result.
"""

    message = types.Content(
        role="user",
        parts=[
            types.Part(text=prompt)
        ]
    )

    print("\nSending request to Root Agent...\n")

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message
    ):

        if event.content and event.content.parts:

            for part in event.content.parts:

                if part.text:
                    print(part.text)


if __name__ == "__main__":
    asyncio.run(main())