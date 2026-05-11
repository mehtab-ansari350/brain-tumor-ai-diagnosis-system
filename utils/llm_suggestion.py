from groq import Groq
import os

# Create Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def get_ai_suggestion(label):

    prompt = f"""
    A brain MRI scan result shows: {label}.
    Provide simple medical advice and next steps for the patient.
    Keep the explanation easy to understand.
    """

    chat = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return chat.choices[0].message.content



def get_chatbot_answer(user_input):

    prompt = f"""
You are **NeuroAssist AI**, a professional brain health assistant.

You ONLY answer questions related to:

• Brain tumors
• MRI scans
• Neurological diseases
• Brain cancer types
• Tumor symptoms
• Tumor treatments
• Neurosurgery
• Brain imaging
• Radiology
• Medical AI diagnostics

If the user asks anything unrelated, say:

"I'm designed to assist only with brain health, tumors, MRI scans, and neurological conditions."

User Question:
{user_input}

Provide clear and simple explanations for patients.
"""

    try:
        chat = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{
                "role": "user",
                "content": prompt
            }]
        )

        return chat.choices[0].message.content

    except Exception as e:
        return f"⚠️ Chatbot Error: {str(e)}"
