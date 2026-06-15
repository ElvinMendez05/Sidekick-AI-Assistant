from langchain.tools import tool
from openai import OpenAI
from dotenv import load_dotenv
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph
)

from reportlab.lib.styles import getSampleStyleSheet

load_dotenv()

client = OpenAI()

@tool
def grammar_checker(text: str):
    """
    Correct English grammar and explain mistakes.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role":"system",
                "content":"You are an expert English teacher."
            },
            {
                "role":"user",
                "content":f"""
                Correct this text.

                Return:
                1. Corrected version
                2. Grammar mistakes
                3. Explanations

                Text:
                {text}
                """
            }
        ]
    )

    return response.choices[0].message.content


@tool
def composition_generator(level: str):
    """
    Generate English composition topics.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role":"user",
                "content":f"""
                Create an English composition for level {level}

                Include:

                - Topic
                - Instructions
                - 20 Vocabulary words
                - 10 Verbs
                - Spanish translations
                """
            }
        ]
    )

    return response.choices[0].message.content

@tool
def exercise_generator(topic: str):
    """
    Generate English exercises.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role":"user",
                "content":f"""
                Create exercises about:

                {topic}

                Include:

                - Multiple choice
                - Fill in the blanks
                - Answers
                """
            }
        ]
    )

    return response.choices[0].message.content

@tool
def evaluate_essay(text: str):
    """
    Evaluate an English essay.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role":"user",
                "content":f"""
                Evaluate this essay.

                Give:

                - Grammar score
                - Vocabulary score
                - Coherence score
                - Suggestions

                Essay:

                {text}
                """
            }
        ]
    )

    return response.choices[0].message.content

@tool
def create_pdf(content: str, filename: str):
    """
    Create PDF files.
    """

    pdf = SimpleDocTemplate(filename)

    styles = getSampleStyleSheet()

    elements = [
        Paragraph(content, styles["Normal"])
    ]

    pdf.build(elements)

    return f"PDF created successfully: {filename}"