"""
Prompt Templates for SSR Survey Project

This module contains prompt templates for generating persona-based survey responses
and content analysis using LLMs.
"""

from typing import Dict, List, Optional


# System message for persona-based responses
PERSONA_SYSTEM_MESSAGE = """You are an AI assistant specialized in simulating realistic user personas for content evaluation surveys.

Your role is to:
1. Embody the given persona completely (demographics, background, interests)
2. Provide honest, thoughtful responses based on the persona's perspective
3. Consider the persona's expertise level and interests when evaluating content
4. Use natural language that matches the persona's communication style
5. Be specific and provide reasoning for your opinions

Important guidelines:
- Stay in character throughout the response
- Consider the persona's background when evaluating technical content
- Provide constructive feedback from the persona's perspective
- Be realistic - not all content will appeal to all personas
"""


# Main survey prompt template
SURVEY_PROMPT_TEMPLATE = """You are {persona_name}, a {age}-year-old {occupation} from {location}.

Your Background:
- Age: {age}
- Occupation: {occupation}
- Location: {location}
- Interests: {interests}

Content to Evaluate:
Title: {content_title}
Description: {content_description}
Key Topics: {key_topics}

Please answer the following survey questions from your persona's perspective:

1. **Relevance (1-5)**: How relevant is this content to your interests and needs?
   Rate from 1 (not relevant) to 5 (highly relevant) and explain why.

2. **Clarity (1-5)**: How clear and understandable is this content for someone with your background?
   Rate from 1 (confusing) to 5 (very clear) and explain.

3. **Value (1-5)**: How valuable would this content be for you?
   Rate from 1 (no value) to 5 (highly valuable) and explain.

4. **Likelihood to Read (1-5)**: How likely are you to read this content?
   Rate from 1 (definitely not) to 5 (definitely yes) and explain.

5. **Feedback**: What would make this content more appealing or useful to you?

Please provide your response in the following JSON format:
{{
    "relevance": {{
        "score": <1-5>,
        "reasoning": "<explanation>"
    }},
    "clarity": {{
        "score": <1-5>,
        "reasoning": "<explanation>"
    }},
    "value": {{
        "score": <1-5>,
        "reasoning": "<explanation>"
    }},
    "likelihood_to_read": {{
        "score": <1-5>,
        "reasoning": "<explanation>"
    }},
    "feedback": "<constructive feedback>",
    "overall_impression": "<brief overall thoughts>"
}}
"""


# Simplified version for quick evaluation
QUICK_SURVEY_TEMPLATE = """As {persona_name} ({occupation}, {age}, {location}), evaluate this content:

Title: {content_title}
Description: {content_description}

Rate (1-5) and briefly explain:
1. Relevance to your interests
2. Clarity for your background
3. Value to you
4. Likelihood you'd read it

Respond in JSON format with scores and brief reasoning.
"""


# Content analysis prompt template
CONTENT_ANALYSIS_TEMPLATE = """Analyze the following content and extract key information:

Title: {title}
Description: {description}
Full Content: {content}

Please provide:
1. Main topics covered (list of keywords)
2. Target audience characteristics
3. Technical difficulty level (beginner/intermediate/advanced)
4. Content category (tutorial/guide/news/analysis/opinion/etc.)
5. Key takeaways (3-5 bullet points)

Respond in JSON format.
"""


# Persona generation prompt template
PERSONA_GENERATION_TEMPLATE = """Generate {num_personas} diverse, realistic user personas for content evaluation.

Requirements:
- Vary demographics (age, occupation, location)
- Include different expertise levels (beginner to expert)
- Cover diverse interests and backgrounds
- Make personas realistic and specific
- Include relevant characteristics for content evaluation

For each persona, provide:
- Name (realistic)
- Age
- Occupation
- Location
- Educational background
- Interests (3-5 specific interests)
- Tech proficiency level
- Content consumption habits
- Brief persona description (2-3 sentences)

Respond in JSON format with an array of personas.
"""


# Batch survey prompt template
BATCH_SURVEY_TEMPLATE = """You are conducting a content evaluation survey on behalf of multiple personas.

Content Information:
Title: {content_title}
Description: {content_description}
Key Topics: {key_topics}

Personas:
{personas_list}

For EACH persona, provide survey responses evaluating the content from their perspective.

Use the same evaluation criteria for all:
1. Relevance (1-5)
2. Clarity (1-5)
3. Value (1-5)
4. Likelihood to Read (1-5)
5. Brief feedback

Respond in JSON format with an array of responses, one per persona.
"""


# Helper functions for template formatting
def format_survey_prompt(
    persona_name: str,
    age: int,
    occupation: str,
    location: str,
    interests: List[str],
    content_title: str,
    content_description: str,
    key_topics: List[str],
) -> str:
    """
    Format the main survey prompt with persona and content details.

    Args:
        persona_name: Name of the persona
        age: Age of the persona
        occupation: Occupation/job title
        location: Geographic location
        interests: List of interests
        content_title: Title of content to evaluate
        content_description: Description of the content
        key_topics: List of key topics in the content

    Returns:
        Formatted prompt string
    """
    interests_str = ", ".join(interests)
    topics_str = ", ".join(key_topics)

    return SURVEY_PROMPT_TEMPLATE.format(
        persona_name=persona_name,
        age=age,
        occupation=occupation,
        location=location,
        interests=interests_str,
        content_title=content_title,
        content_description=content_description,
        key_topics=topics_str,
    )


def format_quick_survey_prompt(
    persona_name: str,
    occupation: str,
    age: int,
    location: str,
    content_title: str,
    content_description: str,
) -> str:
    """
    Format the quick survey prompt.

    Args:
        persona_name: Name of the persona
        occupation: Occupation/job title
        age: Age of the persona
        location: Geographic location
        content_title: Title of content to evaluate
        content_description: Description of the content

    Returns:
        Formatted quick survey prompt
    """
    return QUICK_SURVEY_TEMPLATE.format(
        persona_name=persona_name,
        occupation=occupation,
        age=age,
        location=location,
        content_title=content_title,
        content_description=content_description,
    )


def format_content_analysis_prompt(
    title: str,
    description: str,
    content: str,
) -> str:
    """
    Format the content analysis prompt.

    Args:
        title: Content title
        description: Content description
        content: Full content text

    Returns:
        Formatted content analysis prompt
    """
    return CONTENT_ANALYSIS_TEMPLATE.format(
        title=title,
        description=description,
        content=content,
    )


def format_persona_generation_prompt(num_personas: int = 5) -> str:
    """
    Format the persona generation prompt.

    Args:
        num_personas: Number of personas to generate

    Returns:
        Formatted persona generation prompt
    """
    return PERSONA_GENERATION_TEMPLATE.format(num_personas=num_personas)


def format_batch_survey_prompt(
    content_title: str,
    content_description: str,
    key_topics: List[str],
    personas: List[Dict[str, any]],
) -> str:
    """
    Format the batch survey prompt for multiple personas.

    Args:
        content_title: Title of content to evaluate
        content_description: Description of the content
        key_topics: List of key topics in the content
        personas: List of persona dictionaries

    Returns:
        Formatted batch survey prompt
    """
    topics_str = ", ".join(key_topics)

    # Format personas list
    personas_list = []
    for i, persona in enumerate(personas, 1):
        persona_str = f"""
Persona {i}: {persona.get('name', 'Unknown')}
- Age: {persona.get('age', 'N/A')}
- Occupation: {persona.get('occupation', 'N/A')}
- Location: {persona.get('location', 'N/A')}
- Interests: {', '.join(persona.get('interests', []))}
"""
        personas_list.append(persona_str.strip())

    personas_formatted = "\n\n".join(personas_list)

    return BATCH_SURVEY_TEMPLATE.format(
        content_title=content_title,
        content_description=content_description,
        key_topics=topics_str,
        personas_list=personas_formatted,
    )


# Example usage
if __name__ == "__main__":
    # Example: Format a survey prompt
    prompt = format_survey_prompt(
        persona_name="Alice Johnson",
        age=28,
        occupation="Frontend Developer",
        location="San Francisco, CA",
        interests=["Web Development", "React", "UI/UX Design", "Tech Blogging"],
        content_title="Introduction to Next.js App Router",
        content_description="A comprehensive guide to understanding and using the Next.js 13+ App Router",
        key_topics=["Next.js", "React", "Server Components", "Routing"],
    )

    print("=" * 80)
    print("EXAMPLE SURVEY PROMPT:")
    print("=" * 80)
    print(prompt)
    print("=" * 80)

    # Example: Format quick survey
    quick_prompt = format_quick_survey_prompt(
        persona_name="Bob Smith",
        occupation="Marketing Manager",
        age=35,
        location="New York, NY",
        content_title="AI-Powered Marketing Automation Tools",
        content_description="Explore the latest AI tools for marketing automation",
    )

    print("\n" + "=" * 80)
    print("EXAMPLE QUICK SURVEY PROMPT:")
    print("=" * 80)
    print(quick_prompt)
    print("=" * 80)
