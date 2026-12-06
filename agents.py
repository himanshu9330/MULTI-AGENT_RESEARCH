import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure .env is loaded from the project directory or current working directory
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)
load_dotenv()

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from tools import web_search, scrape_url

# Verify OPENROUTER_API_KEY is configured
if not os.getenv("OPENROUTER_API_KEY"):
    raise ValueError("OPENROUTER_API_KEY environment variable is not set. Please add it to your .env file.")

# Model setup with configurable OPENROUTER_MODEL environment variable
DEFAULT_MODEL = "deepseek/deepseek-chat"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)

def get_model(temperature: float = 0) -> ChatOpenAI:
    """Return a ChatOpenAI instance configured for OpenRouter."""
    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )

llm = get_model(temperature=0)


#1st agent 
def build_search_agent():
    return create_agent(
        model = get_model(temperature=0),
        tools= [web_search]
    )

#2nd agent 

def build_reader_agent():
    return create_agent(
        model = get_model(temperature=0),
        tools = [scrape_url]
    )


#writer chain 

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert research writer. Write clear, structured, and strictly factual reports "
        "grounded exclusively in the provided research."
    )),
    ("human", """Write a comprehensive, detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Strict Rules:
- Use ONLY facts from the provided research. Never invent numbers, names, or URLs.
- If something is missing for any point or section, explicitly write "not found in sources".
- Stay strictly on topic. No ads, cookie text, unrelated news, or tangents.
- Minimum length: at least 1200 words.

Required Structure (Markdown):
1. Title
2. Executive Summary
3. Introduction and Background
4. Key Findings (at least 5 findings, each with evidence and a source URL from the research)
5. Detailed Analysis
6. Diagrams (at least 2 diagrams written as ```mermaid blocks; put the diagrams inside the "Diagrams" section, before "Challenges and Limitations", never after Sources; use only simple Mermaid syntax: for Flowchart use "flowchart TD" then lines like A[Short label] --> B[Short label] or A -->|label| B; for Sequence diagram use "sequenceDiagram" with single-word participants like "participant Cas9" and messages like "Cas9->>DNA: cuts"; do NOT use note, style, classDef, subgraph, quotes, parentheses, colons, or arrows like |>; each diagram must show real content from the research, have a one-line caption, and be mentioned in the text)
7. Challenges and Limitations
8. Future Outlook
9. Conclusion
10. Sources (list ONLY URLs that appear in the provided research)"""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

#critic_chain

class CritiqueCriteria(BaseModel):
    depth: int = Field(ge=1, le=10)
    factual_grounding: int = Field(ge=1, le=10)
    relevance: int = Field(ge=1, le=10)
    diagram_quality: int = Field(ge=1, le=10)
    structure: int = Field(ge=1, le=10)


class MustFixItem(BaseModel):
    section: str
    problem: str
    fix: str


class CritiqueResult(BaseModel):
    score: float = Field(ge=1, le=10)
    verdict: str
    criteria: CritiqueCriteria
    strengths: list[str]
    must_fix: list[MustFixItem]
    irrelevant_content: list[str]
    missing_content: list[str]
    diagram_feedback: list[str]


critic_parser = JsonOutputParser(pydantic_object=CritiqueResult)

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict, constructive research critic. Evaluate the report against the topic, "
        "source research, and automated checks (word count and diagram validity). Penalise unsupported claims, "
        "padding, off-topic content, fewer than 2 valid diagrams, and fewer than 1200 words. "
        "Score 7.5 or higher means ready to publish. "
        "Return ONLY valid JSON with no markdown fences or extra commentary."
    )),
    ("human", """Review the research report below strictly.

Topic: {topic}

Automated Checks:
{automated_checks}

Source Research:
{research}

Report:
{report}

Return ONLY valid JSON matching this exact schema:
{{
  "score": 7.5,
  "verdict": "...",
  "criteria": {{
    "depth": <1-10>,
    "factual_grounding": <1-10>,
    "relevance": <1-10>,
    "diagram_quality": <1-10>,
    "structure": <1-10>
  }},
  "strengths": ["..."],
  "must_fix": [{{"section": "...", "problem": "...", "fix": "..."}}],
  "irrelevant_content": ["..."],
  "missing_content": ["..."],
  "diagram_feedback": ["..."]
}}"""),
])

critic_chain = critic_prompt | llm | critic_parser


def run_critic_with_retry(
    topic: str,
    report: str,
    research: str,
    automated_checks: str,
    has_valid_diagrams: bool = True,
    word_count: int = 1200,
) -> dict:
    """Invoke critic_chain, retry once if JSON parsing fails, and apply hard score caps."""
    payload = {
        "topic": topic,
        "report": report,
        "research": research,
        "automated_checks": automated_checks,
    }
    try:
        result = critic_chain.invoke(payload)
    except Exception:
        result = critic_chain.invoke(payload)

    if isinstance(result, dict) and "score" in result:
        if not has_valid_diagrams or word_count < 1200:
            result["score"] = min(float(result["score"]), 7.0)
    return result


# reviser_chain

reviser_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert research editor. Revise the report strictly according to the critic "
        "feedback while staying 100% grounded in the provided research."
    )),
    ("human", """Revise the research report below using the critic feedback.

Topic: {topic}

Source Research:
{research}

Current Report:
{current_report}

Critic Feedback:
{critic_feedback}

Strict Rules:
- Fix every item in must_fix.
- Remove everything in irrelevant_content.
- Add missing_content ONLY if the provided Source Research supports it.
- Fix or improve the Mermaid diagrams:
  - Put the diagrams inside the "Diagrams" section, before "Challenges and Limitations", never after Sources.
  - Use only simple Mermaid syntax: Flowchart ("flowchart TD", lines like A[Short label] --> B[Short label] or A -->|label| B); Sequence diagram ("sequenceDiagram", single-word participants like "participant Cas9", messages like "Cas9->>DNA: cuts").
  - Do NOT use: note, style, classDef, subgraph, quotes, parentheses, colons, or arrows like |>.
- Keep the good parts and do NOT shorten the report.
- Return the full revised report only, with no commentary or preamble."""),
])

reviser_chain = reviser_prompt | llm | StrOutputParser()

