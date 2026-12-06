import json
import os
import re
import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from agents import build_reader_agent, build_search_agent, writer_chain, run_critic_with_retry, reviser_chain, llm
from pdf_export import render_mermaid_png
from tools import web_search


@retry(
    retry=retry_if_exception_type(openai.RateLimitError),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def _call_with_rate_limit_retry(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _invoke_with_retry(fn, *args, **kwargs):
    """Call fn with tenacity rate-limit retry and 1 retry if it returns empty text."""
    result = _call_with_rate_limit_retry(fn, *args, **kwargs)
    if result is None or (isinstance(result, str) and not result.strip()):
        result = _call_with_rate_limit_retry(fn, *args, **kwargs)
    return result


def _trim_research_evenly(scraped_content: str, max_chars: int = 18000) -> str:
    """If scraped_content exceeds max_chars, trim each SOURCE chunk evenly instead of cutting off the end."""
    if not scraped_content or len(scraped_content) <= max_chars:
        return scraped_content
    parts = re.split(r"(?=SOURCE:\s*)", scraped_content)
    chunks = [p for p in parts if p.strip()]
    if len(chunks) <= 1:
        return scraped_content[:max_chars]
    per_chunk = max(500, max_chars // len(chunks))
    return "\n\n".join(chunk[:per_chunk].rstrip() for chunk in chunks)


def _extract_score(critic_text: str):
    """Extract numeric score from critic feedback if present."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", critic_text or "")
    return float(match.group(1)) if match else None


VALID_MERMAID_KEYWORDS = (
    "flowchart",
    "graph",
    "sequenceDiagram",
    "timeline",
    "mindmap",
    "gantt",
    "classDiagram",
    "stateDiagram",
)


def sanitize_mermaid(report: str) -> str:
    """Clean common LLM Mermaid syntax issues in every ```mermaid block."""
    def _clean_block(match: re.Match) -> str:
        body = match.group(1).replace("|>", "|")
        lines = body.splitlines()
        is_sequence = any(l.strip().startswith("sequenceDiagram") for l in lines)
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            if re.match(r"^(note|style|classDef|subgraph|end)\b", stripped, flags=re.IGNORECASE):
                continue
            if is_sequence:
                seq_as = re.match(r"^(\s*participant\s+)(.+?)(\s+as\s+.+)$", line, flags=re.IGNORECASE)
                if seq_as:
                    pid = re.sub(r"\W+", "_", seq_as.group(2).strip()).strip("_") or "P"
                    line = f"{seq_as.group(1)}{pid}{seq_as.group(3)}"
            # Remove quotes and parentheses inside node labels [...] and edge labels |...|
            line = re.sub(
                r"\[([^\]]*)\]",
                lambda m: "[" + m.group(1).replace('"', "").replace("'", "").replace("(", "").replace(")", "") + "]",
                line,
            )
            line = re.sub(
                r"\|([^\|]*)\|",
                lambda m: "|" + m.group(1).replace('"', "").replace("'", "").replace("(", "").replace(")", "") + "|",
                line,
            )
            cleaned_lines.append(line)
        return "```mermaid\n" + "\n".join(cleaned_lines).strip() + "\n```"

    return re.sub(r"```mermaid\s*\n(.*?)```", _clean_block, report or "", flags=re.DOTALL | re.IGNORECASE)


def validate_mermaid(report: str) -> list[str]:
    """Find every ```mermaid block in report and return a list of validation problems."""
    problems = []
    blocks = re.findall(r"```mermaid\s*\n(.*?)```", report or "", flags=re.DOTALL | re.IGNORECASE)

    if len(blocks) < 2:
        problems.append(f"Expected at least 2 mermaid diagrams, found {len(blocks)}.")

    for idx, block in enumerate(blocks, start=1):
        stripped = block.strip()
        if not stripped:
            problems.append(f"Mermaid diagram #{idx} is empty.")
            continue
        first_word = stripped.split()[0]
        if first_word not in VALID_MERMAID_KEYWORDS:
            problems.append(
                f"Mermaid diagram #{idx} starts with '{first_word}', "
                f"expected one of: {', '.join(VALID_MERMAID_KEYWORDS)}."
            )
            continue
        _, status = render_mermaid_png(stripped)
        if status == "invalid":
            problems.append(f"Mermaid diagram #{idx} failed rendering on mermaid.ink (HTTP 400).")

    return problems


def _merge_search_results(raw_outputs: list[str]) -> str:
    """Merge search result blocks and remove duplicate URLs while preserving order."""
    seen_urls = set()
    unique_blocks = []
    for raw in raw_outputs:
        for block in raw.split("\n----\n"):
            block = block.strip()
            if not block:
                continue
            url_match = re.search(r"^URL:\s*(\S+)", block, re.MULTILINE)
            url = url_match.group(1) if url_match else None
            if url:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
            unique_blocks.append(block)
    return "\n----\n".join(unique_blocks)


def _fix_or_drop_broken_diagrams(report: str) -> str:
    """After the loop, try up to 2 small LLM rewrites per invalid Mermaid diagram; drop it (and its caption) if still invalid."""
    pattern = re.compile(r"```mermaid\s*\n(.*?)```(\s*\n(?:\*[^\n]+\*|Caption:[^\n]+))?", flags=re.DOTALL | re.IGNORECASE)

    def _process(match: re.Match) -> str:
        code = (match.group(1) or "").strip()
        caption = match.group(2) or ""
        _, status = render_mermaid_png(code)
        if status != "invalid":
            return match.group(0)

        current_code = code
        for _ in range(2):
            try:
                resp = _invoke_with_retry(
                    llm.invoke,
                    "Rewrite only this Mermaid diagram using the simplest valid syntax, return only the code.\n\n"
                    + current_code,
                )
                fixed = getattr(resp, "content", str(resp)).strip()
                fixed = re.sub(r"^```(?:mermaid)?\s*\n?", "", fixed, flags=re.IGNORECASE)
                fixed = re.sub(r"\n?```$", "", fixed).strip()
                sanitized_block = sanitize_mermaid(f"```mermaid\n{fixed}\n```")
                inner = re.sub(r"^```mermaid\s*\n?|```$", "", sanitized_block, flags=re.IGNORECASE).strip()
                _, new_status = render_mermaid_png(inner)
                if new_status != "invalid":
                    return f"```mermaid\n{inner}\n```{caption}"
                current_code = inner
            except Exception:
                pass

        return ""

    return pattern.sub(_process, report or "")


def run_research_pipeline(topic: str, on_progress=None, max_iterations: int = 2, threshold: float = 7.5) -> dict:
    """Run the search -> reader -> writer -> critic pipeline and return structured results."""
    def _notify(stage: str, payload):
        if on_progress is not None:
            on_progress(stage, payload)

    try:
        # step 1 - search agent working
        print("\n" + " =" * 50)
        print("step 1 - search agent is working ...")
        print("=" * 50)

        queries = [
            topic,
            f"{topic} latest developments",
            f"{topic} challenges and limitations",
        ]
        raw_searches = [web_search.invoke(q) for q in queries]
        search_results = _merge_search_results(raw_searches)
        _notify("search", search_results)

        print("\n search result ", search_results)

        # step 2 - reader agent
        print("\n" + " =" * 50)
        print("step 2 - Reader agent is scraping top resources ...")
        print("=" * 50)

        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the top 3 distinct URLs and scrape each one for deeper content. "
                f"Label each scraped chunk with 'SOURCE: <url>'.\n\n"
                f"Search Results:\n{search_results}"
            )]
        })
        scraped_content = reader_result["messages"][-1].content
        _notify("reader", scraped_content)

        print("\nscraped content: \n", scraped_content)

        # step 3 - writer chain
        print("\n" + " =" * 50)
        print("step 3 - Writer is drafting the report ...")
        print("=" * 50)

        trimmed_scraped = _trim_research_evenly(scraped_content)
        research_combined = (
            f"SEARCH RESULTS : \n {search_results} \n\n"
            f"DETAILED SCRAPED CONTENT : \n {trimmed_scraped}"
        )

        report = _invoke_with_retry(
            writer_chain.invoke,
            {
                "topic": topic,
                "research": research_combined,
            },
        )
        _notify("writer", report)

        print("\n Final Report\n", report)

        # step 4 - critic & revision loop (max 2 revisions)
        print("\n" + " =" * 50)
        print("step 4 - critic & revision loop ")
        print("=" * 50)

        max_iterations = min(max_iterations, 2)
        drafts = []
        critiques = []
        scores = []
        revisions = 0
        best_score = -1.0
        best_report = report
        stop_reason = "max_iterations_reached"

        while True:
            report = sanitize_mermaid(report)
            mermaid_issues = validate_mermaid(report)
            word_count = len((report or "").split())
            diagram_status = "\n".join(mermaid_issues) if mermaid_issues else "All mermaid diagrams passed validation."
            automated_checks = f"Word count: {word_count} (minimum 1200)\nDiagram validation:\n{diagram_status}"
            feedback = _invoke_with_retry(
                run_critic_with_retry,
                topic=topic,
                report=report,
                research=research_combined,
                automated_checks=automated_checks,
                has_valid_diagrams=not bool(mermaid_issues),
                word_count=word_count,
            )
            drafts.append(report)
            critiques.append(feedback)
            score = float(feedback.get("score", 0)) if isinstance(feedback, dict) else float(_extract_score(str(feedback)) or 0)
            scores.append(score)
            _notify("critic", feedback)

            if score > best_score:
                best_score = score
                best_report = report

            if score >= threshold:
                stop_reason = "threshold_met"
                break
            if revisions >= max_iterations:
                stop_reason = "max_iterations_reached"
                break

            revisions += 1
            report = _invoke_with_retry(
                reviser_chain.invoke,
                {
                    "topic": topic,
                    "research": research_combined,
                    "current_report": report,
                    "critic_feedback": json.dumps(feedback, indent=2) if isinstance(feedback, dict) else str(feedback),
                },
            )
            _notify("writer", report)

        best_report = _fix_or_drop_broken_diagrams(best_report)

        print("Scores:", " -> ".join(str(s) for s in scores))

        return {
            "search_results": search_results,
            "scraped_content": scraped_content,
            "drafts": drafts,
            "critiques": critiques,
            "scores": scores,
            "final_report": best_report,
            "final_score": best_score,
            "iterations_used": revisions,
            "stop_reason": stop_reason,
        }

    except openai.NotFoundError as e:
        configured_model = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")
        print(f"\n[ERROR] OpenRouter Model Not Found (404): The model '{configured_model}' does not exist or your API key lacks access.")
        print(f"Details: {e}")
        print("Action: Set OPENROUTER_MODEL in your .env file to a supported model (e.g. 'deepseek/deepseek-chat').")
        raise
    except Exception as e:
        print(f"\n[ERROR] Research pipeline failed: {e}")
        raise



if __name__ == "__main__":
    topic = input("\n Enter a research topic : ")
    run_research_pipeline(topic)

