import json

import yt_dlp
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.youtube import YouTubeTools
from dotenv import load_dotenv

load_dotenv()


def get_youtube_comments(url: str, max_comments: int = 40) -> str:
    """Fetch top comments from a YouTube video URL.

    Args:
        url: The YouTube video URL.
        max_comments: Maximum number of top-level comments to retrieve (default 40).

    Returns:
        A compact JSON string with video title, total_fetched count, and comment texts.
    """
    if not url:
        return json.dumps({"error": "No URL provided"})

    limit = max(1, min(max_comments, 80))
    ydl_opts = {
        "getcomments": True,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "extractor_args": {
            "youtube": {
                "max_comments": [str(limit), str(limit), "0", "0"],
                "comment_sort": ["top"],
            }
        },
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        return json.dumps({"error": f"Failed to fetch comments: {exc}"})

    if not info:
        return json.dumps({"error": "Could not extract video information"})

    raw_comments = info.get("comments") or []
    comments = []
    total_chars = 0
    max_total_chars = 9000  # Keep payload well below Groq's 8000 TPM limit

    for comment in raw_comments[:limit]:
        text = " ".join((comment.get("text") or "").split())[:300]
        if not text:
            continue
        if total_chars + len(text) > max_total_chars:
            break
        comments.append(text)
        total_chars += len(text)

    return json.dumps(
        {
            "title": info.get("title"),
            "total_fetched": len(comments),
            "comments": comments,
        },
        ensure_ascii=False,
    )


def youtube_agent() -> Agent:
    """Build an Agno agent capable of analyzing YouTube videos and comments."""
    return Agent(
        name="Youtube Agent",
        role="Analyze YouTube video comments for sentiment percentages and FAQs",
        model=Groq(id="openai/gpt-oss-120b"),
        tools=[YouTubeTools(), get_youtube_comments],
        instructions=[
            "When asked to analyze video comments, always call `get_youtube_comments` first.",
            "Classify every fetched comment as Positive, Negative, or Neutral.",
            "Report exact counts and percentages (Positive %, Negative %, Neutral %) out of `total_fetched`, ensuring they sum to 100%.",
            "Group recurring questions from the comments and summarize the Most Frequently Asked Questions (FAQ) with approximate frequency.",
            "If `total_fetched` is 0 or an error is returned, report that clearly instead of guessing.",
        ],
        markdown=True,
    )


if __name__ == "__main__":
    youtuber = youtube_agent()
    response = youtuber.run(
        "Analyze the comments of this video and give a summary of the most frequently asked questions, "
        "and the percentage of negative, positive, and neutral comments: "
        "https://youtu.be/video-link",
    )
    if response and response.content:
        print(response.content)
    else:
        print(f"No output returned (status={getattr(response, 'status', None)}). Check logs above for API/rate-limit errors.")
