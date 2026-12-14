from agno.agent import Agent
from agno.models.groq import Groq
from dotenv import load_dotenv
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.db.sqlite import SqliteDb

db=SqliteDb(db_file="agent.db")
db.clear_memories()
def build_agent():
    return Agent(
        db=db,
        model=Groq(id="openai/gpt-oss-120b"),
        tools=[DuckDuckGoTools()],
        markdown=True,
        instructions="you are a helpful and expert traven agent.",
        add_datetime_to_context=True,
        add_history_to_context=True,
        enable_agentic_memory=True
    )


groq_agent=build_agent()

groq_agent.print_response("is it safe to visit iruq today?")