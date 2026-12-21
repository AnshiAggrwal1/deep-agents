from langchain.chat_models import init_chat_model
import os
import dotenv
from tools import fetch_text_from_url
from System_prompt import SYSTEM_PROMPT

from langgraph.checkpoint.memory import InMemorySaver

from langchain.agents import create_agent
from deepagents import create_deep_agent

dotenv.load_dotenv()

model = init_chat_model(
    "openai:gpt-5-2",
    temperature = 0.5,
    timeout = 300,
    base_url = os.getenv("OPENAI_BASE_URL"),
    max_tokens = 25000
)

# memory is saved in inmemory saver in RAM and this is for that particular thread only
checkpointer = InMemorySaver()

agent = create_agent(
    model = model,
    tools = [fetch_text_from_url],
    system_prompt = SYSTEM_PROMPT,
    checkpointer=checkpointer
)

deep_agent = create_deep_agent(
    model = model,
    tools = [fetch_text_from_url],
    system_prompt = SYSTEM_PROMPT,
    checkpointer=checkpointer
)

content = f""" Project Gutenberg hosts a full plain-text copy of F. Scott Fitzgerald's The Great Gatsby.
URL: https://www.gutenberg.org/files/64317/64317-0.txt

Answer as much as you can:

1) How many lines in the complete Gutenberg file contain the substring `Gatsby` (count lines, not occurrences within a line, each line ends with a line break).
2) The 1-based line number of the first line in the file that contains `Daisy`.
3) A two-sentence neutral synopsis.

Do your best on (1) and (2). If  at any point you realize you cannot **verify** an exact answer with your available tools and reasoning, 
do not fabricate numbers: use 'null' for that field and spell out the limitation in 
`how_you_computed_counts`. If you encounter any errors please report what the error was and what the error message was.
"""

print("Running create_agent...", flush = True)
agent_result = agent.invoke(
    {
        "messages": [{
            "role":"user", 
            "content":content
        }]
    },
    config = {"configurable":{
        "thread_id": "research_agent_thread"
    }}
)

print("Running create_deep_agent...", flush = True)
deep_agent_result = deep_agent.invoke(
    {
        "messages":[{
            "role":"user",
            "content":content
        }]
        
    },
    config = {"configurable":{
            "thread_id": "research_agent_thread_da"
        }}
)


print("\ncreate_agent:")
print(agent_result["messages"][-1].content)
print("\ncreate_deep_agent:")   
print(deep_agent_result["messages"][-1].content)


'''
The key difference between a standard Agent and a 
Deep Agent is not just reasoning ability, but also 
the additional capabilities available to the Deep Agent. 
While a standard LangChain Agent can use the tools explicitly provided to it, 
a Deep Agent comes with built-in planning, context management, 
file-system operations (e.g., grep/read_file), task decomposition, 
and the ability to delegate work to specialized sub-agents. 
These extra tools and orchestration capabilities allow it to handle large documents, 
complex multi-step research tasks, and produce more accurate, verifiable results with minimal 
custom implementation.
'''

