from langchain.agents import create_agent, AgentState
from langchain.tools import tool
from pydantic import BaseModel, Field
import dotenv
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import before_model, after_model

import os

dotenv.load_dotenv()

class Answer(BaseModel):
    response: str
    confidence: float 


class MyState(AgentState):
    user_id: str
    call_count: int

@before_model
def before_(state: MyState, runtime: dict) -> dict:
    current = state.get("call_count", 0)
    return {"call_count": current + 1}


@tool
def summarize(query: str) -> str:
    """Summarize the information asked"""
    return f"Result for {query}"

llm = ChatOpenAI(
    model="gpt-5-2",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://quasarmarket.coforge.com/qag/llmrouter-api/v2"
)

agent = create_agent(
    model = llm,
    tools = [summarize],
    system_prompt="""
        You are a helpful assistant.

        IMPORTANT:
        Return ONLY valid JSON matching this schema:
        {
        "response": "string",
        "confidence": float
        }
    """,
    response_format= Answer,
    state_schema=MyState,
    middleware=[before_]
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user", 
                "content": "Summarize AI trends"
            }
        ],
        "user_id": "anshi1",
        "call_count": 1
    }
)

print(result)



# '''
# Case 1: response_format nahi hai
# agent = create_agent(
#     model="openai:gpt-6.1-sol",
#     tools=tools
# )
 
# result = agent.invoke(...)

# Ab result kuch aisa dikhega (simplified):

# {
#     "messages": [
#         HumanMessage(...),
#         AIMessage(
#             content="AI trends include Agentic AI and RAG"
#         )
#     ]
# }

# Tum access karti:

# result["messages"][-1].content

# Output:

# AI trends include Agentic AI and RAG
# Visual
# result
# │
# └── messages
#      │
#      ├── HumanMessage
#      └── AIMessage
#            │
#            └── content

# Bas itna hi.

# Case 2: response_format laga diya
# class Answer(BaseModel):
#     summary: str
#     confidence: float
 
# agent = create_agent(
#     model="openai:gpt-6.1-sol",
#     tools=tools,
#     response_format=Answer
# )

# Ab invoke:

# result = agent.invoke(...)

# Result now becomes:

# {
#     "messages": [
#         HumanMessage(...),
#         AIMessage(...)
#     ],
 
#     "structured_response": Answer(
#         summary="AI trends include Agentic AI and RAG",
#         confidence=0.92
#     )
# }

# Notice:

# structured_response

# extra aa gaya.

# Visual
# result
# │
# ├── messages
# │
# └── structured_response
#       │
#       ├── summary
#       └── confidence
# LangChain ne add kiya

# Tumne nahi likha:

# result["structured_response"] = ...

# Kahin bhi.

# Fir bhi aa gaya.

# Kyun?

# Kyuki internally LangChain ne response parse karke result dict mein add kar diya.

# Pseudo code:

# model_output = {
#     "summary": "...",
#     "confidence": 0.92
# }
 
# result["structured_response"] = Answer(
#     summary="...",
#     confidence=0.92
# )

# '''
