# LangGraph Learning Journey

Hands-on notebooks from my LangGraph learning. Each notebook builds one workflow with working code, going from simple Python graphs to LLM-powered chatbots, tools, RAG, human-in-the-loop, and subgraphs using Google Gemini.

## Notebooks

| Notebook | What it covers |
|----------|----------------|
| `bmi_workflow.ipynb` | My first graph: state, nodes, and edges to calculate BMI |
| `llm_workflow.ipynb` | Using an LLM inside a LangGraph node |
| `prompt_chaining.ipynb` | Chaining multiple LLM calls, where one node's output feeds the next |
| `batsman_workflow.ipynb` | Parallel workflow computing several cricket stats from one input |
| `6_quadratic_equation.ipynb` | Conditional edges: different paths depending on the equation's result |
| `upsc_workflow.ipynb` | LLM workflow with several evaluation steps combined into one result |
| `7_review_reply.ipynb` | Review reply system: sentiment detection, issue diagnosis, and a drafted response |
| `8_X_post_generator.ipynb`| Focused on iterative workflow with langgraph|
|`9_basic_chatbhot.ipynb`| Building a basic chatbot with langgraph with memory using MemorySaver()| 
## Concepts Practiced

- State management with `TypedDict`
- Nodes and edges
- Sequential, parallel, and conditional workflows
- Structured output from LLMs (Pydantic schemas)
- Prompt chaining
- Chatbots with memory and persistence
- Tool calling
- RAG
- Human-in-the-loop
- Subgraphs
- LLM calls with Google Gemini (`ChatGoogleGenerativeAI`)
## Setup

```bash
pip install langgraph langchain langchain-google-genai python-dotenv pydantic
```

Create a `.env` file in the project folder with your Google API key:

```
GOOGLE_API_KEY=your_key_here
```

The `.env` file is not uploaded to this repo.

## Next Steps

- Build a full project (agent with routing) using LangGraph
