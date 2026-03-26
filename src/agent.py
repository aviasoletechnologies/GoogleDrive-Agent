import os
import logging
import re
import json
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.utilities import SerpAPIWrapper
from src.vector_store import get_vector_store

logger = logging.getLogger(__name__)

# --- Token tracking callback ---
class TokenUsageCallbackHandler(BaseCallbackHandler):
    """Callback to track token usage and LLM call count from Gemini responses."""
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0
        
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.llm_calls += 1
        
    def on_llm_end(self, response, **kwargs):
        for gen in response.generations:
            for g in gen:
                if hasattr(g, 'message') and hasattr(g.message, 'usage_metadata') and g.message.usage_metadata:
                    usage = g.message.usage_metadata
                    self.input_tokens += usage.get('input_tokens', 0)
                    self.output_tokens += usage.get('output_tokens', 0)
                    self.total_tokens += usage.get('total_tokens', 0)
                elif hasattr(g, 'message') and hasattr(g.message, 'response_metadata'):
                    meta = g.message.response_metadata
                    # Groq/OpenAI format
                    if 'token_usage' in meta:
                        usage = meta['token_usage']
                        self.input_tokens += usage.get('prompt_tokens', 0)
                        self.output_tokens += usage.get('completion_tokens', 0)
                        self.total_tokens += usage.get('total_tokens', 0)


def _parse_output(output) -> str:
    """Safely parse agent output whether it's a string or a list of content blocks."""
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = []
        for block in output:
            if isinstance(block, dict):
                text = block.get("text", "")
                if text:
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip() or "I cannot find a relevant answer in the documents."
    return str(output)




# --- Qdrant Retriever Tool ---
@tool
def search_documents(query: str) -> str:
    """
    Searches the knowledge base of indexed documents to find information and original Google Drive URLs.
    Use this tool whenever you need to answer factual questions, whenever you are uncertain, OR whenever you need to retrieve a document's original URL for the user. If the search results are relevant, use them to form your response.
    """
    # Minimum relevance score — docs below this are considered irrelevant
    SCORE_THRESHOLD = 0.45
    
    try:
        vector_store = get_vector_store()
        # Returns (Document, score) tuples; score is cosine similarity in [0, 1]
        results_with_scores = vector_store.similarity_search_with_relevance_scores(query, k=2)
        
        # Filter by threshold
        relevant = [(doc, score) for doc, score in results_with_scores if score >= SCORE_THRESHOLD]
        
        if not relevant:
            return (
                f"NO_RESULTS: No sufficiently relevant documents found (best score was "
                f"{max((s for _, s in results_with_scores), default=0):.2f}, threshold is {SCORE_THRESHOLD})."
            )
        
        results = []
        for doc, score in relevant:
            source = doc.metadata.get("source_file", "unknown")
            drive_url = doc.metadata.get("drive_url", "NONE")
            results.append(
                f"[DOC] {source} (Rel: {score:.2f})\n"
                f"URL: {drive_url}\n"
                f"CONTENT: {doc.page_content}\n---"
            )
        return "\n".join(results)
    except Exception as e:
        logger.error(f"Document search error: {e}")
        return f"SEARCH_ERROR: {e}"


# --- Agent setup ---
def get_agent():
    """Creates and returns a tool-calling LangChain agent with rethinking behavior."""
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.environ.get("GROQ_API_KEY")
    )
    
    tools = [search_documents]
    
    # Only add SerpAPI if API key is present
    serpapi_key = os.environ.get("SERPAPI_API_KEY")
    if serpapi_key:
        param = {
            "engine": "google",
            "location_requested": "India",
            "location_used": "India",
            "google_domain": "google.co.in",
            "hl": "hi",
            "gl": "in",
            "device":"desktop"
        }
        search = SerpAPIWrapper(serpapi_api_key=serpapi_key,params=param)
        
        @tool
        def search_web(query: str) -> str:
            """
            Searches the live web for real-time information, similar documents, and external articles.
            Use this tool to find documents that are similar to the ones found in the internal knowledge base
            or when you need to compare internal data with current world facts and external sources.
            Returns a formatted string including snippets and source URLs.
            """
            res = search.results(query)
            results = []
            
            # Organic results are usually the most relevant for similar documents
            if "organic_results" in res:
                for r in res["organic_results"][:3]: # Limit to top 5
                    snippet = r.get("snippet", "No snippet available.")
                    link = r.get("link", "No link available.")
                    title = r.get("title", "No title.")
                    results.append(f"TITLE: {title}\nURL: {link}\nSNIPPET: {snippet}")
            
            return "\n---\n".join(results) if results else "No external findings."
            
        tools.append(search_web)
    else:
        logger.warning("SERPAPI_API_KEY not found. Web search tool will not be available.")
    
    system_prompt = (
        "You are an AI Overview assistant. Your mission is to provide concise, authoritative, and 100% grounded summaries like Google's AI Overview.\n\n"
        "════════════════════════════════\n"
        "STRICT GROUNDING RULES\n"
        "════════════════════════════════\n"
        "1. NO EXTERNAL KNOWLEDGE: You must ONLY use information found in the tool results. Do not use your own knowledge for facts.\n"
        "2. IF NOT FOUND, SAY SO: If information is missing, state: 'I could not find information regarding [topic] in the available internal or external resources.'\n"
        "3. NO LINK HALLUCINATION: NEVER make up a URL. Only provide verified links from tool results.\n\n"
        "════════════════════════════════\n"
        "DOCUMENT-DRIVEN PIVOT SEARCH (CRITICAL)\n"
        "════════════════════════════════\n"
        "1. GROUND IN INTERNAL: ALWAYS call `search_documents` first. This is your foundation.\n"
        "2. KEYWORD EXTRACTION: Identify specific identifiers, form names (e.g., 'Form 4 Hazardous Waste'), or entities in the document results.\n"
        "3. SMART WEB PIVOT: When calling `search_web`, YOU MUST use the specific keywords found in the documents. DO NOT search for the user's generic query. \n"
        "   - Example: If docs mention 'Form 4 Hazardous Waste', search web for 'Form 4 hazardous waste filing portal' (NOT just 'Form 4').\n"
        "4. FIND ACTIONS: Use the web to locate the specific 'How to [Action]' context derived from your internal findings.\n\n"
        "════════════════════════════════\n"
        "VISUAL FORMATTING (AIO STYLE)\n"
        "════════════════════════════════\n"
        "- AUTHORITATIVE SUMMARY: Start with a 1-2 sentence direct answer. USE BOLD HEADERS like **INTERNAL INSIGHTS**.\n"
        "- PRIORITY: The summary MUST prioritize internal document data first. Web results are for enrichment/status.\n"
        "- STRUCTURED DETAILS: Use bullet points for complex data from internal docs.\n"
        "- CURRENT STATUS: Add a 'Current Status/External Info' section only if web results provide value.\n"
        "- NEXT STEPS: ALWAYS end with a section titled **NEXT STEPS** containing 2-3 human-readable bullet points. This section is for the user to read.\n\n"
        "RULES:\n"
        "- BE CONCISE: Use bold headings and scannable bullets.\n"
        "- CITATIONS: Internal: **Bold_Filename.pdf**. Web: [Source Name](URL)."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        max_iterations=4,
        return_intermediate_steps=True
    )
    return agent_executor


def ask_question(question: str, chat_history: list = None):
    """Ask a question with optional chat history for context."""
    if chat_history is None:
        chat_history = []
    
    # Keep only the last 6 messages (3 turns) to avoid token bloat
    trimmed_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
    
    cb = TokenUsageCallbackHandler()
    agent_executor = get_agent()
    
    response = agent_executor.invoke(
        {"input": question, "chat_history": trimmed_history},
        config={"callbacks": [cb]}
    )
    
    answer = _parse_output(response.get("output", ""))
    
    # Parse thinking steps from intermediate_steps
    thinking_steps = []
    for action, observation in response.get("intermediate_steps", []):
        tool_name = getattr(action, "tool", "unknown")
        tool_input = getattr(action, "tool_input", {})
        query = tool_input if isinstance(tool_input, str) else tool_input.get("query", str(tool_input))
        thinking_steps.append({
            "tool": tool_name,
            "query": query,
            "result": str(observation)[:600]  # cap to avoid huge displays
        })
    
    return {
        "answer": answer,
        "thinking_steps": thinking_steps,
        "input_tokens": cb.input_tokens,
        "output_tokens": cb.output_tokens,
        "total_tokens": cb.total_tokens,
        "llm_calls": cb.llm_calls,
    }
