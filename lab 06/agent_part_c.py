import sqlite3
from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

DB = "memory.db"
CHROMA_DIR = "./chroma_db"          # change if your folder is different

def init_db():
    conn = sqlite3.connect(DB)
    conn.execute("CREATE TABLE IF NOT EXISTS memory (key TEXT, value TEXT)")
    conn.commit()
    conn.close()

@tool
def search_memory(query: str = "") -> str:
    """Search or save user name in memory."""
    conn = sqlite3.connect(DB)
    if "name is" in query.lower():
        name = query.lower().split("name is")[-1].strip().title()
        conn.execute("DELETE FROM memory WHERE key='name'")
        conn.execute("INSERT INTO memory VALUES (?, ?)", ("name", name))
        conn.commit()
        conn.close()
        return f"Saved user name in SQLite: {name}"
    
    rows = conn.execute("SELECT value FROM memory WHERE key='name'").fetchall()
    conn.close()
    if rows:
        return f"Saved user name in SQLite: {rows[0][0]}"
    return "No memory found."

@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator."""
    import subprocess, time, pyautogui, pygetwindow as gw
    try:
        subprocess.Popen("calc.exe")
        time.sleep(1.4)
        wins = gw.getWindowsWithTitle("Calculator")
        if wins: wins[0].activate()
        time.sleep(0.3)
        pyautogui.write(expression.replace("×","*"), interval=0.04)
        pyautogui.press("enter")
        return f"Entered in Calculator: {expression}"
    except Exception as e:
        return str(e)

@tool
def search_university(query: str) -> str:
    """Search university handbook / knowledge base."""
    try:
        embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
        vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
        docs = vs.similarity_search(query, k=3)
        if not docs:
            return "No relevant information found."
        
        sources = []
        answer_parts = []
        for i, d in enumerate(docs, 1):
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", "?")
            sources.append(f"{src} page {page}")
            answer_parts.append(d.page_content[:300])
        
        result = "Document answer: " + " ".join(answer_parts)[:400]
        result += "\nSources: " + ", ".join(sources)
        return result
    except Exception as e:
        return f"RAG error: {e}"

# ====================== AGENT ======================
init_db()
tools = [search_memory, open_calculator, search_university]
tools_dict = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

print("Lab 06 - Part C: RAG-Powered AI Agent")
print("Type 'exit' to stop.\n")

while True:
    user = input("You: ").strip()
    if user.lower() in ["exit", "quit"]:
        break

    messages = [HumanMessage(content=user)]
    response = llm.invoke(messages)

    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"Tool: {tc['name']} | Result: ", end="")
            result = tools_dict[tc['name']].invoke(tc['args'])
            print(result)
            messages.append(response)
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        
        final = llm.invoke(messages)
        print(f"Agent: {final.content}\n")
    else:
        print(f"Agent: {response.content}\n")