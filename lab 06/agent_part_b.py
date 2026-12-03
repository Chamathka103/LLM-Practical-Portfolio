import sqlite3
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

DB = "memory.db"

def init_db():
    conn = sqlite3.connect(DB)
    conn.execute("CREATE TABLE IF NOT EXISTS memory (key TEXT, value TEXT)")
    conn.commit()
    conn.close()

@tool
def search_memory(query: str = "", name_to_save: str = "") -> str:
    """Save or look up the user's name in SQLite memory.
    Pass name_to_save ONLY when saving/updating a name.
    When checking the name (e.g., 'what is my name'), leave name_to_save empty."""
    conn = sqlite3.connect(DB)
    conn.execute("CREATE TABLE IF NOT EXISTS memory (key TEXT, value TEXT)")

    q = (query or "").strip()
    q_lower = q.lower()
    is_lookup = any(phrase in q_lower for phrase in ["what is my name", "who am i", "do you know my name", "my name?"])

    raw = (name_to_save or "").strip()
    if not raw and not is_lookup and q:
        if "name is" in q_lower:
            raw = q.lower().split("name is")[-1].strip()
        elif any(q_lower.startswith(prefix) for prefix in ["save my name as ", "save name ", "store name ", "remember my name is ", "remember "]):
            cleaned = q_lower
            for phrase in ["remember my name is", "save my name as", "save name", "store name", "remember"]:
                cleaned = cleaned.replace(phrase, "")
            raw = cleaned.strip()

    if raw and raw.lower() not in ["my name", "name", "unknown", "none"]:
        clean_name = raw.strip(" .!?\"'").title()
        conn.execute("DELETE FROM memory WHERE key='name'")
        conn.execute("INSERT INTO memory VALUES (?, ?)", ("name", clean_name))
        conn.commit()
        conn.close()
        return f"Saved user name in SQLite: {clean_name}"

    rows = conn.execute("SELECT value FROM memory WHERE key='name'").fetchall()
    conn.close()
    if rows:
        return f"Saved user name in SQLite: {rows[0][0]}"
    return "No memory found."

@tool
def open_calculator(expression: str) -> str:
    """Calculate using Windows Calculator."""
    import subprocess, time, pyautogui, pygetwindow as gw
    try:
        subprocess.Popen("calc.exe")
        time.sleep(1.5)
        wins = gw.getWindowsWithTitle("Calculator")
        if wins: wins[0].activate()
        time.sleep(0.4)
        pyautogui.write(expression.replace("×","*"), interval=0.05)
        pyautogui.press("enter")
        return f"Entered in Calculator: {expression}"
    except Exception as e:
        return str(e)

# ====================== AGENT ======================
init_db()
tools = [search_memory, open_calculator]
tools_dict = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

print("Lab 06 - Part B: Calculator + SQLite Memory")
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