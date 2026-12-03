import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# ====================== TOOLS ======================
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter the expression."""
    try:
        subprocess.Popen("calc.exe")
        time.sleep(1.5)
        windows = gw.getWindowsWithTitle("Calculator")
        if windows:
            windows[0].activate()
            time.sleep(0.5)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.press("delete")
        pyautogui.write(expression.replace("×", "*").replace("÷", "/"), interval=0.05)
        pyautogui.press("enter")
        return f"Entered in Calculator: {expression}"
    except Exception as e:
        return f"Error: {e}"

@tool
def get_date_time() -> str:
    """Get current date and time in Sri Lanka."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %I:%M %p (Sri Lanka)")

@tool
def open_notepad(text: str) -> str:
    """Open Notepad and type the given text."""
    try:
        subprocess.Popen("notepad.exe")
        time.sleep(1.2)
        windows = gw.getWindowsWithTitle("Untitled - Notepad")
        if windows:
            windows[0].activate()
            time.sleep(0.3)
        pyautogui.write(text, interval=0.03)
        return "Opened Notepad and typed the text."
    except Exception as e:
        return f"Error: {e}"

@tool
def create_text_file(filename: str, content: str) -> str:
    """Create a text file with the given content."""
    path = Path(filename)
    path.write_text(content, encoding="utf-8")
    return f"Created: {path.resolve()}"

@tool
def search_files(pattern: str = "*.txt") -> str:
    """Search for files matching the pattern in current directory."""
    files = list(Path(".").rglob(pattern))
    if not files:
        return "No files found."
    return f"Found {len(files)} file(s): " + ", ".join(f.name for f in files[:10])

@tool
def get_system_information() -> str:
    """Get computer specifications."""
    info = f"Operating System: {platform.system()} {platform.release()}; "
    info += f"Processor: {platform.processor()}; "
    try:
        import psutil
        mem = psutil.virtual_memory()
        info += f"CPU cores: {psutil.cpu_count()}; RAM: {round(mem.total / (1024**3), 1)} GB"
    except:
        pass
    return info

# ====================== AGENT ======================
tools = [open_calculator, get_date_time, open_notepad, create_text_file, search_files, get_system_information]
tools_dict = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

print("Lab 06 - Part A: Tool-Using AI Agent")
print("Type 'exit' to stop.\n")

while True:
    user = input("You: ").strip()
    if user.lower() in ["exit", "quit"]:
        break

    messages = [HumanMessage(content=user)]
    response = llm.invoke(messages)

    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print(f"Tool: {tool_name} | Result: ", end="")
            
            result = tools_dict[tool_name].invoke(tool_args)
            print(result)
            
            messages.append(response)
            messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        
        final = llm.invoke(messages)
        print(f"Agent: {final.content}\n")
    else:
        print(f"Agent: {response.content}\n")