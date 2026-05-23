import os
import subprocess

from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError("Missing API_KEY environment variable.")

# OpenAI model
model = OpenAIChatModel(
    "gpt-4o-mini",
    provider=OpenAIProvider(api_key=API_KEY),
)

agent = Agent(
    model,
    instructions=(
        "You are a programming assistant. "
        "You can read/write files and execute shell commands to help the user complete programming tasks.\n"
        "Workflow: understand the request first, write code, then run and verify. "
        "If there are errors, fix them and retry until correct."
    ),
)


# --- Tools ---
@agent.tool_plain
def read_file(path: str) -> str:
    """Read the contents of a specified file.

    Args:
        path: Path to the file
    """
    try:
        with open(path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: file {path} not found"


@agent.tool_plain
def write_file(path: str, content: str) -> str:
    """Write content to a specified file.

    Args:
        path: Path to the file
        content: Content to write
    """
    with open(path, "w") as f:
        f.write(content)
    return f"Written to {path}"


@agent.tool_plain
def run_command(command: str) -> str:
    """Execute a shell command and return the output.

    Args:
        command: The command to execute
    """
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=10
        )
        output = result.stdout
        if result.returncode != 0:
            output += f"\n[ERROR] {result.stderr}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "[ERROR] Command timed out (10s)"


# --- Run agent ---
history = []
print("Coding Agent started. Type 'q' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.strip() == "q":
        break

    result = agent.run_sync(user_input, message_history=history)
    history = result.all_messages()
    print(f"AI: {result.output}\n")
