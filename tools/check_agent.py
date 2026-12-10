"""Does this file follow the submission rules?   python tools/check_agent.py path/to/agent.py

Reads the file, does not run it. This is a help for participants, NOT a security boundary:
the server must still run submissions isolated (see docs/agents.md).
"""
import ast
import sys

ALLOWED = set(sys.stdlib_module_names) | {"numpy", "PIL"}
ARENA = {"arena.agent_api", "arena.llm", "arena.mapdata"}     # mapdata: reading the map files


def problems(source: str) -> list:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"line {error.lineno}: {error.msg}"]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = ["." if node.level else node.module]
        else:
            continue
        found += [f"line {node.lineno}: import of '{name}' is not allowed" for name in names
                  if name not in ARENA and name.split(".")[0] not in ALLOWED]
    if not any(isinstance(node, ast.ClassDef) and node.name == "Agent" for node in tree.body):
        found.append("there is no class Agent")
    return found


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as file:
        result = problems(file.read())
    print("\n".join(result) or "OK")
    sys.exit(1 if result else 0)
