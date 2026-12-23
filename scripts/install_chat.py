"""Install the chat skill and an isolated, locked runtime without modifying global commands."""

import os
import shutil
import subprocess
from pathlib import Path

project = Path(__file__).resolve().parents[1]
app = Path.home() / ".local/share/auto-learn/runtime"
skill = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")) / "skills/auto-learn"
if app.exists() or skill.exists():
    raise SystemExit("已存在同名应用环境或技能，未覆盖。")
env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(app)}
subprocess.run(
    ["uv", "sync", "--locked", "--no-dev", "--no-editable", "--python", "3.12"],
    cwd=project,
    env=env,
    check=True,
)
shutil.copytree(project / "skills/auto-learn", skill)
print(skill)
