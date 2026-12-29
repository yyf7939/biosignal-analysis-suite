"""Interactive first-run example. Use from the project root in a terminal."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Match the local package used by "python -m biosig" in the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biosig.review import render  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="预览新分析，确认后按严格交付模式执行。")
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", help="新的或空的输出目录")
    args = parser.parse_args()
    cli = [sys.executable, "-X", "utf8", "-m", "biosig"]
    plan = subprocess.run(
        [*cli, "plan", "--request", args.request, "--json"],
        stdout=subprocess.PIPE, encoding="utf-8",
    )
    if plan.returncode:
        print(plan.stdout, file=sys.stderr, end="")
        return plan.returncode
    payload = json.loads(plan.stdout)
    preview = dict(payload["metadata"]["analysis_preview"])
    token = preview.pop("confirmation_token", None)
    if not token:
        print("没有可用的计划确认码，请检查当前版本和请求。", file=sys.stderr)
        return 2
    print(f"请求文件 {args.request}")
    print("\n".join(render(preview)))
    try:
        answer = input("确认运行以上分析？输入 yes 继续，其他输入取消。").strip().casefold()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer != "yes":
        print("已停止，尚未开始分析。")
        return 2
    command = [
        *cli, "run", "--request", args.request,
        "--confirm-plan", token, "--require-complete",
    ]
    if args.out:
        command.extend(["--out", args.out])
    return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
