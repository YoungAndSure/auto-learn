import argparse
import os
import re
import sys
from pathlib import Path
from uuid import uuid4

from .runtime import create, run
from .session import CONTROL, parse
from .storage import Files
from .strategies import STRATEGIES


def parser():
    p = argparse.ArgumentParser(description="Auto Learn · 材料 → 问题 → 认知 → 核验")
    p.add_argument("--root", type=Path, default=Path(os.getenv("LEARN_HOME", "learning")))
    subs = p.add_subparsers(dest="cmd", required=True)
    new = subs.add_parser("new", help="导入材料，生成计划")
    new.add_argument("source", help="本地文件或目录、公开 HTTPS 网页或 GitHub 仓库")
    new.add_argument("--id", default=uuid4().hex[:10])
    new.add_argument("--kind", choices=["book", "article"])
    new.add_argument("--mode", choices=list(STRATEGIES))
    new.add_argument("--goal", default="")
    new.add_argument("--start-at", default="")
    new.add_argument("--end-at", default="")
    new.add_argument("-q", "--question", action="append", dest="questions", default=[])
    new.add_argument("--seed", default="", help="已有认知")
    new.add_argument("--context", default="", help="基础、范围、反馈偏好")
    new.add_argument("--direct", action="store_true", help="跳过确认，直接开始")
    new.add_argument(
        "--provider", choices=["ollama", "codex", "anthropic", "openai"], default="ollama"
    )
    new.add_argument("--model")
    new.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    new.add_argument("--web", action="store_true", help="启用 Brave 公网检索，需要 BRAVE_API_KEY")
    new.add_argument(
        "--reference", dest="references", action="append", default=[], help="额外 HTTPS 参考页"
    )
    new.add_argument("--once", action="store_true", help="在首次等待输入时退出")
    resume = subs.add_parser("resume", help="接续学习")
    resume.add_argument("id")
    resume.add_argument("--once", action="store_true")
    sub = subs.add_parser("reply", help="仅提交一次回答")
    sub.add_argument("id")
    sub.add_argument("text")
    sub.add_argument("--ticket", required=True)
    subs.add_parser("list", help="列出任务")
    return p


def main():
    args = parser().parse_args()
    if args.cmd == "list":
        for file in sorted(args.root.glob("*/session.json")):
            event = Files(file.parent).last_event()
            print(
                file.parent.name,
                event["phase"] if event else "初始化",
                event["goal"] if event else "",
            )
        return
    if not re.fullmatch(r"[\w-]{1,80}", args.id):
        sys.exit("任务名只能包含文字、数字、下划线或短横线")
    root = args.root / args.id
    if args.cmd == "new":
        if (
            args.mode
            or args.start_at
            or args.end_at
            or (not args.kind and args.source.lower().split("?")[0].endswith((".epub", ".pdf")))
        ):
            args.kind = "book"
        if args.mode in ("goal", "question") and not (args.goal or args.questions):
            sys.exit("请提供目标或问题")
        if args.web and not os.getenv("BRAVE_API_KEY"):
            sys.exit("--web 需要 BRAVE_API_KEY")
        if not args.source.startswith("https://"):
            path = Path(args.source).expanduser()
            if not path.exists():
                sys.exit("材料路径不存在，请提供本地路径或 HTTPS 地址。")
            args.source = str(path.resolve())
        if not args.model:
            args.model = {
                "ollama": "qwen3:8b",
                "codex": "default",
                "openai": os.getenv("OPENAI_MODEL"),
                "anthropic": os.getenv("ANTHROPIC_MODEL"),
            }[args.provider]
        if not args.model:
            sys.exit("请用 --model 指定模型")
        if root.exists():
            sys.exit(f"任务已存在。请用 learn resume {args.id} 继续。")
        fs = create(root, {k: v for k, v in vars(args).items() if k not in ("cmd", "root", "once")})
    else:
        fs = Files(root)
        if not fs.exists("session.json"):
            sys.exit("任务不存在。用 learn list 查看。")
    print(f"学习记录 · {root}  模型 · {fs.read('session.json')['model']}", flush=True)
    try:
        if args.cmd == "reply":
            state = run(fs, args.text, args.ticket)
        else:
            state = run(fs)
        once = args.cmd == "reply" or args.once
        if not once:
            print(CONTROL)
        while True:
            print("\n" + state["prompt"], flush=True)
            if state["phase"] == "done" or once:
                if state["action"] != "end":
                    print("ticket", state["ticket"])
                if state["phase"] != "done" or once or state["action"] == "end":
                    return
            text = input("\n你 › ")
            if not text.strip():
                continue
            if parse(text)[0] == "pause":
                break
            if parse(text)[0] == "answer":
                print("正在核查回答与依据…", flush=True)
            state = run(fs, text, state["ticket"])
    except (KeyboardInterrupt, EOFError):
        print()
    except Exception as e:  # noqa: BLE001 - user-facing CLI boundary
        print(f"未完成 · {e}\n修正后运行 learn resume {args.id}", file=sys.stderr)
        raise SystemExit(1) from None
    print(f"已暂停。下次运行 learn resume {args.id}")


if __name__ == "__main__":
    main()
