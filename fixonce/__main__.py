import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from .bench import benchmark
from .memory import LocalMemory


async def run(args) -> None:
    memory = None
    if args.memory == "meko":
        from .meko import MekoMemory

        memory = await MekoMemory.connect_from_env()
    try:
        if args.command == "setup":
            print(await memory.setup())
        elif args.command == "bench":
            print(await benchmark(memory, args.offline, args.faults, Path(args.out)))
        else:
            from .web import serve

            if memory is None:
                Path("state").mkdir(exist_ok=True)
                memory = LocalMemory("state/memory.db")
            await serve(memory, args.offline, args.host, args.port)
    finally:
        if memory:
            await memory.close()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="fixonce", description=__import__("fixonce").__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    default = "meko" if os.getenv("MEKO_API_KEY") else "local"
    serve = sub.add_parser("serve", help="open the support desk in a browser")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    bench = sub.add_parser("bench", help="compare the same tickets with and without memory")
    bench.add_argument(
        "--faults", type=int, help="small run: two tickets for each of the first N faults"
    )
    bench.add_argument("--out", default="docs")
    for p in (serve, bench):
        p.add_argument("--offline", action="store_true", help="rules instead of a language model")
        p.add_argument("--memory", choices=("local", "meko"), default=default)
    setup = sub.add_parser("setup", help="create a Meko datapack and upload the help center")
    setup.set_defaults(memory="meko")
    try:
        asyncio.run(run(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
