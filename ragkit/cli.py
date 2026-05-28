"""Command-line interface for ragkit.

    ragkit index <path> [--store .ragstore]
    ragkit ask "<question>" [--store .ragstore] [--top-k 4] [--no-stream]
    ragkit retrieve "<question>" [--store .ragstore]   # show chunks, no LLM call

The ``index`` command needs no API key. ``ask`` calls Claude and therefore needs
``ANTHROPIC_API_KEY`` in the environment (or a ``.env`` file).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import Settings
from .pipeline import RagPipeline


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    try:
        return args.handler(args)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragkit", description=__doc__)
    parser.add_argument("--version", action="version", version=f"ragkit {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_index = sub.add_parser("index", help="Build an index from a file or directory.")
    p_index.add_argument("path", help="File or directory of documents to index.")
    p_index.add_argument("--store", default=".ragstore", help="Where to save the index.")
    p_index.set_defaults(handler=_cmd_index)

    p_ask = sub.add_parser("ask", help="Ask a question against a saved index.")
    p_ask.add_argument("question", help="The question to answer.")
    p_ask.add_argument("--store", default=".ragstore", help="Path to a saved index.")
    p_ask.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    p_ask.add_argument("--no-stream", action="store_true", help="Disable token streaming.")
    p_ask.set_defaults(handler=_cmd_ask)

    p_ret = sub.add_parser("retrieve", help="Show retrieved chunks without calling the LLM.")
    p_ret.add_argument("question", help="The query to retrieve for.")
    p_ret.add_argument("--store", default=".ragstore", help="Path to a saved index.")
    p_ret.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    p_ret.set_defaults(handler=_cmd_retrieve)

    return parser


def _cmd_index(args: argparse.Namespace) -> int:
    settings = Settings()
    path = Path(args.path)
    if path.is_dir():
        pipeline = RagPipeline.from_directory(path, settings=settings)
    else:
        from .loaders import load_file

        pipeline = RagPipeline.from_documents([load_file(path)], settings=settings)
    pipeline.save(args.store)
    print(f"Indexed {len(pipeline.store)} chunks → {args.store}.npz / {args.store}.json")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    pipeline = RagPipeline.load(args.store)
    if args.no_stream:
        answer = pipeline.ask(args.question, top_k=args.top_k)
        print(answer.text)
        _print_citations(answer.citations)
    else:
        for delta in pipeline.ask_stream(args.question, top_k=args.top_k):
            print(delta, end="", flush=True)
        print()
    return 0


def _cmd_retrieve(args: argparse.Namespace) -> int:
    pipeline = RagPipeline.load(args.store)
    hits = pipeline.retrieve(args.question, top_k=args.top_k)
    if not hits:
        print("No chunks retrieved (is the index empty?)")
        return 0
    for i, hit in enumerate(hits, start=1):
        preview = hit.chunk.text.strip().replace("\n", " ")[:160]
        print(f"[{i}] score={hit.score:.3f} source={hit.chunk.source}")
        print(f"    {preview}...")
    return 0


def _print_citations(citations) -> None:
    if not citations:
        return
    print("\nSources:")
    for cite in citations:
        print(f"  [{cite.index}] {cite.source} (score={cite.score:.3f})")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
