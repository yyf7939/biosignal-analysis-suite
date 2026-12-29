"""Run the BioSignal CLI from a checkout or an installed distribution."""
from pathlib import Path
import sys


def main():
    if sys.version_info < (3, 11):
        sys.exit("BioSignal requires Python 3.11 or later.")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    # Resolve from this skill, never by searching the caller's data directory.
    agents = Path(__file__).resolve().parents[3]
    root = agents.parent
    if (agents.name == ".agents" and root != Path.home().resolve()
            and (root / "biosig/cli.py").is_file()
            and (root / "biosig/resources/schemas/analysis-request.schema.json").is_file()
            and (root / "pyproject.toml").is_file()):
        sys.path.insert(0, str(root))
        stats = root / "packages/bsstats/src"
        if sys.argv[1:2] == ["stats"] and (stats / "bsstats/cli.py").is_file():
            sys.path.insert(0, str(stats))

    try:
        from biosig.cli import main as cli
        return cli()
    except ModuleNotFoundError as exc:
        print(f"Missing module {exc.name!r} in {sys.executable}. "
              "Check the BioSignal installation and the selected environment.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
