import os
import subprocess

from funlog import log_calls
from rich import get_console, reconfigure
from rich import print as rprint

# Update as needed.
SRC_PATHS = ["src", "tests", "devtools"]
DOC_PATHS = ["README.md"]


reconfigure(emoji=not get_console().options.legacy_windows)  # No emojis on legacy windows.


def main():
    rprint()

    errcount = 0
    errcount += run(["codespell", "--write-changes", *SRC_PATHS, *DOC_PATHS])
    errcount += run(["ruff", "check", "--fix", *SRC_PATHS])
    errcount += run(["ruff", "format", *SRC_PATHS])
    # `--level error`: basedpyright exits non-zero on warnings by default, but this
    # project intentionally tolerates a large body of warning-level findings (missing
    # parameter/attribute annotations, implicit overrides, ... across research and model
    # code). The lint gate fails only on errors; warnings stay informational.
    # basedpyright's Node process defaults to a ~2GB V8 heap, which the
    # transformers/torch-heavy import graph overflows (observed as a fatal
    # "JavaScript heap out of memory" crash, exit 250, on CI). Raise the ceiling;
    # an explicitly set NODE_OPTIONS wins.
    os.environ.setdefault("NODE_OPTIONS", "--max-old-space-size=6144")
    errcount += run(["basedpyright", "--level", "error", "--stats", *SRC_PATHS])

    rprint()

    if errcount != 0:
        rprint(f"[bold red]:x: Lint failed with {errcount} errors.[/bold red]")
    else:
        rprint("[bold green]:white_check_mark: Lint passed![/bold green]")
    rprint()

    return errcount


@log_calls(level="warning", show_timing_only=True)
def run(cmd: list[str]) -> int:
    rprint()
    rprint(f"[bold green]>> {' '.join(cmd)}[/bold green]")
    errcount = 0
    try:
        subprocess.run(cmd, text=True, check=True)
    except KeyboardInterrupt:
        rprint("[yellow]Keyboard interrupt - Cancelled[/yellow]")
        errcount = 1
    except subprocess.CalledProcessError as e:
        rprint(f"[bold red]Error: {e}[/bold red]")
        errcount = 1

    return errcount


if __name__ == "__main__":
    exit(main())
