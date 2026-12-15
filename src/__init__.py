import os
import subprocess

# Engine version, saved in every tournament log (`generator.version`) to name
# the release that wrote the file; ENGINE_COMMIT below names the code that
# paired each round. Set it to the release number in the same commit that adds
# the release to CHANGELOG.md; between releases it is the next version with a
# ".dev0" suffix.
__version__ = "4.1.0.dev0"


def _engine_commit() -> str | None:
    """The git commit of the code in this directory, or None if unknown.

    EDH_ENGINE_COMMIT names it where the code runs without its git repository.
    Unknown also when this directory has uncommitted changes: no commit then
    names the code that runs.
    """
    if given := os.environ.get("EDH_ENGINE_COMMIT"):
        return given

    def git(*args: str) -> str:
        # Without GIT_*, which names another repository inside a git hook.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        return subprocess.run(
            ["git", "-C", os.path.dirname(os.path.abspath(__file__)), *args],
            env=env, capture_output=True, text=True, check=True, timeout=5,
        ).stdout

    try:
        # The prefix is "src/" unless a copy of the engine lies in another
        # project's repository, whose commit says nothing about the engine.
        prefix, commit = git("rev-parse", "--show-prefix", "HEAD").splitlines()
        if prefix != "src/" or git("status", "--porcelain", "--", "."):
            return None
        return commit
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


# Read at import, so it names the code that is loaded. Saved with every round
# this process pairs (`rounds[].engine_commit`).
ENGINE_COMMIT = _engine_commit()
