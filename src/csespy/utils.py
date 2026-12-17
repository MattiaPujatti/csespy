import os
from pathlib import Path


def _human_size(n):
    """Format a byte count as a short human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _folder_size(path):
    """Total size in bytes of all files under `path`, recursively.

    Symlinks are not followed, and unreadable entries are skipped,
    so the result is a lower bound when permissions are missing.
    """
    total = 0
    stack = [path]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def tree(path, max_depth=8, max_files=10, show_count=False, show_size=False,
         prefix="", depth=0):
    """Print a directory tree, similar to the Unix `tree -L` command.

    Folders are marked with a trailing '/'. Optionally, the number of
    entries they contain and, for leaf folders (those at the deepest
    level), their total size are shown in parentheses. All levels are
    shown in full except the deepest one, where each folder lists at most
    `max_files` entries, followed by a line saying how many were omitted.

    Args:
        path (str | Path): Root directory to display.
        max_depth (int): Number of levels to descend, as in `tree -L`.
        max_files (int, optional): Maximum entries shown per folder at the
            deepest level. Defaults to 10.
        show_count (bool, optional): Show the number of entries in each
            folder. Defaults to False.
        show_size (bool, optional): Show the recursive size of each leaf
            folder (folders at the deepest level). Defaults to False.
        prefix (str, optional): Line prefix, used internally for recursion.
        depth (int, optional): Current depth, used internally for recursion.
    """
    if depth >= max_depth:
        return
    entries = sorted(Path(path).iterdir())
    at_bottom = depth == max_depth - 1
    shown = entries[:max_files] if at_bottom else entries
    hidden = len(entries) - len(shown)
    for i, p in enumerate(shown):
        last = i == len(shown) - 1 and hidden == 0
        if p.is_dir():
            info = []
            if show_count:
                try:
                    info.append(str(sum(1 for _ in p.iterdir())))
                except PermissionError:
                    info.append("?")
            if show_size and at_bottom:
                info.append(_human_size(_folder_size(p)))
            label = f"{p.name}/" + (f" ({', '.join(info)})" if info else "")
        else:
            label = p.name
        print(prefix + ("└── " if last else "├── ") + label)
        if p.is_dir():
            tree(p, max_depth, max_files, show_count, show_size,
                 prefix + ("    " if last else "│   "), depth + 1)
    if hidden > 0:
        print(prefix + f"└── ... {hidden} more")