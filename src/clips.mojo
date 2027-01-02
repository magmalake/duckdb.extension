"""Find the recordings a pattern names.

`mlake_audio_features` takes a file, a directory or a glob over file names, and
this turns any of them into a sorted list of paths.
"""

from std.os import listdir
from std.os.path import isdir, isfile

# ── finding the clips ───────────────────────────────────────────────────────


def _matches(name: Span[UInt8, _], pattern: Span[UInt8, _]) -> Bool:
    """Shell-style `*` and `?` against one name.

    Iterative with a backtrack point rather than recursive: `*` is the only
    construct that needs to try more than one split, and remembering the last
    one it took is enough to match without the stack depth a naive recursion
    would spend on a name full of them.
    """
    var n = 0
    var p = 0
    var star = -1
    var resume = 0
    while n < len(name):
        if p < len(pattern) and (
            pattern[p] == UInt8(63) or pattern[p] == name[n]  # '?'
        ):
            n += 1
            p += 1
        elif p < len(pattern) and pattern[p] == UInt8(42):  # '*'
            star = p
            p += 1
            resume = n
        elif star >= 0:
            p = star + 1
            resume += 1
            n = resume
        else:
            return False
    while p < len(pattern) and pattern[p] == UInt8(42):
        p += 1
    return p == len(pattern)


def _split_at_last_slash(path: String) -> Tuple[String, String]:
    var bytes = path.as_bytes()
    var cut = -1
    for i in range(len(bytes)):
        if bytes[i] == UInt8(47):  # '/'
            cut = i
    if cut < 0:
        return (String("."), path.copy())
    return (
        String(unsafe_from_utf8=bytes[:cut]),
        String(unsafe_from_utf8=bytes[cut + 1 :]),
    )


def _has_wildcard(s: String) -> Bool:
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] == UInt8(42) or bytes[i] == UInt8(63):
            return True
    return False


def _sort(mut items: List[String]):
    """Bottom-up merge sort, so a plan does not depend on the order a
    filesystem happens to hand its entries back in.

    File order is what the output is ordered by, and a query whose row
    order changes between two machines reading the same directory is a bad
    thing to have to explain.
    """
    var n = len(items)
    var scratch = List[String](capacity=n)
    for i in range(n):
        scratch.append(items[i].copy())
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = lo + width
            var hi = lo + 2 * width
            if mid > n:
                mid = n
            if hi > n:
                hi = n
            var a = lo
            var b = mid
            for k in range(lo, hi):
                var take_a: Bool
                if a >= mid:
                    take_a = False
                elif b >= hi:
                    take_a = True
                else:
                    take_a = items[a] <= items[b]
                if take_a:
                    scratch[k] = items[a].copy()
                    a += 1
                else:
                    scratch[k] = items[b].copy()
                    b += 1
            lo = hi
        for k in range(n):
            items[k] = scratch[k].copy()
        width *= 2


def find_clips(pattern: String) raises -> List[String]:
    """Every file matching `pattern`, sorted.

    Three shapes are accepted because all three are what someone types: a
    single file, a directory (which means every file directly in it), and a
    glob over the last path component. Recursive `**` is deliberately absent —
    it would make the plan's cost depend on how deep someone's archive is, and
    a union of two calls says the same thing out loud.
    """
    if not _has_wildcard(pattern):
        if isdir(pattern):
            return find_clips(pattern + String("/*"))
        if isfile(pattern):
            var one = List[String]()
            one.append(pattern.copy())
            return one^
        raise Error("mlake_audio: no such file or directory: '", pattern, "'")

    var parts = _split_at_last_slash(pattern)
    if _has_wildcard(parts[0]):
        raise Error(
            "mlake_audio: wildcards are only supported in the file name, not"
            " in the directory: '",
            pattern,
            "'",
        )
    if not isdir(parts[0]):
        raise Error("mlake_audio: no such directory: '", parts[0], "'")

    var out = List[String]()
    var entries = listdir(parts[0])
    for i in range(len(entries)):
        ref name = entries[i]
        if _matches(name.as_bytes(), parts[1].as_bytes()):
            var full = parts[0] + String("/") + name
            if isfile(full):
                out.append(full^)
    _sort(out)
    return out^
