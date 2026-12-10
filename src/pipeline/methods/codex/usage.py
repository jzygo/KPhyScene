"""Read CLI-reported token counters without estimating or double counting."""
import json
import os
from pathlib import Path
import stat


def read_token_usage(events_path):
    """A fresh single-turn exec reports invocation totals in turn.completed.

    Keep the last report: replayed/cumulative completion events must not be
    summed. Cached input and reasoning output are subsets of input/output.
    Interrupted CLI runs may never report usage; unknown counts remain null.
    """
    fields = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
              "output_tokens", "reasoning_output_tokens")
    result = dict(status="not_reported", source="code/events.jsonl:turn.completed",
                  **{key: None for key in (*fields, "uncached_input_tokens", "total_tokens")},
                  completion_events=0, malformed_event_lines=0)
    path = Path(events_path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return result
    except OSError as exc:
        return {**result, "read_error": str(exc)}
    with os.fdopen(fd, encoding="utf-8", errors="replace") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return {**result, "read_error": "events must be a regular file without extra hard links"}
        for line in handle:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                result["malformed_event_lines"] += 1
                continue
            if not isinstance(event, dict) or event.get("type") != "turn.completed":
                continue
            result["completion_events"] += 1
            usage = event.get("usage")
            if not isinstance(usage, dict):
                continue
            counts = {key: usage.get(key) for key in fields}
            if any(type(counts[key]) is not int or counts[key] < 0
                   for key in ("input_tokens", "output_tokens")):
                continue
            for key in fields[1:]:
                if type(counts[key]) is not int or counts[key] < 0:
                    counts[key] = None
            result.update(status="reported", **counts,
                          total_tokens=counts["input_tokens"] + counts["output_tokens"],
                          uncached_input_tokens=(counts["input_tokens"] - counts["cached_input_tokens"]
                              if counts["cached_input_tokens"] is not None
                              and counts["cached_input_tokens"] <= counts["input_tokens"] else None))
    return result
