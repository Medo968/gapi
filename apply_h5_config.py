import pathlib, sys

def edit(rel, pairs, append=None):
    p = pathlib.Path(rel)
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")
    for old, new in pairs:
        c = s.count(old)
        if c != 1:
            sys.exit(f"ANCHOR ERROR in {rel}: expected 1, got {c} for:\n{old[:120]!r}")
        s = s.replace(old, new, 1)
    if append is not None:
        s = s.rstrip("\n") + "\n" + append
    p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
    print("edited", rel)

edit("gapi/config.py", [
    ("    max_answer_chars: int\n    pause_file: str | None\n    metrics_token: str | None\n\n    @classmethod",
     "    max_answer_chars: int\n    pause_file: str | None\n    metrics_token: str | None\n    rate_per_s: float\n    burst: int\n    max_tokens_per_run: int\n\n    @classmethod"),
    ("        max_request_bytes = _int_env(env, 'GAPI_MAX_REQUEST_BYTES', 10000000)\n\n        return cls(",
     """        max_request_bytes = _int_env(env, 'GAPI_MAX_REQUEST_BYTES', 10000000)
        rate_per_s = _float_env(env, 'GAPI_RATE_PER_S', 0.0)
        burst = _int_env(env, 'GAPI_BURST', 10)
        max_tokens_per_run = _int_env(env, 'GAPI_MAX_TOKENS_PER_RUN', 0)

        return cls("""),
    ("            pause_file=pause_file,\n            metrics_token=metrics_token,\n        )",
     "            pause_file=pause_file,\n            metrics_token=metrics_token,\n            rate_per_s=rate_per_s,\n            burst=burst,\n            max_tokens_per_run=max_tokens_per_run,\n        )"),
])
print("H5 config applied")