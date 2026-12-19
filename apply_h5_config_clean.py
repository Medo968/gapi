import pathlib

p = pathlib.Path("gapi/config.py")
text = p.read_text(encoding="utf-8")

# 1. Add fields to Settings dataclass
old_fields = "    max_request_bytes: int\n"
new_fields = "    max_request_bytes: int\n    pause_file: str | None = None\n    run_token_cap: int = 0\n"
if "pause_file: str | None" not in text:
    text = text.replace(old_fields, new_fields, 1)

# 2. Add parsing in from_env
old_parsing = """        max_request_bytes = _int_env(env, "GAPI_MAX_REQUEST_BYTES", 10_000_000)
        if max_request_bytes <= 0:
            raise ConfigError(
                f"max_request_bytes must be > 0, got {max_request_bytes}"
            )

        return cls("""

new_parsing = """        max_request_bytes = _int_env(env, "GAPI_MAX_REQUEST_BYTES", 10_000_000)
        if max_request_bytes <= 0:
            raise ConfigError(
                f"max_request_bytes must be > 0, got {max_request_bytes}"
            )

        pause_file = env.get("GAPI_PAUSE_FILE") or None
        
        run_token_cap = _int_env(env, "GAPI_RUN_TOKEN_CAP", 0)
        if run_token_cap < 0:
            raise ConfigError(f"run_token_cap must be >= 0, got {run_token_cap}")

        return cls("""

if "GAPI_PAUSE_FILE" not in text:
    text = text.replace(old_parsing, new_parsing, 1)

# 3. Add to cls() instantiation
old_cls = """            require_auth=require_auth,
            max_request_bytes=max_request_bytes,
        )"""
new_cls = """            require_auth=require_auth,
            max_request_bytes=max_request_bytes,
            pause_file=pause_file,
            run_token_cap=run_token_cap,
        )"""

if "pause_file=pause_file," not in text:
    text = text.replace(old_cls, new_cls, 1)

p.write_text(text, encoding="utf-8")
print("config.py updated cleanly for H5")