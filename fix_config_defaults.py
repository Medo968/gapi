import pathlib
p = pathlib.Path("gapi/config.py")
text = p.read_text(encoding="utf-8")
text = text.replace("    pause_file: str | None = None", "    pause_file: str | None")
text = text.replace("    run_token_cap: int = 0", "    run_token_cap: int")
p.write_text(text, encoding="utf-8")
print("Fixed dataclass field defaults in config.py")