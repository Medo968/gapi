import re, pathlib

p = pathlib.Path('gapi/store.py')
s = p.read_text(encoding='utf-8')

pattern = re.compile(
    r'(    def pending\(self, question_id: str \| None = None, \*,\n'
    r'                limit: int \| None = None\) -> list\[Submission\]:\n)'
    r'(    def enqueue_many_checked\(self, items\):\n)'
)
m = pattern.search(s)
if not m:
    print("PATTERN NOT FOUND")
    idx = s.find('def enqueue_many_checked(self, items):')
    while idx >= 0:
        print(f"=== around {idx} ===")
        print(repr(s[max(0,idx-200):idx+60]))
        idx = s.find('def enqueue_many_checked(self, items):', idx+1)
    raise SystemExit(1)

pending_header = m.group(1)
enqueue_def = m.group(2)

after = s[m.end():]
sql_pos = after.find('        sql = (')
if sql_pos < 0:
    print("sql marker not found")
    raise SystemExit(1)

enq_body = after[:sql_pos]
rest = after[sql_pos:]

fixed = s[:m.start()] + enqueue_def + enq_body + pending_header + rest
p.write_text(fixed, encoding='utf-8')
print("FIXED")

try:
    compile(fixed, 'store.py', 'exec')
    print("compiles OK")
except SyntaxError as e:
    print(f"STILL BROKEN: {e}")