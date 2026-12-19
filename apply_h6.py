import pathlib

# Read the current wal.py
wal_path = pathlib.Path("gapi/wal.py")
wal_code = wal_path.read_text(encoding="utf-8")

# Add batch append functionality
new_wal_functions = '''

def append_submissions_batch(root: str, submissions: list[dict], hour_bucket: str = None) -> str:
    """Append multiple submissions to WAL in a single batch operation.
    
    This is more efficient than calling append_submission multiple times
    because it reduces the number of file operations and fsync calls.
    """
    if not submissions:
        return None
        
    bucket = hour_bucket or get_current_hour_bucket()
    wal_path = pathlib.Path(root) / f"wal_{bucket}.jsonl"
    
    lines = []
    for sub in submissions:
        lines.append(json.dumps({
            "type": "submission",
            "data": sub,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }))
    
    # Single write operation for all submissions
    with wal_path.open("a", encoding="utf-8") as f:
        f.write("\\n".join(lines) + "\\n")
        f.flush()
        os.fsync(f.fileno())
    
    return str(wal_path)
'''

# Insert the new function before the last function in the file
insert_pos = wal_code.rfind("\ndef ")
wal_code = wal_code[:insert_pos] + new_wal_functions + wal_code[insert_pos:]
wal_path.write_text(wal_code, encoding="utf-8")

# Update store.py with batch enqueue
store_path = pathlib.Path("gapi/store.py")
store_code = store_path.read_text(encoding="utf-8")

batch_enqueue = '''

def enqueue_batch(self, submissions: list) -> tuple[int, list]:
    """Enqueue multiple submissions in a single transaction.
    
    Returns:
        Tuple of (accepted_count, duplicate_ids)
    """
    accepted = 0
    duplicates = []
    
    # Use a transaction for all inserts
    with self.conn:
        for submission in submissions:
            try:
                self.conn.execute(
                    "INSERT INTO submissions (submission_id, student_id, question_id, answer) "
                    "VALUES (?, ?, ?, ?)",
                    (submission["submission_id"], submission["student_id"],
                     submission["question_id"], submission["answer"])
                )
                accepted += 1
            except sqlite3.IntegrityError:
                duplicates.append(submission["submission_id"])
    
    return accepted, duplicates
'''

# Find the SubmissionStore class and add the method
class_start = store_code.find("class SubmissionStore")
class_end = store_code.find("\n\nclass ", class_start + 1)
if class_end == -1:
    class_end = len(store_code)

# Insert before the end of the class
insert_pos = store_code.rfind("\n    def ", 0, class_end)
store_code = store_code[:insert_pos] + batch_enqueue + store_code[insert_pos:]
store_path.write_text(store_code, encoding="utf-8")

# Update api/__init__.py to use batch operations
api_path = pathlib.Path("gapi/api/__init__.py")
api_code = api_path.read_text(encoding="utf-8")

# Find the submit endpoint and update it
old_submit = '''    # Check for duplicates
    accepted = []
    duplicates = []
    
    for submission in batch.submissions:
        existing = store.get_submission(submission.submission_id)
        if existing:
            duplicates.append(submission.submission_id)
        else:
            # Write to WAL
            wal_path = wal.append_submission(
                settings.wal_root,
                submission.model_dump(),
                bucket
            )
            
            # Enqueue in store
            store.enqueue(submission)
            accepted.append(submission.submission_id)'''

new_submit = '''    # Check for duplicates and separate accepted submissions
    accepted = []
    duplicates = []
    to_enqueue = []
    
    for submission in batch.submissions:
        existing = store.get_submission(submission.submission_id)
        if existing:
            duplicates.append(submission.submission_id)
        else:
            to_enqueue.append(submission)
    
    # Batch write to WAL
    if to_enqueue:
        wal_path = wal.append_submissions_batch(
            settings.wal_root,
            [sub.model_dump() for sub in to_enqueue],
            bucket
        )
        
        # Batch enqueue in store
        accepted_count, dup_ids = store.enqueue_batch(
            [sub.model_dump() for sub in to_enqueue]
        )
        accepted = [to_enqueue[i].submission_id for i in range(accepted_count)]
        duplicates.extend(dup_ids)'''

api_code = api_code.replace(old_submit, new_submit)
api_path.write_text(api_code, encoding="utf-8")

print("H6 implementation complete!")