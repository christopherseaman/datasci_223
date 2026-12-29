"""Keep the original SQL mystery's two accepted success messages."""

from contextlib import closing
import sqlite3

SUCCESS = ("Congrats, you found the murderer!", "Congrats, you found the brains behind the murder!")


def run_checks(submission_dir):
    path = submission_dir / "sql-murder-mystery.db"
    name = "Mystery: saved verdict"
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            row = db.execute("SELECT value FROM solution LIMIT 1").fetchone()
    except sqlite3.Error:
        return [(name, "Open the supplied sql-murder-mystery.db and save the verdict there.")]
    if row and isinstance(row[0], str) and row[0].strip().startswith(SUCCESS):
        return [(name, None)]
    return [(name, "The database has no successful verdict. Submit your answer and commit the updated database.")]
