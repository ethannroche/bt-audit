"""Optional private practice-pack demo. No accounts, mail, uploads or public binding."""
import argparse
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
from socketserver import TCPServer
import sqlite3
import stat
import sys
import threading
import time
from zipfile import is_zipfile


LAB = Path(__file__).resolve().parent
INDEX = LAB / "index.html"
HOST = "127.0.0.1"
BODY_LIMIT = 1024
POST_LIMIT = 10
WINDOW = 60
APP_ID = {False: 0x42544144, True: 0x42544153}  # Never pool demo data and private signups.
EXAMPLES = {"example.com", "example.org", "example.net"}
LOCAL = re.compile(r"[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*")
DOMAIN = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")


def build_pack():
    if __package__:
        from .practice import build_pack as make
    else:
        from practice import build_pack as make
    return make()


def private_path(path, *, create=False):
    """Require an owner-only POSIX directory outside any checkout. Never chmod existing files."""
    path = Path(path).expanduser()
    if not path.is_absolute() or ".." in path.parts or os.name != "posix":
        raise ValueError("Supply an absolute path in a private POSIX directory.")
    if sys.platform == "darwin" and path.parts[1:2] in (("tmp",), ("var",)):
        path = Path("/private").joinpath(*path.parts[1:])
    folder = path.parent
    if folder.resolve() != folder or folder.is_relative_to(LAB.parent) or any(
        (p / ".git").exists() for p in path.parents
    ):
        raise ValueError("Keep the database outside repositories and symlinks.")
    if create:
        folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("The private database directory must be owner-only.")
    if create and not path.exists():
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
    for suffix in ("", "-journal", "-wal", "-shm"):
        try:
            info = Path(str(path) + suffix).lstat()
        except FileNotFoundError:
            if suffix:
                continue
            raise
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise ValueError("Expected private, unlinked regular database files.")
    return path


def connect(path, *, signup=None, create=False):
    path = private_path(path, create=create)
    mode = "ro" if signup is None else "rw"
    db = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True)
    try:
        if create and path.stat().st_size == 0:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE signups (email TEXT PRIMARY KEY NOT NULL, "
                           "practice_updates INTEGER NOT NULL CHECK(practice_updates IN (0,1)), "
                           "version TEXT NOT NULL CHECK(version='v1')) WITHOUT ROWID")
                db.execute(f"PRAGMA application_id={APP_ID[signup]}")
        app_id = db.execute("PRAGMA application_id").fetchone()[0]
        if app_id not in APP_ID.values() or (signup is not None and app_id != APP_ID[signup]):
            raise ValueError("Use separate databases for demo and private signup mode.")
        return db
    except Exception:
        db.close()
        raise


def stats(path):
    with closing(connect(path)) as db:
        total, updates = db.execute("SELECT count(*), coalesce(sum(practice_updates),0) FROM signups").fetchone()
        return {"unique_emails": total, "practice_updates": updates}


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def submission(data):
    record = json.loads(data.decode("utf-8"), object_pairs_hook=unique_keys)
    if (not isinstance(record, dict) or record.keys() != {"email", "practice_updates", "version"}
            or type(record["practice_updates"]) is not bool or record["version"] != "v1"
            or not isinstance(record["email"], str) or not record["email"].isascii()):
        raise ValueError
    email = record["email"].strip(" ").lower()
    local, _, domain = email.partition("@")
    if len(email) > 254 or len(local) > 64 or not LOCAL.fullmatch(local) or not DOMAIN.fullmatch(domain):
        raise ValueError
    return email, record["practice_updates"], record["version"]


class Server(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer's default implementation calls getfqdn. No DNS is needed.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def __init__(self, path, *, port=8766, signup=False):
        self.signup = signup
        self.path = private_path(path, create=True)
        connect(self.path, signup=signup, create=True).close()
        self.token = secrets.token_hex(32)
        self.recent = deque()
        self.lock = threading.Lock()
        super().__init__((HOST, port), Handler)
        self.origin = f"http://{HOST}:{self.server_port}"

    def limited(self):
        with self.lock:
            now = time.monotonic()
            while self.recent and now - self.recent[0] >= WINDOW:
                self.recent.popleft()
            if len(self.recent) >= POST_LIMIT:
                return True
            self.recent.append(now)
            return False

    def handle_error(self, request, client_address):
        # Keep request data and tracebacks out of the console.
        pass


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def reply(self, status, media, data, **headers):
        self.send_response_only(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        # Never reflect raw request text, including parser errors.
        self.error(code if code != 501 else 405, "Request rejected.")

    def error(self, status, message):
        extra = {"Retry_After": str(WINDOW)} if status == 429 else {}
        self.reply(status, "application/json", json.dumps({"error": message}).encode(), **extra)

    def allowed(self, path):
        origin = self.server.origin
        if (self.headers.get_all("Host") != [origin.removeprefix("http://")]
                or self.headers.get_all("Origin", [origin]) != [origin]):
            self.error(403, "Use the local page.")
        elif self.path != path or self.requestline.split()[1] != path:
            self.error(404, "Unknown path.")
        else:
            return True
        return False

    def do_GET(self):
        if not self.allowed("/"):
            return
        try:
            with os.fdopen(os.open(INDEX, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as page:
                info = os.fstat(page.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError
                html = page.read().replace(b"{{CSRF_TOKEN}}", self.server.token.encode())
                html = html.replace(b"{{SIGNUP_MODE}}", b"signup" if self.server.signup else b"demo")
            self.reply(200, "text/html; charset=utf-8", html)
        except (OSError, ValueError):
            self.error(500, "Local page unavailable.")

    def do_POST(self):
        if not self.allowed("/pack"):
            return
        if (self.headers.get_all("Origin") != [self.server.origin]
                or self.headers.get_all("X-CSRF-Token") != [self.server.token]
                or self.headers.get_all("Sec-Fetch-Site", ["same-origin"]) != ["same-origin"]):
            return self.error(403, "Refresh the local page and try again.")
        if self.server.limited():
            return self.error(429, "Please wait one minute before trying again.")
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            return self.error(415, "Expected JSON.")
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,12}", lengths[0])):
            return self.error(400, "Expected a request length.")
        size = int(lengths[0])
        if size > BODY_LIMIT:
            return self.error(413, "Request is too large.")
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError
            row = submission(body)
        except (ValueError, RecursionError, TimeoutError):
            return self.error(400, "Enter a valid email and submit the current form.")
        domain = row[0].partition("@")[2]
        if not self.server.signup and domain not in EXAMPLES and not domain.endswith(".test"):
            return self.error(400, "Demo mode accepts example.com, example.org, example.net or .test only.")
        try:
            bundle = build_pack()
            if not isinstance(bundle, bytes) or not is_zipfile(BytesIO(bundle)):
                raise ValueError
            with closing(connect(self.server.path, signup=self.server.signup)) as db, db:
                # A repeat download is never a consent-change mechanism.
                db.execute("INSERT INTO signups VALUES (?, ?, ?) ON CONFLICT(email) DO NOTHING", row)
        except Exception:
            return self.error(500, "Could not prepare the pack. Please try again.")
        self.reply(200, "application/zip", bundle,
                   Content_Disposition='attachment; filename="bt-audit-practice.zip"')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--db", required=True, type=Path, help="Absolute private SQLite path outside Git")
    parser.add_argument("--port", type=int, default=8766)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--signup", action="store_true", help="Explicitly accept non-demo email addresses locally")
    mode.add_argument("--stats", action="store_true", help="Print aggregate counts and exit")
    args = parser.parse_args()
    try:
        if args.stats:
            print(json.dumps(stats(args.db)))
            return
        with Server(args.db, port=args.port, signup=args.signup) as server:
            print(server.origin, "private signup" if args.signup else "demo addresses only", flush=True)
            server.serve_forever()
    except (OSError, ValueError, sqlite3.Error, OverflowError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
