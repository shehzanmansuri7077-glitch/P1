"""P1 Studio launcher. Start is offline. Only Setup and Update contact GitHub."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

REPO = "shehzanmansuri7077-glitch/P1"
REPO_ID = 1500541936
API = "https://api.github.com/repos/" + REPO
RAW = "https://raw.githubusercontent.com/" + REPO + "/"
PROJECT = Path("C:/P1")
APP = PROJECT / "P1_App"
FILES = ("studio.py", "index.html", "portrait.html")
FIRST = "6.0.0"
PIN = "18059d0cd570b83a857fddbeb3703b35c46190c6216ae44d102ef6d97631a866"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def version(s):
    if not isinstance(s, str) or not re.fullmatch(r"(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){2}", s):
        raise ValueError("Invalid P1 version.")
    return tuple(map(int, s.split(".")))


def download(url, limit=512000):
    request = urllib.request.Request(url, headers={"User-Agent": "P1-Studio-Launcher/1"})
    with urllib.request.urlopen(request, timeout=20) as response:
        if response.geturl() != url:
            raise ValueError("Unexpected redirect. Check the P1 repository.")
        data = response.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("Unexpected download size.")
    return data


def latest():
    repo = json.loads(download(API))
    if (repo["id"] != REPO_ID or repo["full_name"] != REPO
            or repo["owner"]["login"] != REPO.split("/")[0]
            or repo["default_branch"] != "main" or repo["private"]):
        raise ValueError("Unexpected repository. Update cancelled.")
    ref = json.loads(download(API + "/git/ref/heads/main"))
    sha = ref["object"]["sha"]
    if (ref["ref"] != "refs/heads/main" or ref["object"]["type"] != "commit"
            or not re.fullmatch("[a-f0-9]{40}", sha)):
        raise ValueError("Unexpected release reference.")
    return sha


def read_manifest(raw):
    doc = json.loads(raw)
    v = doc["version"]
    if version(v) < version(FIRST) or doc.get("launcher") != 1:
        raise ValueError("Unsupported release. Check GitHub for setup instructions.")
    if v == FIRST and digest(raw) != PIN:
        raise ValueError("The initial release manifest differs from this installer.")
    if set(doc["files"]) != set(FILES) or not all(
            re.fullmatch("[a-f0-9]{64}", h) for h in doc["files"].values()):
        raise ValueError("Unexpected release files.")
    return doc


def verify(folder, doc):
    if folder.resolve() != APP.resolve() / doc["version"]:
        raise ValueError("Unexpected install location.")
    for name in FILES:
        path = folder / name
        if path.is_symlink() or digest(path.read_bytes()) != doc["files"][name]:
            raise ValueError(f"File check failed for {name}. Keep any local edits and restore a clean copy.")
    return folder / "studio.py"


def current():
    active = APP / "current.json"
    if not active.exists():
        return None
    doc = read_manifest(active.read_bytes())
    verify(APP / doc["version"], doc)
    return doc


def install(sha, old, confirm=input):
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("Expected a GitHub commit ID.")
    root = RAW + sha + "/"
    raw = download(root + "release.json", 4096)
    doc = read_manifest(raw)
    v = doc["version"]
    if old:
        if version(v) < version(old["version"]):
            raise ValueError("This release is older than the installed app.")
        if old["version"] == v:
            if old != doc:
                raise ValueError("Version reused with different files. Update cancelled.")
            print("Already on P1 Studio", v)
            return old
    if v != FIRST:
        print(f"New version {v} from https://github.com/{REPO}/commit/{sha}")
        if confirm("Install and run this version? [y/N] ").strip().lower() != "y":
            return old
    target = APP / v
    with tempfile.TemporaryDirectory(prefix="stage-", dir=APP) as temp:
        stage = Path(temp)
        if not target.exists():
            package = stage / v
            package.mkdir()
            for name in FILES:
                data = download(root + "app/" + name)
                if digest(data) != doc["files"][name]:
                    raise ValueError(f"Download check failed for {name}.")
                (package / name).write_bytes(data)
            package.rename(target)
        verify(target, doc)
        (stage / "current.json").write_bytes(raw)
        (stage / "current.json").replace(APP / "current.json")
    print("Installed P1 Studio", v)
    return doc


def shortcuts():
    for verb, flag in (("Start", "--start"), ("Update", "--update")):
        path = PROJECT / (verb + " P1 Studio.cmd")
        body = ('@echo off\r\nsetlocal\r\ncd /d "C:\\P1" || exit /b 1\r\n'
                '"C:\\P1\\.venv\\Scripts\\python.exe" -I -B -u -X utf8 '
                '"C:\\P1\\P1_App\\launcher-v1.py" ' + flag +
                '\r\nif errorlevel 1 pause\r\n').encode('ascii')
        if path.exists():
            if path.read_bytes() != body:
                raise FileExistsError(f"Move or rename the existing {path.name} first. It was left untouched.")
        else:
            with path.open("xb") as out:
                out.write(body)


def main(args):
    if os.name != "nt" or not (PROJECT / ".venv/Scripts/python.exe").is_file():
        raise RuntimeError("This launcher needs the existing P1 virtual environment on Windows.")
    if APP.resolve() != PROJECT.resolve() / "P1_App":
        raise ValueError("Unexpected P1_App folder.")
    APP.mkdir(exist_ok=True)
    if not all(importlib.util.find_spec(n) for n in ("numpy", "PIL")):
        raise RuntimeError("NumPy and Pillow are required in the P1 virtual environment.")
    doc = current()
    if len(args) == 2 and args[0] == "--setup":
        if not doc:
            doc = install(args[1], None)
        shortcuts()
        print(r"Next time open C:\P1\Start P1 Studio.cmd")
    elif args == ["--update"]:
        print("Checking for a newer P1 Studio version on GitHub...")
        doc = install(latest(), doc)
    elif args != ["--start"]:
        raise ValueError("Use Setup-P1.cmd, Start P1 Studio.cmd or Update P1 Studio.cmd.")
    if not doc:
        raise RuntimeError("No version installed. Run Setup-P1.cmd first.")
    if not importlib.util.find_spec("cv2"):
        print("OpenCV is missing. The sample and manual portrait guide remain available.")
        print("To add face detection to the P1 environment, run this once in Command Prompt:")
        print(r'C:\P1\.venv\Scripts\python.exe -m pip install --only-binary=:all: opencv-python-headless')
    file = verify(APP / doc["version"], doc)
    return subprocess.call([sys.executable, "-I", "-B", "-u", "-X", "utf8", str(file)], cwd=APP)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("P1 Studio:", exc)
        print("If an update failed, try Start P1 Studio.cmd to open the installed version offline.")
        sys.exit(1)
