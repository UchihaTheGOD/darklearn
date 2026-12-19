#!/usr/bin/env python3
"""Join model parts (if needed), then run the smallbite talk test."""
import hashlib, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model.smallbite")
EXPECTED_SHA = "b4f9d0a81584f000e5f7316ee8b8dd7f51a27df5d3404a8174f01b6984abb6cd"

if not os.path.exists(MODEL):
    parts = sorted(f for f in os.listdir(HERE) if f.startswith("model.part-"))
    print("Joining parts:", parts)
    with open(MODEL, "wb") as out:
        for p in parts:
            with open(os.path.join(HERE, p), "rb") as fh:
                out.write(fh.read())

sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()
print("model.smallbite bytes:", os.path.getsize(MODEL))
print("SHA256:", sha)
print("SHA match:", sha == EXPECTED_SHA)

sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "talk_smallbite.py"), HERE]))
