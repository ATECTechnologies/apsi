# `apsi run` in the tests runs on Apsi's own runtime, as it does for users (the default); a test that checks the
# Python host says --python (or APSI_RUN=python) itself. APSI_TEST_HOST=1 runs every `apsi run` on the host.
import os

if os.environ.get("APSI_TEST_HOST", "").strip() in ("1", "true", "yes"):
    os.environ.setdefault("APSI_RUN", "python")
