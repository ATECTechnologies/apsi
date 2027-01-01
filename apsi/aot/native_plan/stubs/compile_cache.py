"""apsi_plan: no on-disk parse cache (each run parses once); the objects' folder as compile_cache.cache_dir."""
import os


def cache_dir():
    return os.path.join(os.environ.get("APSI_HOME") or os.path.join(os.path.expanduser("~"), ".apsi"),
                        "cache", "compiled")


def enabled():
    return False


def load(source, disk=True):
    return None


def store(source, prog, disk=True):
    return None
