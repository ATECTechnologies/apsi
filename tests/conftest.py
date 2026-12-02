# The tests of `apsi run` check the Python host (the default) unless they ask for APSI_RUN=aot themselves.
import os

os.environ.setdefault("APSI_RUN", "python")
