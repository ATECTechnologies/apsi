"""apsi_plan: the machine-code planner (aot/plan_gen.py and the native compiler it uses) as a native program.

tools/native_anx.py copies the Python sources the planner needs, puts the small files of stubs/ over the parts
that belong to `apsi run`'s in-process engine (ctypes, NumPy, the on-disk parse cache, value formatting), converts
them with `apsi convert` and builds apsi_plan.apsi with them. apsi_native runs it for a program with @native or
typed functions or `parallel for` loops: the same objects and the same C wrappers as `apsi build --native`."""
