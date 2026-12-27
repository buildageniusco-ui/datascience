"""Execute student code, capture outputs, and check expected NumPy values."""
import contextlib
import io
import json
import traceback
import numpy as np

def run_mission(code, mission, dataset, filename, probe_edits):
    spec = json.loads(probe_edits)
    env = {"__name__": "__main__"}
    stdout = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            exec(compile(code, "student.py", "exec"), env)
    except BaseException as exc:
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    problems = []
    if not error:
        for name, check in spec["expected"].items():
            if name not in env:
                problems.append("Create the variable " + name + ".")
                continue
            v, expected = env[name], check["value"]
            try:
                if check["array"] and not isinstance(v, np.ndarray):
                    raise ValueError()
                actual = np.asarray(v)
                target = np.asarray(expected)
                if actual.shape != target.shape:
                    raise ValueError()
                if target.dtype.kind == "b":
                    good = actual.dtype.kind == "b" and np.array_equal(actual, target)
                elif target.dtype.kind in "iuf":
                    good = actual.dtype.kind in "iuf" and np.allclose(actual, target, rtol=1e-6, atol=1e-6)
                else:
                    good = np.array_equal(actual, target)
                if not good:
                    raise ValueError()
            except Exception:
                problems.append("Check the value or shape of " + name + ".")
    if not error and not problems and not stdout.getvalue().strip():
        problems.append("Print your results so the Terminal shows your work.")
    variables, arrays, scalars = [], {}, {}
    for k, v in env.items():
        if k.startswith("_"):
            continue
        if isinstance(v, np.ndarray):
            summary = np.array2string(v, threshold=100, max_line_width=100)
            variables.append(dict(name=k,type="ndarray · "+str(v.dtype),size=" × ".join(map(str,v.shape)) or "scalar",value=summary[:180],detail=dict(kind="text",text=summary)))
            if v.size <= 4096 and v.dtype.kind in "biuf" and np.isfinite(v).all():
                arrays[k] = dict(shape=list(v.shape),dtype=str(v.dtype),values=v.tolist())
        elif isinstance(v,(str,bool,int,float,np.generic,list,tuple,dict)):
            summary = repr(v)
            variables.append(dict(name=k,type=type(v).__name__,size=str(len(v)) if isinstance(v,(str,list,tuple,dict)) else "—",value=summary[:180],detail=dict(kind="text",text=summary[:30000])))
            if isinstance(v,(str,bool,int,float,np.generic)):
                val = v.item() if isinstance(v,np.generic) else v
                if isinstance(val,(str,bool,int,float)) and (not isinstance(val,float) or np.isfinite(val)):
                    scalars[k] = val
    return dict(passed=not error and not problems, feedback=error or (" ".join(problems) if problems else "Mission complete! Your NumPy results match the targets."),stdout=stdout.getvalue()[:30000],error=error,variables=variables[:150],arrays=arrays,scalars=scalars,frames={})
