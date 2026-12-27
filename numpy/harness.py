"""Execute student code, capture outputs, and check expected NumPy values."""
import base64
import contextlib
import io
import json
import traceback
import numpy as np

def run_mission(code, mission, dataset, filename, probe_edits):
    spec = json.loads(probe_edits)
    expected_checks = spec["expected"]
    if spec.get("image"):
        # Derive the targets from the actual uploaded photo, before student code runs.
        reference = {"__name__": "__main__"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(spec["solution"], "reference.py", "exec"), reference)
            expected_checks = {name: {"value": reference[name], "array": isinstance(reference[name], np.ndarray)}
                               for name in expected_checks}
        except Exception:
            return dict(passed=False, feedback="Upload a readable picture in Data files and try again.", stdout="", error="Could not read photo.png", variables=[], arrays={}, scalars={}, images={}, frames={})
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
        for name, check in expected_checks.items():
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
    variables, arrays, scalars, images = [], {}, {}, {}
    for k, v in env.items():
        if k.startswith("_"):
            continue
        if isinstance(v, np.ndarray):
            summary = np.array2string(v, threshold=100, max_line_width=100)
            variables.append(dict(name=k,type="ndarray · "+str(v.dtype),size=" × ".join(map(str,v.shape)) or "scalar",value=summary[:180],detail=dict(kind="text",text=summary)))
            if spec.get("image") and k in spec.get("visual", []) and (v.ndim == 2 or (v.ndim == 3 and v.shape[-1] in (3, 4))) and v.size and v.dtype.kind in "biuf":
                try:
                    from PIL import Image
                    display = v.astype(np.uint8) * 255 if v.dtype.kind == "b" else np.clip(v, 0, 255).astype(np.uint8)
                    picture = Image.fromarray(display)
                    picture.thumbnail((640, 640))
                    output = io.BytesIO()
                    picture.save(output, format="PNG")
                    images[k] = dict(png=base64.b64encode(output.getvalue()).decode("ascii"), shape=list(v.shape), dtype=str(v.dtype))
                except Exception:
                    pass
            if v.size <= 4096 and v.dtype.kind in "biuf" and np.isfinite(v).all():
                arrays[k] = dict(shape=list(v.shape),dtype=str(v.dtype),values=v.tolist())
        elif isinstance(v,(str,bool,int,float,np.generic,list,tuple,dict)):
            summary = repr(v)
            variables.append(dict(name=k,type=type(v).__name__,size=str(len(v)) if isinstance(v,(str,list,tuple,dict)) else "—",value=summary[:180],detail=dict(kind="text",text=summary[:30000])))
            if isinstance(v,(str,bool,int,float,np.generic)):
                val = v.item() if isinstance(v,np.generic) else v
                if isinstance(val,(str,bool,int,float)) and (not isinstance(val,float) or np.isfinite(val)):
                    scalars[k] = val
    return dict(passed=not error and not problems, feedback=error or (" ".join(problems) if problems else "Mission complete! Your NumPy results match the targets."),stdout=stdout.getvalue()[:30000],error=error,variables=variables[:150],arrays=arrays,scalars=scalars,images=images,frames={})
