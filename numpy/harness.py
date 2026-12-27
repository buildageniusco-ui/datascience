"""Execute student code, capture outputs, and check expected NumPy values."""
import base64
import contextlib
import io
import json
import traceback
import warnings
import numpy as np

def run_mission(code, mission, dataset, filename, probe_edits):
    spec = json.loads(probe_edits)
    expected_checks = spec["expected"]
    plt = None
    plots = []
    plotted_names = set()
    image_plot_count = 0
    original_show = None
    def figure_png(fig):
        output = io.BytesIO()
        fig.savefig(output, format="png", dpi=120, bbox_inches="tight", facecolor="white", pad_inches=0.12)
        return base64.b64encode(output.getvalue()).decode("ascii")
    if spec.get("image"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.close("all")
        original_show = plt.show
        def capture_plots(*args, **kwargs):
            nonlocal image_plot_count
            from matplotlib.ticker import MaxNLocator
            for number in plt.get_fignums()[:6]:
                fig = plt.figure(number)
                names = []
                for ax in fig.axes:
                    if ax.images:
                        if ax.axison:
                            if not ax.get_xlabel(): ax.set_xlabel("X (pixel column)")
                            if not ax.get_ylabel(): ax.set_ylabel("Y (pixel row)")
                            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                            ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                        for artist in ax.images:
                            image_plot_count += 1
                            data = np.asarray(artist.get_array())
                            for name in spec.get("plotExpected", []):
                                target = expected_checks[name]["value"]
                                if np.array_equal(data, target):
                                    plotted_names.add(name)
                                    if name not in names: names.append(name)
                if len(plots) < 6:
                    title = " / ".join(names).replace("_", " ") or "Python plot"
                    plots.append(dict(png=figure_png(fig), title=title))
            plt.close("all")
        # Model answers may themselves contain plt.show(). Never capture model plots.
        plt.show = lambda *args, **kwargs: plt.close("all")
    if spec.get("image"):
        # Derive the targets from the actual uploaded photo, before student code runs.
        reference = {"__name__": "__main__"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(spec["solution"], "reference.py", "exec"), reference)
            expected_checks = {name: {"value": reference[name], "array": isinstance(reference[name], np.ndarray)}
                               for name in expected_checks}
            plt.close("all")
            plt.show = capture_plots
        except Exception:
            if plt is not None:
                plt.show = original_show
                plt.close("all")
            return dict(passed=False, feedback="Upload a readable picture in Data files and try again.", stdout="", error="Could not read " + filename, variables=[], arrays={}, scalars={}, images={}, frames={})
    env = {"__name__": "__main__"}
    stdout = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            exec(compile(code, "student.py", "exec"), env)
    except BaseException as exc:
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    finally:
        if plt is not None:
            try:
                capture_plots()
            except Exception:
                pass
            finally:
                plt.show = original_show
                plt.close("all")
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
                elif target.dtype.kind in "iu" and actual.dtype.kind in "iu":
                    good = np.array_equal(actual, target)
                elif target.dtype.kind in "iuf":
                    good = actual.dtype.kind in "iuf" and np.allclose(actual, target, rtol=1e-6, atol=1e-6)
                else:
                    good = np.array_equal(actual, target)
                if not good:
                    raise ValueError()
            except Exception:
                problems.append("Check the value or shape of " + name + ".")
    if not error and not problems:
        required_plots = spec.get("plotExpected", [])
        if required_plots:
            missing = [name for name in required_plots if name not in plotted_names]
            if missing:
                problems.append("Display " + ", ".join(missing) + " using plt.imshow().")
            elif image_plot_count < len(required_plots):
                problems.append("Display each requested image in a separate plot or subplot.")
        elif spec.get("requiresPrint", True) and not stdout.getvalue().strip():
            problems.append("Print your results so the Terminal shows your work.")
    variables, arrays, scalars, images = [], {}, {}, {}
    for k, v in env.items():
        if k.startswith("_"):
            continue
        if isinstance(v, np.ndarray):
            summary = np.array2string(v, threshold=100, max_line_width=100)
            variables.append(dict(name=k,type="ndarray · "+str(v.dtype),size=" × ".join(map(str,v.shape)) or "scalar",value=summary[:180],detail=dict(kind="text",text=summary)))
            if spec.get("image") and not spec.get("explicitPlots") and k in spec.get("visual", []) and (v.ndim == 2 or (v.ndim == 3 and v.shape[-1] in (3, 4))) and v.size and v.dtype.kind in "biuf":
                try:
                    from matplotlib.ticker import MaxNLocator
                    display = v.astype(np.uint8) * 255 if v.dtype.kind == "b" else np.clip(v, 0, 255).astype(np.uint8)
                    fig, ax = plt.subplots(figsize=(7.2, 6.2), layout="constrained")
                    ax.imshow(display, cmap="gray" if display.ndim == 2 else None, vmin=0 if display.ndim == 2 else None, vmax=255 if display.ndim == 2 else None, interpolation="nearest")
                    ax.set_xlabel("X (pixel column)")
                    ax.set_ylabel("Y (pixel row)")
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                    ax.set_xlim(-0.5, display.shape[1] - 0.5)
                    ax.set_ylim(display.shape[0] - 0.5, -0.5)
                    images[k] = dict(png=figure_png(fig), shape=list(v.shape), dtype=str(v.dtype))
                    plt.close(fig)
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
    return dict(passed=not error and not problems, feedback=error or (" ".join(problems) if problems else "Mission complete! Your NumPy results match the targets."),stdout=stdout.getvalue()[:30000],error=error,variables=variables[:150],arrays=arrays,scalars=scalars,images=images,plots=plots,frames={})
