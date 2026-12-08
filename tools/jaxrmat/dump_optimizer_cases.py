"""Write the three small Gate 3 fit problems of the jaxrmat prototype as JSON.

Run from the jaxrmat root: uv run --frozen python dump_optimizer_cases.py OUT_DIR [CASE ...].
See test/fixtures/optimizer/NOTICE.md.
"""
import json, sys, time, importlib.util
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import jax.flatten_util

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "optimizer_second_order"))
spec_ = importlib.util.spec_from_file_location("bench_cpu", ROOT / "scripts/optimizer_second_order/bench_cpu.py")
bench = importlib.util.module_from_spec(spec_); sys.modules["bench_cpu"] = bench; spec_.loader.exec_module(bench)
from jaxrmat.model.brune import brune_log_det
from jaxrmat.model.rmatrix import background_smoothness_penalty

out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
cases = sys.argv[2:] or ["c12_obs", "a4_4lvl", "n14_obs"]
builders = {"c12_obs": bench._build_12c_problem, "a4_4lvl": bench._build_a4_problem, "n14_obs": bench._build_14n_problem}
for name in cases:
    prob = builders[name]()
    d = out_dir / name; d.mkdir(exist_ok=True)
    prob.reaction.to_file(d / "start_reaction.json")
    for i, ds in enumerate(prob.datasets):
        ds.to_file(d / f"dataset_{i}.json")
    x0 = np.asarray(prob.x0)
    flat0, unravel = jax.flatten_util.ravel_pytree(prob._params0)
    own = unravel(flat0.at[prob._free_indices].set(jnp.asarray(x0)))
    pen = {}
    for w in (50.0, 500.0):
        if prob._bg_smoothness_specs:
            p, v = background_smoothness_penalty(prob._spec, own, prob._bg_smoothness_specs, prob._bg_smoothness_arrays, jnp.asarray(w))
            pen[str(w)] = [float(p), bool(v)]
    t = time.time()
    res = prob.fit(chi2_tol=0.01)
    info = {
        "fold": prob.fold,
        "names": list(prob.names), "x0": x0.tolist(),
        "lower": np.asarray(prob.lower).tolist(), "upper": np.asarray(prob.upper).tolist(),
        "scale": np.asarray(prob.scale).tolist(),
        "n_points": prob.n_points, "dof": prob.dof,
        "chi2_x0": float(prob.chi2(x0)),
        "brune_log_det_x0": float(brune_log_det(prob._spec, own)),
        "smoothness_penalty_x0": pen,
        "predict_x0": [np.asarray(p).tolist() for p in prob.predict(x0)],
        "fit": {"x": np.asarray(res.x).tolist(), "chi2": float(res.chi2), "message": res.message,
                 "n_iterations": res.n_iterations, "seconds": time.time() - t},
        "boundary_conditions": [[k[0], k[1], v] for k, v in prob.boundary_conditions.items()],
    }
    (d / "problem.json").write_text(json.dumps(info, indent=1))
    print(name, prob.n_free, info["chi2_x0"], res.chi2, res.message, flush=True)
