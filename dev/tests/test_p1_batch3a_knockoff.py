"""Comprehensive regression tests for P1-Batch 3A knockoff fixes (#185, #211, #232, #242)."""

from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import hadamard

from statgpu import (
    FixedXKnockoffSelector,
    KnockoffSelector,
    fixed_x_knockoff_filter,
    knockoff_filter,
    model_x_knockoff_filter,
)
from statgpu.backends._utils import _array_content_token, _cupy_dev, _cupy_dev_ctx
from statgpu.backends._validation import check_finite
from statgpu.feature_selection import _knockoff as kmod
from statgpu.feature_selection import _knockoff_utils as kutils
from statgpu.linear_model.wrappers import _lasso

ROOT = Path(__file__).resolve().parents[2]
REQUIRE_PHYSICAL_GPU = os.getenv("STATGPU_REQUIRE_PHYSICAL_GPU", "").strip().lower() in (
    "1",
    "true",
    "yes",
)


def _require_or_skip_cupy():
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
            raise RuntimeError("No CuPy CUDA device available")
        return cp
    except Exception as exc:
        if REQUIRE_PHYSICAL_GPU:
            raise RuntimeError(f"Physical CuPy GPU required but unavailable: {exc}") from exc
        pytest.skip(f"CuPy CUDA unavailable: {exc}")


def _require_or_skip_torch_cuda():
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Torch CUDA is unavailable")
        return torch
    except Exception as exc:
        if REQUIRE_PHYSICAL_GPU:
            raise RuntimeError(f"Physical Torch CUDA required but unavailable: {exc}") from exc
        pytest.skip(f"Torch CUDA unavailable: {exc}")


def _oracle_threshold_and_path(W, q: float, offset: int):
    """Independent distinct-positive-threshold complete-set oracle (Barber & Candes 2015)."""
    W_np = np.asarray(W, dtype=np.float64).reshape(-1)
    candidates = sorted({float(abs(v)) for v in W_np if v != 0.0}, reverse=True)
    trajectory = []
    eligible = []
    for rank, t in enumerate(candidates, start=1):
        pos = int(np.count_nonzero(W_np >= t))
        neg = int(np.count_nonzero(W_np <= -t))
        ratio = (int(offset) + neg) / max(1, pos)
        trajectory.append(
            {
                "rank": rank,
                "threshold": t,
                "fdr_hat": float(min(1.0, ratio)),
                "n_selected": pos,
            }
        )
        if ratio <= float(q):
            eligible.append((t, float(min(1.0, ratio))))
    if eligible:
        return eligible[-1][0], eligible[-1][1], trajectory
    return float(np.inf), 0.0, trajectory


def _centered_orthogonal_pair(seed: int = 23, n: int = 80, p: int = 4):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2 * p))]))
    return basis[:, 1 : p + 1].copy(), basis[:, p + 1 : 2 * p + 1].copy()


def _hadamard_tie_fixture():
    H = hadamard(8).astype(np.float64)
    X = H[:, 1:4].copy()
    Xk = H[:, 4:7].copy()
    y = X[:, 0] + X[:, 1] + Xk[:, 2]
    return X, Xk, y


def _assert_trajectory_matches(actual, expected):
    assert len(actual) == len(expected)
    for got, exp in zip(actual, expected):
        assert got["rank"] == exp["rank"]
        assert got["threshold"] == pytest.approx(exp["threshold"], rel=1e-14, abs=1e-14)
        assert got["fdr_hat"] == pytest.approx(exp["fdr_hat"], rel=1e-14, abs=1e-14)
        assert got["n_selected"] == exp["n_selected"]


@pytest.fixture
def clean_caches(monkeypatch):
    monkeypatch.setattr(kutils, "_LASSO_DIFF_CACHE", OrderedDict())
    monkeypatch.setattr(_lasso, "_LASSO_CV_ALPHA_CACHE", OrderedDict())


# =============================================================================
# Issue #185: Complete absolute-value tie-group threshold evaluation
# =============================================================================


class TestIssue185CompleteTieGroupThresholds:
    @pytest.mark.parametrize(
        "perm",
        [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ],
    )
    def test_public_hadamard_reproducer_knockoff_plus_all_permutations(self, perm):
        X, Xk, y = _hadamard_tie_fixture()
        perm_arr = np.asarray(perm, dtype=np.int64)
        result = fixed_x_knockoff_filter(
            X[:, perm_arr],
            y,
            Xk=Xk[:, perm_arr],
            q=0.5,
            method="corr_diff",
            fdr_control="knockoff_plus",
            backend="numpy",
        )
        expected_w = np.array([8.0, 8.0, -8.0])[perm_arr]
        np.testing.assert_allclose(result.W, expected_w, atol=1e-12)
        assert np.isinf(result.threshold)
        assert result.selected_features.size == 0
        assert result.estimated_fdr == 0.0
        assert result.q_trajectory == [
            {"rank": 1, "threshold": 8.0, "fdr_hat": 1.0, "n_selected": 2}
        ]

    @pytest.mark.parametrize("perm", [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
    def test_public_hadamard_reproducer_offset_zero_knockoff(self, perm):
        X, Xk, y = _hadamard_tie_fixture()
        perm_arr = np.asarray(perm, dtype=np.int64)

        # At q=0.25, complete ratio (0 + 1) / 2 = 0.5 > 0.25 -> empty selection.
        rejected = fixed_x_knockoff_filter(
            X[:, perm_arr],
            y,
            Xk=Xk[:, perm_arr],
            q=0.25,
            method="corr_diff",
            fdr_control="knockoff",
            backend="numpy",
        )
        assert np.isinf(rejected.threshold)
        assert rejected.selected_features.size == 0
        assert rejected.estimated_fdr == 0.0

        # At q=0.5, complete ratio (0 + 1) / 2 = 0.5 <= 0.5 -> threshold 8, selects {0, 1}.
        accepted = fixed_x_knockoff_filter(
            X[:, perm_arr],
            y,
            Xk=Xk[:, perm_arr],
            q=0.5,
            method="corr_diff",
            fdr_control="knockoff",
            backend="numpy",
        )
        assert accepted.threshold == pytest.approx(8.0)
        assert accepted.estimated_fdr == pytest.approx(0.5)
        assert sorted(perm_arr[accepted.selected_features].tolist()) == [0, 1]
        assert accepted.q_trajectory == [
            {"rank": 1, "threshold": 8.0, "fdr_hat": 0.5, "n_selected": 2}
        ]

    @pytest.mark.parametrize("offset", [0, 1])
    @pytest.mark.parametrize("q", [0.1, 0.25, 0.4, 0.5, 0.65, 0.8])
    @pytest.mark.parametrize(
        "W",
        [
            pytest.param([], id="empty"),
            pytest.param([0.0, 0.0, -0.0], id="all-zero"),
            pytest.param([8.0, 8.0, -8.0], id="single-mixed-tie"),
            pytest.param([-8.0, 8.0, 8.0], id="single-mixed-tie-neg-first"),
            pytest.param([5.0, -5.0, 5.0, -5.0], id="balanced-tie"),
            pytest.param(
                [10.0, 10.0, -10.0, 5.0, 5.0, 5.0, -5.0, 2.0, -2.0, -2.0, 0.0],
                id="multi-level-ties-with-zero",
            ),
            pytest.param([10.0, 9.0, 8.0, 0.0, 0.0, 0.0], id="positives-with-zeros"),
            pytest.param([5.0, 0.0, -5.0, 0.0], id="tied-with-zeros"),
            pytest.param([5.0, 4.0, 3.0, 2.0, 1.0], id="all-positive-untied"),
            pytest.param([-5.0, -3.0, -3.0, -1.0], id="all-negative-with-ties"),
            pytest.param([-10.0, 5.0, 4.0, 3.0, 2.0], id="leading-negative-then-positives"),
            pytest.param([9.0, 8.0, 7.0, 6.0, 5.0, -1.0], id="untied-control"),
        ],
    )
    def test_helper_matches_independent_oracle_across_edge_cases(self, W, q, offset):
        W_arr = np.asarray(W, dtype=np.float64)
        got_t, got_fdr, got_traj = kutils._knockoff_threshold_and_path(W_arr, q=q, offset=offset)
        exp_t, exp_fdr, exp_traj = _oracle_threshold_and_path(W_arr, q=q, offset=offset)

        if np.isinf(exp_t):
            assert np.isinf(got_t)
            assert got_fdr == 0.0
        else:
            assert got_t == pytest.approx(exp_t, rel=1e-14, abs=1e-14)
            assert got_fdr == pytest.approx(exp_fdr, rel=1e-14, abs=1e-14)
            # Reported estimated_fdr must match the complete threshold set.
            pos = int(np.count_nonzero(W_arr >= got_t))
            neg = int(np.count_nonzero(W_arr <= -got_t))
            assert got_fdr == pytest.approx(min(1.0, (offset + neg) / max(1, pos)))
            assert (offset + neg) / max(1, pos) <= q

        _assert_trajectory_matches(got_traj, exp_traj)

    def test_n_selected_is_actual_count_not_denominator_guard(self):
        # Leading negative means count(W >= 10.0) == 0; trajectory must report 0, not 1.
        W = np.array([-10.0, 5.0, 4.0, 3.0, 2.0])
        t, fdr, traj = kutils._knockoff_threshold_and_path(W, q=0.5, offset=1)
        assert traj[0]["threshold"] == 10.0
        assert traj[0]["n_selected"] == 0
        assert traj[0]["fdr_hat"] == 1.0
        assert t == 2.0
        assert fdr == pytest.approx(0.5)
        assert traj[-1]["n_selected"] == 4

        # All-negative: every rank has n_selected == 0 and no threshold qualifies.
        t_neg, fdr_neg, traj_neg = kutils._knockoff_threshold_and_path(
            np.array([-5.0, -5.0, -2.0]), q=0.5, offset=0
        )
        assert np.isinf(t_neg) and fdr_neg == 0.0
        assert [row["n_selected"] for row in traj_neg] == [0, 0]
        assert [row["threshold"] for row in traj_neg] == [5.0, 2.0]

    def test_permutation_invariance_on_multi_level_ties(self):
        base = np.array([10.0, 10.0, -10.0, 5.0, 5.0, 5.0, -5.0, 2.0, -2.0, -2.0, 0.0, -0.0])
        rng = np.random.default_rng(185)
        for offset in (0, 1):
            for q in (0.35, 0.5, 0.65, 0.85):
                ref_t, ref_fdr, ref_traj = kutils._knockoff_threshold_and_path(
                    base, q=q, offset=offset
                )
                ref_selected = (
                    set(np.flatnonzero(base >= ref_t).tolist())
                    if np.isfinite(ref_t)
                    else set()
                )
                for _ in range(15):
                    perm = rng.permutation(base.size)
                    t, fdr, traj = kutils._knockoff_threshold_and_path(
                        base[perm], q=q, offset=offset
                    )
                    if np.isinf(ref_t):
                        assert np.isinf(t)
                    else:
                        assert t == pytest.approx(ref_t, rel=1e-14, abs=1e-14)
                    assert fdr == pytest.approx(ref_fdr, rel=1e-14, abs=1e-14)
                    _assert_trajectory_matches(traj, ref_traj)
                    selected_mapped = (
                        set(perm[np.flatnonzero(base[perm] >= t)].tolist())
                        if np.isfinite(t)
                        else set()
                    )
                    assert selected_mapped == ref_selected

    def test_nonfinite_w_and_invalid_offset_rejected(self):
        for bad in (np.array([1.0, np.nan]), np.array([1.0, np.inf]), np.array([-np.inf])):
            with pytest.raises(ValueError, match="finite"):
                kutils._knockoff_threshold_and_path(bad, q=0.2, offset=1)
        for bad_offset in (-1, 2, True, False, 0.5):
            with pytest.raises(ValueError, match="offset"):
                kutils._knockoff_threshold_and_path(np.array([1.0, -0.5]), q=0.2, offset=bad_offset)

    @pytest.mark.parametrize(
        "entrypoint,extra",
        [
            (fixed_x_knockoff_filter, {}),
            (model_x_knockoff_filter, {}),
            (knockoff_filter, {"knockoff_type": "fixed_x"}),
            (knockoff_filter, {"knockoff_type": "model_x"}),
            (FixedXKnockoffSelector, {}),
            (KnockoffSelector, {"knockoff_type": "fixed_x"}),
            (KnockoffSelector, {"knockoff_type": "model_x"}),
        ],
    )
    @pytest.mark.parametrize("fdr_control,q,expect_selected", [
        ("knockoff_plus", 0.5, False),
        ("knockoff", 0.25, False),
        ("knockoff", 0.5, True),
    ])
    def test_all_public_consumers_use_complete_tie_threshold(
        self, entrypoint, extra, fdr_control, q, expect_selected
    ):
        X, Xk, y = _hadamard_tie_fixture()
        perm = np.array([2, 0, 1])
        opts = dict(q=q, method="corr_diff", fdr_control=fdr_control, backend="numpy", **extra)
        if isinstance(entrypoint, type):
            res_id = entrypoint(**opts).fit(X, y, Xk=Xk).result_
            res_perm = entrypoint(**opts).fit(X[:, perm], y, Xk=Xk[:, perm]).result_
        else:
            res_id = entrypoint(X, y, Xk=Xk, **opts)
            res_perm = entrypoint(X[:, perm], y, Xk=Xk[:, perm], **opts)

        if expect_selected:
            assert res_id.threshold == pytest.approx(8.0)
            assert res_perm.threshold == pytest.approx(8.0)
            assert res_id.estimated_fdr == pytest.approx(0.5)
            assert res_perm.estimated_fdr == pytest.approx(0.5)
            assert sorted(res_id.selected_features.tolist()) == [0, 1]
            assert sorted(perm[res_perm.selected_features].tolist()) == [0, 1]
        else:
            assert np.isinf(res_id.threshold) and np.isinf(res_perm.threshold)
            assert res_id.selected_features.size == 0 and res_perm.selected_features.size == 0
            assert res_id.estimated_fdr == 0.0 and res_perm.estimated_fdr == 0.0


# =============================================================================
# Issue #211: Content-keyed thread-safe knockoff & LassoCV caches
# =============================================================================


class TestIssue211ContentKeyedCaches:
    @pytest.mark.parametrize("impl", ["statgpu", "sklearn"])
    def test_issue211_exact_reproducer_and_cold_process_agreement(self, clean_caches, impl):
        if impl == "sklearn":
            pytest.importorskip("sklearn")
        X, Xk = _centered_orthogonal_pair()
        y = 5.0 * X[:, 0]
        kwargs = dict(
            method="lasso_coef_diff",
            random_state=17,
            backend="numpy",
            lasso_cv_impl=impl,
        )
        first = fixed_x_knockoff_filter(X, y, Xk=Xk, **kwargs)
        assert int(np.argmax(first.W)) == 0

        # Mutate y in place and call via both selector and direct filter.
        y[:] = 5.0 * X[:, 1]
        changed_sel = FixedXKnockoffSelector(**kwargs).fit(X, y, Xk=Xk).result_
        changed_fn = fixed_x_knockoff_filter(X, y, Xk=Xk, **kwargs)
        changed_mx = model_x_knockoff_filter(X, y, Xk=Xk, **kwargs)
        changed_unified = knockoff_filter(X, y, Xk=Xk, knockoff_type="fixed_x", **kwargs)
        changed_unified_sel = KnockoffSelector(knockoff_type="fixed_x", **kwargs).fit(
            X, y, Xk=Xk
        ).result_

        # Cold subprocess baseline for exact numerical agreement.
        code = (
            "import json, numpy as np\n"
            "from statgpu import fixed_x_knockoff_filter\n"
            "rng = np.random.default_rng(23)\n"
            "n, p = 80, 4\n"
            "basis, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2*p))]))\n"
            "X, Xk = basis[:, 1:p+1].copy(), basis[:, p+1:2*p+1].copy()\n"
            "y = 5.0 * X[:, 1]\n"
            f"res = fixed_x_knockoff_filter(X, y, Xk=Xk, method='lasso_coef_diff', "
            f"random_state=17, backend='numpy', lasso_cv_impl={impl!r})\n"
            "print(json.dumps(res.W.tolist()))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        cold_w = np.asarray(json.loads(proc.stdout), dtype=np.float64)

        assert int(np.argmax(cold_w)) == 1
        for res in (changed_sel, changed_fn, changed_mx, changed_unified, changed_unified_sel):
            assert int(np.argmax(res.W)) == 1
            np.testing.assert_allclose(res.W, cold_w, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("impl", ["statgpu", "sklearn"])
    @pytest.mark.parametrize("target", ["X", "y", "Xk"])
    def test_in_place_mutation_of_each_input_invalidates_both_caches(
        self, clean_caches, impl, target
    ):
        if impl == "sklearn":
            pytest.importorskip("sklearn")
        X, Xk = _centered_orthogonal_pair(seed=29)
        y = 5.0 * X[:, 0]
        kwargs = dict(
            method="lasso_coef_diff",
            random_state=17,
            backend="numpy",
            lasso_cv_impl=impl,
        )
        before = fixed_x_knockoff_filter(X, y, Xk=Xk, **kwargs)
        assert int(np.argmax(before.W)) == 0

        if target == "y":
            y[:] = 5.0 * X[:, 2]
        elif target == "X":
            # Swap columns 0 and 2 of X in place so feature 2 now carries the signal.
            col0 = X[:, 0].copy()
            X[:, 0] = X[:, 2]
            X[:, 2] = col0
        else:
            # Make knockoff 0 strictly stronger than original 0 so Lasso shifts weight to Xk[:, 0].
            Xk[:, 0] = 2.0 * X[:, 0]

        after = fixed_x_knockoff_filter(X, y, Xk=Xk, **kwargs)
        # Fresh copy with cleared caches is ground truth.
        kutils._LASSO_DIFF_CACHE.clear()
        _lasso._LASSO_CV_ALPHA_CACHE.clear()
        fresh = fixed_x_knockoff_filter(X.copy(), y.copy(), Xk=Xk.copy(), **kwargs)
        np.testing.assert_allclose(after.W, fresh.W, rtol=1e-12, atol=1e-12)
        assert not np.allclose(after.W, before.W)

    def test_noncontiguous_views_and_pointer_reuse_do_not_collide(self, clean_caches):
        X_full, Xk_full = _centered_orthogonal_pair(seed=31, n=160, p=4)
        y_full = np.empty(160, dtype=np.float64)
        y_full[0::2] = 5.0 * X_full[0::2, 0]
        y_full[1::2] = 5.0 * X_full[1::2, 1]

        kwargs = dict(
            method="lasso_coef_diff",
            random_state=17,
            backend="numpy",
            lasso_cv_impl="statgpu",
        )
        # Strided views share base buffer.
        res_even = fixed_x_knockoff_filter(X_full[0::2], y_full[0::2], Xk=Xk_full[0::2], **kwargs)
        res_odd = fixed_x_knockoff_filter(X_full[1::2], y_full[1::2], Xk=Xk_full[1::2], **kwargs)
        assert int(np.argmax(res_even.W)) == 0
        assert int(np.argmax(res_odd.W)) == 1

        # Reversed negative-stride view.
        res_rev = fixed_x_knockoff_filter(
            X_full[0::2][::-1], y_full[0::2], Xk=Xk_full[0::2][::-1], **kwargs
        )
        assert not np.allclose(res_rev.W, res_even.W)

        # Pointer reuse via repeated allocation/free cycles.
        for feat in range(4):
            X_tmp, Xk_tmp = _centered_orthogonal_pair(seed=37, n=80, p=4)
            y_tmp = 5.0 * X_tmp[:, feat]
            res = fixed_x_knockoff_filter(X_tmp, y_tmp, Xk=Xk_tmp, **kwargs)
            assert int(np.argmax(res.W)) == feat
            del X_tmp, Xk_tmp, y_tmp

    def test_unchanged_data_hits_cache_and_effective_cv_impl_isolated(
        self, clean_caches, monkeypatch
    ):
        X, Xk = _centered_orthogonal_pair(seed=41)
        y = 5.0 * X[:, 0]
        kwargs = dict(
            method="lasso_coef_diff",
            random_state=17,
            backend="numpy",
            lasso_cv_impl="statgpu",
        )
        r1 = fixed_x_knockoff_filter(X, y, Xk=Xk, **kwargs)
        assert len(kutils._LASSO_DIFF_CACHE) == 1
        r2 = fixed_x_knockoff_filter(X.copy(), y.copy(), Xk=Xk.copy(), **kwargs)
        assert len(kutils._LASSO_DIFF_CACHE) == 1
        np.testing.assert_array_equal(r1.W, r2.W)

        # Effective cv_impl isolation: if sklearn is available then mocked missing,
        # fallback must NOT return the cached sklearn entry.
        pytest.importorskip("sklearn")
        r_sk = fixed_x_knockoff_filter(
            X, y, Xk=Xk, method="lasso_coef_diff", random_state=17,
            backend="numpy", lasso_cv_impl="sklearn",
        )
        assert len(kutils._LASSO_DIFF_CACHE) == 2
        monkeypatch.setitem(sys.modules, "sklearn", None)
        r_fallback = fixed_x_knockoff_filter(
            X, y, Xk=Xk, method="lasso_coef_diff", random_state=17,
            backend="numpy", lasso_cv_impl="sklearn",
        )
        np.testing.assert_allclose(r_fallback.W, r1.W, rtol=1e-12, atol=1e-12)
        assert not np.allclose(r_fallback.W, r_sk.W)

    def test_lasso_cv_alpha_cache_detects_unsampled_row_mutation(self, clean_caches):
        # n=250 > old 100-row sampling limit; pick a row index guaranteed not in linspace(0, 249, 100).
        n, p = 250, 4
        sampled = set(np.linspace(0, n - 1, 100, dtype=int).tolist())
        unsampled_row = next(i for i in range(n) if i not in sampled)

        rng = np.random.default_rng(211)
        X = rng.normal(size=(n, p))
        y = 3.0 * X[:, 0] + rng.normal(scale=0.2, size=n)
        sw = np.ones(n, dtype=np.float64)

        tok_x_before = _lasso._array_identity_token(X)
        tok_y_before = _lasso._array_identity_token(y)
        tok_sw_before = _lasso._array_identity_token(sw)

        alpha1 = _lasso._select_lasso_alpha_cv(
            X, y, cv_folds=3, random_state=5, fit_intercept=False, device="cpu"
        )
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 1

        # Mutate only the single unsampled row in y dramatically so CV alpha changes.
        y[unsampled_row] += 500.0
        assert _lasso._array_identity_token(y) != tok_y_before
        alpha2 = _lasso._select_lasso_alpha_cv(
            X, y, cv_folds=3, random_state=5, fit_intercept=False, device="cpu"
        )
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 2

        # Verify against a fresh cold cache.
        _lasso._LASSO_CV_ALPHA_CACHE.clear()
        alpha2_fresh = _lasso._select_lasso_alpha_cv(
            X.copy(), y.copy(), cv_folds=3, random_state=5, fit_intercept=False, device="cpu"
        )
        assert alpha2 == pytest.approx(alpha2_fresh, rel=1e-12, abs=1e-12)
        assert alpha2 != pytest.approx(alpha1)

        X[unsampled_row, 0] += 123.0
        sw[unsampled_row] = 50.0
        assert _lasso._array_identity_token(X) != tok_x_before
        assert _lasso._array_identity_token(sw) != tok_sw_before

        # End-to-end weighted _select_lasso_alpha_cv unsampled-row invalidation.
        _lasso._LASSO_CV_ALPHA_CACHE.clear()
        sw_w = np.ones(n, dtype=np.float64)
        sw_w[0] = 2.0  # non-uniform so weighted path executes
        y_w = 3.0 * X[:, 0] + rng.normal(scale=0.5, size=n)
        y_w[unsampled_row] = 40.0
        alpha_w1 = _lasso._select_lasso_alpha_cv(
            X, y_w, sample_weight=sw_w, cv_folds=3, random_state=5, fit_intercept=False, device="cpu"
        )
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 1
        sw_w[unsampled_row] = 500.0
        alpha_w2 = _lasso._select_lasso_alpha_cv(
            X, y_w, sample_weight=sw_w, cv_folds=3, random_state=5, fit_intercept=False, device="cpu"
        )
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 2
        _lasso._LASSO_CV_ALPHA_CACHE.clear()
        alpha_w2_fresh = _lasso._select_lasso_alpha_cv(
            X.copy(), y_w.copy(), sample_weight=sw_w.copy(),
            cv_folds=3, random_state=5, fit_intercept=False, device="cpu",
        )
        assert alpha_w2 == pytest.approx(alpha_w2_fresh, rel=1e-12, abs=1e-12)
        assert np.isfinite(alpha_w1) and np.isfinite(alpha_w2)

    def test_unseeded_and_bypassed_knockoff_calls_do_not_populate_alpha_cache(self, clean_caches):
        X, Xk = _centered_orthogonal_pair(seed=61)
        y = 5.0 * X[:, 0]

        # random_state=None must not pollute either cache.
        for _ in range(2):
            fixed_x_knockoff_filter(
                X, y, Xk=Xk, method="lasso_coef_diff",
                random_state=None, backend="numpy", lasso_cv_impl="statgpu",
            )
        assert len(kutils._LASSO_DIFF_CACHE) == 0
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 0

        # Direct call with MaskedArray (token is None -> explicit bypass) must not populate either cache.
        X_masked = np.ma.array(X, mask=np.zeros_like(X, dtype=bool))
        kutils._lasso_coef_diff_statistics(
            X_masked, Xk, y, np, random_state=17, backend_name="numpy", lasso_cv_impl="statgpu"
        )
        assert len(kutils._LASSO_DIFF_CACHE) == 0
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 0

        # Explicit cache_key=False disables caching in both unweighted and weighted _select_lasso_alpha_cv.
        sw = np.linspace(0.5, 1.5, X.shape[0])
        _lasso._select_lasso_alpha_cv(
            X, y, cv_folds=3, random_state=5, fit_intercept=False, device="cpu", cache_key=False
        )
        _lasso._select_lasso_alpha_cv(
            X, y, sample_weight=sw, cv_folds=3, random_state=5, fit_intercept=False,
            device="cpu", cache_key=False,
        )
        assert len(_lasso._LASSO_CV_ALPHA_CACHE) == 0

    def test_array_content_token_edge_cases_and_thread_safety(self, clean_caches):
        assert _array_content_token(None) == ("none",)
        assert _array_content_token(np.ma.array([1.0, 2.0], mask=[False, True])) is None
        assert _array_content_token(np.array(["a", "b"], dtype=object)) is None

        # Structured, opaque void, and NumPy 2 StringDType bypass caching cleanly.
        s1 = np.zeros(1, dtype=[("a", "<i4"), ("b", "<f8")])
        s2 = np.zeros(1, dtype=[("a", "<f8"), ("b", "<i4")])
        assert _array_content_token(s1) is None
        assert _array_content_token(s2) is None
        assert _array_content_token(np.zeros(2, dtype="V8")) is None
        if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
            assert _array_content_token(np.array(["a", "b"], dtype=np.dtypes.StringDType())) is None

        # Custom class with __module__ = None must not crash MRO detection.
        NoModuleType = type("NoModuleList", (list,), {"__module__": None})
        assert _array_content_token(NoModuleType([1.0, 2.0])) == _array_content_token([1.0, 2.0])

        arr = np.arange(24, dtype=np.float64).reshape(6, 4)
        assert _array_content_token(arr, max_elements=23) is None
        tok_full = _array_content_token(arr, max_elements=24, chunk_elements=100)
        tok_chunked = _array_content_token(arr, max_elements=24, chunk_elements=5)
        assert tok_full == tok_chunked

        # Shape, dtype, endianness, layout, read-only, 0-D, empty shapes, lists/tuples.
        assert _array_content_token(arr.reshape(24)) != tok_full
        assert _array_content_token(arr.astype(np.float32)) != tok_full
        assert _array_content_token(arr.astype(">f8")) != _array_content_token(arr.astype("<f8"))
        assert _array_content_token(np.asfortranarray(arr)) == tok_full
        assert _array_content_token(arr[:4, :4].T) != _array_content_token(arr[:4, :4])
        assert _array_content_token(arr.tolist()) == tok_full
        assert _array_content_token(tuple(tuple(row) for row in arr.tolist())) == tok_full
        ro = arr.copy()
        ro.setflags(write=False)
        assert _array_content_token(ro) == tok_full
        assert _array_content_token(np.array(3.25)) != _array_content_token(np.array(3.5))
        assert _array_content_token(np.empty((0, 4))) != _array_content_token(np.empty((4, 0)))

        # Pandas DataFrame/Series (numeric hashed, nullable object bypassed).
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(arr, columns=["a", "b", "c", "d"])
        assert _array_content_token(df) == tok_full
        assert _array_content_token(pd.Series(arr[:, 0])) == _array_content_token(arr[:, 0])
        df_na = pd.DataFrame({"a": pd.Series([1.0, pd.NA], dtype="object")})
        assert _array_content_token(df_na) is None

        # Oversized/masked bypass returns None for cache key builder.
        key_lasso = _lasso._make_lasso_cv_auto_cache_key(
            X=np.ma.array([[1.0], [2.0]], mask=[[False], [True]]),
            y=np.array([1.0, 2.0]),
            sample_weight=None,
            alpha_grid=np.array([0.1, 1.0]),
            folds=[(np.array([0]), np.array([1]))],
            fit_intercept=False,
            use_gpu=False,
            max_iter=100,
            tol=1e-4,
            cpu_solver="coordinate_descent",
            cv_method="standard",
            cd_kkt_check_every=None,
            gpu_cv_mixed_precision=False,
        )
        assert key_lasso is None

        # NumPy token path must not eagerly import torch or cupy.
        probe = (
            "import sys, numpy as np\n"
            "from statgpu.backends._utils import _array_content_token\n"
            "tok = _array_content_token(np.arange(16, dtype=np.float64).reshape(4, 4))\n"
            "assert tok is not None and tok[0] == 'numpy'\n"
            "assert 'torch' not in sys.modules and 'cupy' not in sys.modules\n"
        )
        subprocess.run([sys.executable, "-c", probe], cwd=ROOT, check=True, timeout=60)

        # Concurrent get/put stress test on _LASSO_DIFF_CACHE_LOCK.
        def _worker(idx: int):
            key = ("thread_test", idx)
            val = np.array([float(idx), -float(idx)], dtype=np.float64)
            kutils._lasso_diff_cache_put(key, val)
            got = kutils._lasso_diff_cache_get(key)
            if got is not None:
                np.testing.assert_array_equal(got, val)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_worker, range(64)))

    def test_array_content_token_torch_cpu_edge_cases(self):
        torch = pytest.importorskip("torch")
        t = torch.arange(24, dtype=torch.float64, device="cpu").reshape(6, 4)
        tok = _array_content_token(t)
        assert tok is not None and tok[0] == "torch" and tok[1] == "cpu"
        assert _array_content_token(t, max_elements=23) is None
        assert _array_content_token(t, chunk_elements=5) == tok
        assert _array_content_token(t.to(torch.float32)) != tok
        assert _array_content_token(t.T) != tok
        assert _array_content_token(t[::2]) != _array_content_token(t[1::2])
        assert _array_content_token(torch.tensor(2.5)) != _array_content_token(torch.tensor(3.5))
        assert _array_content_token(torch.empty((0, 4))) != _array_content_token(torch.empty((4, 0)))

        # bfloat16 (0-D and 2-D) and optional float8_e5m2 fallback hashing.
        bf2d = t.to(torch.bfloat16)
        assert _array_content_token(bf2d) is not None
        assert _array_content_token(torch.tensor(1.5, dtype=torch.bfloat16)) != _array_content_token(
            torch.tensor(2.5, dtype=torch.bfloat16)
        )
        if hasattr(torch, "float8_e5m2"):
            f8 = torch.tensor([1.0, 2.0], dtype=torch.float64).to(torch.float8_e5m2)
            assert _array_content_token(f8) is not None

        # Negated / conjugated views (including lazy negative-bit views) resolve properly.
        c = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex128)
        assert _array_content_token(c.conj()) != _array_content_token(c)
        lazy_neg_imag = c.conj().imag
        assert bool(lazy_neg_imag.is_neg())
        assert _array_content_token(lazy_neg_imag) != _array_content_token(c.imag)
        assert _array_content_token(lazy_neg_imag) == _array_content_token(-c.imag)
        if hasattr(torch, "_neg_view"):
            lazy_neg = torch._neg_view(t)
            assert bool(lazy_neg.is_neg())
            assert _array_content_token(lazy_neg) != tok
            assert _array_content_token(lazy_neg) == _array_content_token(-t)

        # Sparse non-strided and meta-device tensors cleanly bypass cache.
        idx = torch.tensor([[0, 1], [1, 0]])
        vals = torch.tensor([1.0, 2.0], dtype=torch.float64)
        sparse = torch.sparse_coo_tensor(idx, vals, (2, 2))
        assert _array_content_token(sparse) is None
        meta_tensor = torch.empty((2, 2), dtype=torch.float64, device="meta")
        assert _array_content_token(meta_tensor) is None

    def test_cupy_dev_mro_and_non_current_device_context_hygiene(self, monkeypatch):
        # F2: _cupy_dev walks MRO for cupy subclasses and excludes cupyx / __module__=None.
        class _FakeDevice:
            def __init__(self, dev_id: int, state: dict):
                self.id = dev_id
                self._state = state
                self._prev = []

            def __enter__(self):
                self._prev.append(self._state["current"])
                self._state["current"] = self.id
                self._state["entries"] += 1
                return self

            def __exit__(self, exc_type, exc, tb):
                self._state["current"] = self._prev.pop()
                return False

        dev_state = {"current": 0, "entries": 0}
        dev1 = _FakeDevice(1, dev_state)

        FakeCupyBase = type("FakeCupyArrayBase", (), {"__module__": "cupy._core.core"})

        class FakeCupyArray(FakeCupyBase):
            """Subclass defined outside cupy.* to test MRO detection + strict device checks."""

            def __init__(self, arr, device):
                self._arr = np.asarray(arr, dtype=np.float64)
                self.device = device
                self.shape = self._arr.shape
                self.ndim = self._arr.ndim
                self.dtype = self._arr.dtype
                self.size = self._arr.size

            def _check_dev(self):
                if dev_state["current"] != self.device.id:
                    raise ValueError(
                        f"Array device {self.device.id} must match current device {dev_state['current']}"
                    )

            def get(self):
                return self._arr.copy()

            def reshape(self, *shape):
                self._check_dev()
                return FakeCupyArray(self._arr.reshape(*shape), self.device)

            @property
            def T(self):
                self._check_dev()
                return FakeCupyArray(self._arr.T, self.device)

            def __matmul__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else np.asarray(other)
                if isinstance(other, FakeCupyArray):
                    other._check_dev()
                return FakeCupyArray(self._arr @ rhs, self.device)

            def __sub__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else other
                return FakeCupyArray(self._arr - rhs, self.device)

            def __add__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else other
                return FakeCupyArray(self._arr + rhs, self.device)

            def __mul__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else other
                return FakeCupyArray(self._arr * rhs, self.device)

            def __rmul__(self, other):
                self._check_dev()
                return FakeCupyArray(other * self._arr, self.device)

            def __truediv__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else other
                return FakeCupyArray(self._arr / rhs, self.device)

            def __ge__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else other
                return FakeCupyArray(self._arr >= rhs, self.device)

            def __le__(self, other):
                self._check_dev()
                rhs = other._arr if isinstance(other, FakeCupyArray) else other
                return FakeCupyArray(self._arr <= rhs, self.device)

            def __getitem__(self, item):
                self._check_dev()
                if isinstance(item, tuple):
                    idx = tuple(
                        part._arr.astype(np.int64) if isinstance(part, FakeCupyArray) else part
                        for part in item
                    )
                elif isinstance(item, FakeCupyArray):
                    item._check_dev()
                    idx = item._arr.astype(np.int64)
                else:
                    idx = item
                return FakeCupyArray(self._arr[idx], self.device)

            def all(self):
                self._check_dev()
                return np.asarray(self._arr.all())

            def item(self):
                self._check_dev()
                return self._arr.item()

            def __float__(self):
                self._check_dev()
                return float(self._arr)

            def __bool__(self):
                self._check_dev()
                return bool(self._arr)

        CupxObj = type("CupxObj", (), {"__module__": "cupyx.scipy.sparse", "device": dev1})
        NoModObj = type("NoModObj", (), {"__module__": None, "device": dev1})
        assert _cupy_dev(FakeCupyArray(np.ones((2, 2)), dev1)) is dev1
        assert _cupy_dev(CupxObj()) is None
        assert _cupy_dev(NoModObj()) is None
        # _cupy_dev_ctx tolerates mock devices without class-level context-manager protocol.
        import types
        plain_dev = types.SimpleNamespace(id=3)
        with _cupy_dev_ctx(plain_dev):
            pass
        inst_cm_dev = types.SimpleNamespace(
            id=3, __enter__=lambda: None, __exit__=lambda *args: None
        )
        with _cupy_dev_ctx(inst_cm_dev):
            pass
        assert _cupy_dev_ctx(dev1) is dev1

        def _unwrap(x):
            if isinstance(x, FakeCupyArray):
                x._check_dev()
                return x._arr
            return np.asarray(x)

        class _FakeLinalg:
            @staticmethod
            def eigvalsh(a):
                return FakeCupyArray(np.linalg.eigvalsh(_unwrap(a)), dev1)

            @staticmethod
            def eigh(a):
                vals, vecs = np.linalg.eigh(_unwrap(a))
                return FakeCupyArray(vals, dev1), FakeCupyArray(vecs, dev1)

            @staticmethod
            def solve(a, b):
                return FakeCupyArray(np.linalg.solve(_unwrap(a), _unwrap(b)), dev1)

            @staticmethod
            def lstsq(a, b, rcond=None):
                return (FakeCupyArray(np.linalg.lstsq(_unwrap(a), _unwrap(b), rcond=rcond)[0], dev1),)

            @staticmethod
            def qr(a, mode="reduced"):
                q, r = np.linalg.qr(_unwrap(a), mode=mode)
                return FakeCupyArray(q, dev1), FakeCupyArray(r, dev1)

        class _FakeRandomState:
            def __init__(self, seed):
                self._rng = np.random.default_rng(int(seed))

            def standard_normal(self, size, dtype=None):
                if dev_state["current"] != 1:
                    raise ValueError("Random draw must execute on target device 1")
                return FakeCupyArray(self._rng.standard_normal(size=size), dev1)

        class _FakeCupyModule:
            __name__ = "cupy"
            float64 = np.float64
            int64 = np.int64
            linalg = _FakeLinalg

            class random:
                RandomState = _FakeRandomState

            @staticmethod
            def asarray(val, dtype=None):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.asarray executed on wrong device")
                arr = val._arr if isinstance(val, FakeCupyArray) else np.asarray(val)
                if dtype is not None:
                    arr = arr.astype(dtype)
                return FakeCupyArray(arr, dev1)

            @staticmethod
            def copy(val):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.copy executed on wrong device")
                return FakeCupyArray(_unwrap(val).copy(), dev1)

            @staticmethod
            def eye(n, dtype=np.float64):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.eye executed on wrong device")
                return FakeCupyArray(np.eye(n, dtype=dtype), dev1)

            @staticmethod
            def full(shape, fill_value, dtype=np.float64):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.full executed on wrong device")
                return FakeCupyArray(np.full(shape, fill_value, dtype=dtype), dev1)

            @staticmethod
            def mean(a, axis=None, keepdims=False):
                return FakeCupyArray(np.mean(_unwrap(a), axis=axis, keepdims=keepdims), dev1)

            @staticmethod
            def std(a, axis=None, ddof=0):
                return FakeCupyArray(np.std(_unwrap(a), axis=axis, ddof=ddof), dev1)

            @staticmethod
            def sum(a, axis=None):
                return FakeCupyArray(np.sum(_unwrap(a), axis=axis), dev1)

            @staticmethod
            def sqrt(a):
                return FakeCupyArray(np.sqrt(_unwrap(a)), dev1)

            @staticmethod
            def abs(a):
                return FakeCupyArray(np.abs(_unwrap(a)), dev1)

            @staticmethod
            def min(a):
                return FakeCupyArray(np.min(_unwrap(a)), dev1)

            @staticmethod
            def any(a):
                return FakeCupyArray(np.any(_unwrap(a)), dev1)

            @staticmethod
            def clip(a, a_min, a_max):
                return FakeCupyArray(np.clip(_unwrap(a), a_min, a_max), dev1)

            @staticmethod
            def diag(a):
                return FakeCupyArray(np.diag(_unwrap(a)), dev1)

            @staticmethod
            def trace(a):
                return FakeCupyArray(np.trace(_unwrap(a)), dev1)

            @staticmethod
            def concatenate(seq, axis=0):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.concatenate executed on wrong device")
                return FakeCupyArray(np.concatenate([_unwrap(s) for s in seq], axis=axis), dev1)

            @staticmethod
            def where(cond):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.where executed on wrong device")
                return (FakeCupyArray(np.where(_unwrap(cond))[0], dev1),)

            @staticmethod
            def isfinite(a):
                if dev_state["current"] != 1:
                    raise ValueError("cupy.isfinite executed on wrong device")
                return FakeCupyArray(np.isfinite(_unwrap(a)), dev1)

        fake_cp = _FakeCupyModule()
        monkeypatch.setitem(sys.modules, "cupy", fake_cp)
        monkeypatch.setattr(kmod, "_get_xp", lambda name: fake_cp if name == "cupy" else np)

        # Build strong-signal data so a finite threshold is selected (exercising xp.where).
        rng = np.random.default_rng(273)
        n, p = 80, 10
        X_np = rng.normal(size=(n, p))
        beta = np.zeros(p)
        beta[:6] = [8.0, -7.0, 6.0, -5.0, 4.0, -3.0]
        y_np = 2.0 + X_np @ beta + rng.normal(scale=0.1, size=n)

        X_d1 = FakeCupyArray(X_np, dev1)
        y_d1 = FakeCupyArray(y_np, dev1)
        assert dev_state["current"] == 0

        # check_finite and _asarray_on_target must enter dev1 context directly.
        check_finite(X_d1, name="X")
        assert dev_state["current"] == 0 and dev_state["entries"] >= 1
        direct_arr = kutils._asarray_on_target(np.ones((2, 2)), fake_cp, dev1, dtype=fake_cp.float64)
        assert isinstance(direct_arr, FakeCupyArray) and dev_state["current"] == 0

        # Fixed-X filter (standardize + build + corr_diff + xp.where) on non-current device 1.
        res_fx = fixed_x_knockoff_filter(
            X_d1, y_d1, q=0.2, method="corr_diff", random_state=7, backend="cupy"
        )
        assert np.isfinite(res_fx.threshold) and res_fx.selected_features.size >= 5
        assert dev_state["current"] == 0

        # OLS statistic on non-current device 1.
        res_ols = fixed_x_knockoff_filter(
            X_d1, y_d1, q=0.2, method="ols_coef_diff", random_state=7, backend="cupy"
        )
        assert np.isfinite(res_ols.W).all() and dev_state["current"] == 0

        # Model-X filter (standardize_unit_variance + multi-draw build + W averaging + xp.where).
        res_mx = model_x_knockoff_filter(
            X_d1, y_d1, q=0.2, method="corr_diff", modelx_draws=3, random_state=7, backend="cupy"
        )
        assert np.isfinite(res_mx.threshold) and res_mx.selected_features.size >= 5
        assert dev_state["current"] == 0

        # Selector fit + transform on non-current device 1.
        sel = KnockoffSelector(
            knockoff_type="fixed_x", q=0.2, method="corr_diff", random_state=7, backend="cupy"
        ).fit(X_d1, y_d1)
        Xt = sel.transform(X_d1)
        assert isinstance(Xt, FakeCupyArray)
        assert Xt.shape == (n, sel.selected_features_.size)
        assert dev_state["current"] == 0


# =============================================================================
# Issue #232: Intercept-orthogonal generated fixed-X knockoffs
# =============================================================================


class TestIssue232InterceptOrthogonalFixedX:
    def test_n_lt_2p_plus_1_and_zero_features_rejected(self):
        X_two = np.array([[-1.0], [1.0]])
        y_two = np.array([-1.0, 1.0])
        Xs = kutils._standardize_design(X_two, np)

        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            kutils._build_fixed_x_knockoffs(Xs, 7, np)
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            fixed_x_knockoff_filter(X_two, y_two, backend="numpy", random_state=7)
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            knockoff_filter(X_two, y_two, knockoff_type="fixed_x", backend="numpy", random_state=7)
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            FixedXKnockoffSelector(backend="numpy", random_state=7).fit(X_two, y_two)
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            KnockoffSelector(knockoff_type="fixed_x", backend="numpy", random_state=7).fit(
                X_two, y_two
            )

        # n = 2*p for p=4 (n=8 < 9) also rejected.
        rng = np.random.default_rng(232)
        X_8_4 = rng.normal(size=(8, 4))
        y_8 = rng.normal(size=8)
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            fixed_x_knockoff_filter(X_8_4, y_8, backend="numpy", random_state=7)

        # Zero features rejected cleanly.
        with pytest.raises(ValueError, match="at least 1 feature"):
            kutils._build_fixed_x_knockoffs(np.empty((5, 0), dtype=np.float64), 7, np)

    @pytest.mark.parametrize("n,p", [(3, 1), (5, 2), (13, 6), (30, 6), (80, 6)])
    def test_generated_fixed_x_centered_and_preserves_projected_gram(self, n, p):
        rng = np.random.default_rng(123 + n + p)
        X = np.array([[-1.0], [0.0], [1.0]]) if (n, p) == (3, 1) else rng.normal(size=(n, p))
        Xs = kutils._standardize_design(X, np)
        Xk = kutils._build_fixed_x_knockoffs(Xs, 7, np)

        P = np.eye(n) - np.ones((n, n)) / float(n)
        Sigma = Xs.T @ Xs

        # Zero column means.
        np.testing.assert_allclose(Xs.mean(axis=0), 0.0, atol=1e-13)
        np.testing.assert_allclose(Xk.mean(axis=0), 0.0, atol=1e-13)

        # Raw Gram == Projected Gram for both X and Xk, and cross-Gram = Sigma - S (diagonal S >= 0).
        np.testing.assert_allclose(Xk.T @ Xk, Sigma, atol=1e-12)
        np.testing.assert_allclose(Xs.T @ P @ Xs, Sigma, atol=1e-12)
        np.testing.assert_allclose(Xk.T @ P @ Xk, Sigma, atol=1e-12)
        np.testing.assert_allclose(Xs.T @ P @ Xk, Xs.T @ Xk, atol=1e-12)

        S_mat = Sigma - (Xs.T @ P @ Xk)
        off_diag = S_mat - np.diag(np.diag(S_mat))
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-12)
        assert np.all(np.diag(S_mat) > 0.0)

        # Joint projected Gram is positive semidefinite.
        joint = np.concatenate([Xs, Xk], axis=1)
        eigvals = np.linalg.eigvalsh(joint.T @ P @ joint)
        assert float(np.min(eigvals)) >= -1e-12

    @pytest.mark.parametrize(
        "method,compat_mode,lasso_cv_impl",
        [
            ("corr_diff", "statgpu", "auto"),
            ("ols_coef_diff", "statgpu", "auto"),
            ("lasso_coef_diff", "statgpu", "statgpu"),
            ("lasso_coef_diff", "knockpy", "statgpu"),
        ],
    )
    def test_generated_fixed_x_response_shift_invariance(
        self, clean_caches, method, compat_mode, lasso_cv_impl
    ):
        rng = np.random.default_rng(77)
        X = rng.normal(size=(40, 4))
        y = 3.0 * X[:, 0] + rng.normal(size=40)
        opts = dict(
            method=method,
            compat_mode=compat_mode,
            lasso_cv_impl=lasso_cv_impl,
            random_state=19,
            backend="numpy",
        )
        r1 = fixed_x_knockoff_filter(X, y, **opts)
        r2 = fixed_x_knockoff_filter(X, y + 100.0, **opts)
        np.testing.assert_allclose(r1.W, r2.W, rtol=1e-6, atol=1e-6)

    def test_gaussian_null_sign_symmetry_on_effective_centered_design(self):
        # At n=3, p=1 under y ~ N(0, I), X_std^T P y and X_knock^T P y are iid N(0, 1),
        # so W must take both positive and negative signs symmetrically (no systematic bias).
        X = np.array([[-1.0], [0.0], [1.0]])
        rng = np.random.default_rng(2027)
        signs = []
        for _ in range(200):
            y = rng.normal(size=3)
            res = fixed_x_knockoff_filter(X, y, method="corr_diff", backend="numpy", random_state=7)
            signs.append(float(res.W[0]))
        signs_arr = np.asarray(signs)
        n_pos = int(np.count_nonzero(signs_arr > 0.0))
        n_neg = int(np.count_nonzero(signs_arr < 0.0))
        assert n_pos > 60 and n_neg > 60

    def test_supplied_xk_bypasses_automatic_2p_plus_1_check(self):
        # Supplied Xk bypasses _build_fixed_x_knockoffs (caller validates geometry).
        X = np.array([[-1.0], [1.0]])
        Xk = np.array([[1.0], [-1.0]])
        y = np.array([1.0, -1.0])
        res = fixed_x_knockoff_filter(X, y, Xk=Xk, backend="numpy")
        assert res.metadata["xk_source"] == "provided"
        assert res.W.shape == (1,)

    def test_torch_cpu_intercept_orthogonal_fixed_x(self):
        torch = pytest.importorskip("torch")
        for n, p in ((3, 1), (30, 6)):
            X_np = (
                np.array([[-1.0], [0.0], [1.0]])
                if (n, p) == (3, 1)
                else np.random.default_rng(232 + n).normal(size=(n, p))
            )
            X_t = torch.as_tensor(X_np, dtype=torch.float64, device="cpu")
            Xs = kutils._standardize_design(X_t, torch)
            Xk = kutils._build_fixed_x_knockoffs(Xs, 7, torch)
            assert Xk.device.type == "cpu"
            Xs_np = Xs.numpy()
            Xk_np = Xk.numpy()
            P = np.eye(n) - np.ones((n, n)) / float(n)
            np.testing.assert_allclose(Xk_np.mean(axis=0), 0.0, atol=1e-12)
            np.testing.assert_allclose(Xk_np.T @ Xk_np, Xs_np.T @ Xs_np, atol=1e-12)
            np.testing.assert_allclose(Xk_np.T @ P @ Xk_np, Xs_np.T @ P @ Xs_np, atol=1e-12)

            y_t = torch.as_tensor(
                np.random.default_rng(99 + n).normal(size=n), dtype=torch.float64, device="cpu"
            )
            r1 = fixed_x_knockoff_filter(X_t, y_t, method="corr_diff", random_state=7, backend="torch")
            r2 = fixed_x_knockoff_filter(
                X_t, y_t + 50.0, method="corr_diff", random_state=7, backend="torch"
            )
            np.testing.assert_allclose(r1.W, r2.W, atol=1e-12)

        X_two = torch.as_tensor([[-1.0], [1.0]], dtype=torch.float64, device="cpu")
        y_two = torch.as_tensor([-1.0, 1.0], dtype=torch.float64, device="cpu")
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            fixed_x_knockoff_filter(X_two, y_two, backend="torch", random_state=7)


# =============================================================================
# Issue #242: Native Torch model-X random_state & RNG isolation
# =============================================================================


class TestIssue242TorchModelXSeed:
    @pytest.mark.parametrize("consumer", ["model_x", "unified", "selector"])
    @pytest.mark.parametrize("draws", [1, None])
    def test_torch_cpu_model_x_honors_random_state_without_mutating_global_rng(
        self, consumer, draws
    ):
        torch = pytest.importorskip("torch")
        rng = np.random.default_rng(21)
        X_np = rng.normal(size=(80, 5))
        y_np = X_np[:, 0] + rng.normal(size=80)
        X = torch.as_tensor(X_np, dtype=torch.float64, device="cpu")
        y = torch.as_tensor(y_np, dtype=torch.float64, device="cpu")

        def _run(seed):
            kwargs = dict(backend="torch", method="corr_diff", random_state=seed)
            if draws is not None:
                kwargs["modelx_draws"] = draws
            if consumer == "model_x":
                return model_x_knockoff_filter(X, y, **kwargs)
            if consumer == "unified":
                return knockoff_filter(X, y, knockoff_type="model_x", **kwargs)
            return KnockoffSelector(knockoff_type="model_x", **kwargs).fit(X, y).result_

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(888)
            state_before = torch.get_rng_state().clone()
            first = _run(123)
            assert torch.equal(torch.get_rng_state(), state_before)
            second = _run(123)
            assert torch.equal(torch.get_rng_state(), state_before)
            np.testing.assert_array_equal(first.W, second.W)
            np.testing.assert_array_equal(first.selected_features, second.selected_features)

            torch.manual_seed(888)
            a = _run(123)
            torch.manual_seed(888)
            b = _run(456)
            assert float(np.max(np.abs(a.W - b.W))) > 1e-6


# =============================================================================
# Physical GPU tests (CuPy CUDA + Torch CUDA)
# =============================================================================


@pytest.mark.gpu
class TestP1Batch3APhysicalGPU:
    @pytest.mark.parametrize("gpu_backend", ["cupy", "torch"])
    def test_issue185_hadamard_ties_gpu(self, gpu_backend):
        X, Xk, y = _hadamard_tie_fixture()
        perm = np.array([2, 0, 1])

        if gpu_backend == "cupy":
            cp = _require_or_skip_cupy()
            X_b, Xk_b, y_b = cp.asarray(X), cp.asarray(Xk), cp.asarray(y)
            Xp_b, Xkp_b = cp.asarray(X[:, perm]), cp.asarray(Xk[:, perm])
        else:
            torch = _require_or_skip_torch_cuda()
            X_b = torch.as_tensor(X, dtype=torch.float64, device="cuda:0")
            Xk_b = torch.as_tensor(Xk, dtype=torch.float64, device="cuda:0")
            y_b = torch.as_tensor(y, dtype=torch.float64, device="cuda:0")
            Xp_b = torch.as_tensor(X[:, perm], dtype=torch.float64, device="cuda:0")
            Xkp_b = torch.as_tensor(Xk[:, perm], dtype=torch.float64, device="cuda:0")

        for fdr_control, q, expect_sel in (
            ("knockoff_plus", 0.5, False),
            ("knockoff", 0.25, False),
            ("knockoff", 0.5, True),
        ):
            r1 = fixed_x_knockoff_filter(
                X_b, y_b, Xk=Xk_b, q=q, method="corr_diff",
                fdr_control=fdr_control, backend=gpu_backend,
            )
            r2 = fixed_x_knockoff_filter(
                Xp_b, y_b, Xk=Xkp_b, q=q, method="corr_diff",
                fdr_control=fdr_control, backend=gpu_backend,
            )
            if expect_sel:
                assert r1.threshold == pytest.approx(8.0)
                assert r2.threshold == pytest.approx(8.0)
                assert sorted(r1.selected_features.tolist()) == [0, 1]
                assert sorted(perm[r2.selected_features].tolist()) == [0, 1]
            else:
                assert np.isinf(r1.threshold) and np.isinf(r2.threshold)
                assert r1.selected_features.size == 0 and r2.selected_features.size == 0

    @pytest.mark.parametrize("gpu_backend", ["cupy", "torch"])
    def test_issue211_gpu_in_place_mutation_and_device_preservation(self, clean_caches, gpu_backend):
        X_np, Xk_np = _centered_orthogonal_pair(seed=53)
        y0_np = 5.0 * X_np[:, 0]
        y1_np = 5.0 * X_np[:, 1]
        n_big = 250
        sampled = set(np.linspace(0, n_big - 1, 100, dtype=int).tolist())
        unsampled = next(i for i in range(n_big) if i not in sampled)

        if gpu_backend == "cupy":
            cp = _require_or_skip_cupy()
            X_cp, Xk_cp, y_cp = cp.asarray(X_np), cp.asarray(Xk_np), cp.asarray(y0_np)
            r_cp0 = fixed_x_knockoff_filter(
                X_cp, y_cp, Xk=Xk_cp, method="lasso_coef_diff",
                random_state=17, backend="cupy", lasso_cv_impl="statgpu",
            )
            assert int(np.argmax(r_cp0.W)) == 0
            y_cp[:] = cp.asarray(y1_np)
            r_cp1 = fixed_x_knockoff_filter(
                X_cp, y_cp, Xk=Xk_cp, method="lasso_coef_diff",
                random_state=17, backend="cupy", lasso_cv_impl="statgpu",
            )
            assert int(np.argmax(r_cp1.W)) == 1
            w_cp_hit = kutils._lasso_coef_diff_statistics(
                X_cp, Xk_cp, y_cp, cp, random_state=17, backend_name="cupy", lasso_cv_impl="statgpu"
            )
            assert isinstance(w_cp_hit, cp.ndarray) and int(w_cp_hit.device.id) == int(X_cp.device.id)

            g_cp = cp.zeros((n_big, 4), dtype=cp.float64)
            t0 = _array_content_token(g_cp)
            g_cp[unsampled, 2] = 42.0
            assert _array_content_token(g_cp) != t0
            assert t0[0] == "cupy" and t0[1].startswith("cuda:")
        else:
            torch = _require_or_skip_torch_cuda()
            X_t = torch.as_tensor(X_np, dtype=torch.float64, device="cuda:0")
            Xk_t = torch.as_tensor(Xk_np, dtype=torch.float64, device="cuda:0")
            y_t = torch.as_tensor(y0_np, dtype=torch.float64, device="cuda:0")
            r_t0 = fixed_x_knockoff_filter(
                X_t, y_t, Xk=Xk_t, method="lasso_coef_diff",
                random_state=17, backend="torch", lasso_cv_impl="statgpu",
            )
            assert int(np.argmax(r_t0.W)) == 0
            y_t.copy_(torch.as_tensor(y1_np, dtype=torch.float64, device="cuda:0"))
            r_t1 = fixed_x_knockoff_filter(
                X_t, y_t, Xk=Xk_t, method="lasso_coef_diff",
                random_state=17, backend="torch", lasso_cv_impl="statgpu",
            )
            assert int(np.argmax(r_t1.W)) == 1
            w_t_hit = kutils._lasso_coef_diff_statistics(
                X_t, Xk_t, y_t, torch, random_state=17, backend_name="torch", lasso_cv_impl="statgpu"
            )
            assert isinstance(w_t_hit, torch.Tensor) and w_t_hit.device == X_t.device

            g_t = torch.zeros((n_big, 4), dtype=torch.float64, device="cuda:0")
            tt0 = _array_content_token(g_t)
            g_t[unsampled, 2] = 42.0
            assert _array_content_token(g_t) != tt0
            assert tt0[0] == "torch" and tt0[1] == "cuda:0"
            assert _array_content_token(g_t.to(torch.bfloat16)) is not None
            assert _array_content_token(g_t.to(torch.float32)) != _array_content_token(g_t)

    @pytest.mark.parametrize("gpu_backend", ["cupy", "torch"])
    def test_issue232_intercept_orthogonal_fixed_x_gpu(self, gpu_backend):
        if gpu_backend == "cupy":
            xp_mod = _require_or_skip_cupy()
            conv = lambda a: xp_mod.asarray(a, dtype=xp_mod.float64)
        else:
            xp_mod = _require_or_skip_torch_cuda()
            conv = lambda a: xp_mod.as_tensor(a, dtype=xp_mod.float64, device="cuda:0")

        for n, p in ((3, 1), (30, 6)):
            X_np = (
                np.array([[-1.0], [0.0], [1.0]])
                if (n, p) == (3, 1)
                else np.random.default_rng(232 + n).normal(size=(n, p))
            )
            P = np.eye(n) - np.ones((n, n)) / float(n)
            X_dev = conv(X_np)
            Xs = kutils._standardize_design(X_dev, xp_mod)
            Xk = kutils._build_fixed_x_knockoffs(Xs, 7, xp_mod)
            if gpu_backend == "torch":
                assert Xk.device == X_dev.device
            else:
                assert int(Xk.device.id) == int(X_dev.device.id)
            Xs_np = kutils._to_numpy(Xs)
            Xk_np = kutils._to_numpy(Xk)
            np.testing.assert_allclose(Xk_np.mean(axis=0), 0.0, atol=1e-12)
            np.testing.assert_allclose(Xk_np.T @ Xk_np, Xs_np.T @ Xs_np, atol=1e-11)
            np.testing.assert_allclose(Xk_np.T @ P @ Xk_np, Xs_np.T @ P @ Xs_np, atol=1e-11)
            np.testing.assert_allclose(Xs_np.T @ P @ Xk_np, Xs_np.T @ Xk_np, atol=1e-11)

            y_np = np.random.default_rng(99 + n).normal(size=n)
            r1 = fixed_x_knockoff_filter(
                conv(X_np), conv(y_np), method="corr_diff",
                random_state=7, backend=gpu_backend,
            )
            r2 = fixed_x_knockoff_filter(
                conv(X_np), conv(y_np + 50.0), method="corr_diff",
                random_state=7, backend=gpu_backend,
            )
            np.testing.assert_allclose(r1.W, r2.W, atol=1e-11)

        X_two = np.array([[-1.0], [1.0]])
        y_two = np.array([-1.0, 1.0])
        with pytest.raises(ValueError, match=r"2 \* n_features \+ 1"):
            fixed_x_knockoff_filter(conv(X_two), conv(y_two), backend=gpu_backend)

    @pytest.mark.parametrize("consumer", ["model_x", "unified", "selector"])
    def test_issue242_torch_cuda_model_x_honors_random_state(self, consumer):
        torch = _require_or_skip_torch_cuda()
        rng = np.random.default_rng(242)
        X_np = rng.normal(size=(80, 5))
        y_np = X_np[:, 0] + rng.normal(size=80)
        X = torch.as_tensor(X_np, dtype=torch.float64, device="cuda:0")
        y = torch.as_tensor(y_np, dtype=torch.float64, device="cuda:0")

        def _run(seed):
            kwargs = dict(backend="torch", method="corr_diff", modelx_draws=1, random_state=seed)
            if consumer == "model_x":
                return model_x_knockoff_filter(X, y, **kwargs)
            if consumer == "unified":
                return knockoff_filter(X, y, knockoff_type="model_x", **kwargs)
            return KnockoffSelector(knockoff_type="model_x", **kwargs).fit(X, y).result_

        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(888)
            torch.cuda.manual_seed_all(888)
            cpu_before = torch.get_rng_state().clone()
            cuda_before = [s.clone() for s in torch.cuda.get_rng_state_all()]

            first = _run(123)
            second = _run(123)
            diff = _run(456)

            assert torch.equal(torch.get_rng_state(), cpu_before)
            assert all(
                torch.equal(b, a)
                for b, a in zip(cuda_before, torch.cuda.get_rng_state_all())
            )
            np.testing.assert_array_equal(first.W, second.W)
            assert float(np.max(np.abs(first.W - diff.W))) > 1e-6
