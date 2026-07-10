import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from collections import defaultdict


class PUMiner:
    def __init__(self, spy_folds=5, n_iterations=3, n_bootstrap=100,
                 stability_thr=0.9, threshold_pct=15.0, seed=42, verbose=True):
        self.spy_folds = spy_folds
        self.n_iterations = n_iterations
        self.n_bootstrap = n_bootstrap
        self.stability_thr = stability_thr
        self.threshold_pct = threshold_pct
        self.seed = seed
        self.verbose = verbose
        self._selected_C = 0.1  # updated by _select_C at start of mine()

    # ------------------------------------------------------------------
    def mine(self, pos_uids, unlabeled_uids, embeddings):
        """
        Run full PU mining pipeline.
        pos_uids: known positives
        unlabeled_uids: all unlabeled candidates
        embeddings: dict {uid: tensor}
        Returns: (rn_uids, full_stats_dict)
        """
        rng = np.random.default_rng(self.seed)

        # Filter to proteins that have embeddings
        pos_arr = [u for u in pos_uids if u in embeddings]
        unl_arr = [u for u in unlabeled_uids if u in embeddings]

        if self.verbose:
            print(f"PU Mining: {len(pos_arr)} positives, {len(unl_arr)} unlabeled")

        X_pos = np.stack([embeddings[u].numpy() for u in pos_arr])
        X_unl = np.stack([embeddings[u].numpy() for u in unl_arr])

        # ---- Select regularization C via 3-fold nested CV ----
        self._selected_C = self._select_C(X_pos, X_unl, rng)

        # ---- Phase 1: iterative refinement ----
        candidate_mask = np.ones(len(unl_arr), dtype=bool)  # start: all unlabeled as candidates

        cross_fold_freq = np.zeros(len(unl_arr))  # how often each unlabeled is called RN (full length)

        for iteration in range(self.n_iterations + 1):
            if self.verbose:
                print(f"  Iteration {iteration}: {candidate_mask.sum()} candidate negatives")
            neg_cand_idx = np.where(candidate_mask)[0]

            _, round_freq = self._run_spy_round(
                X_pos, X_unl, neg_cand_idx, rng
            )

            # Build full-length freq array (proteins not in this round get 0)
            freq_all = np.zeros(len(unl_arr))
            freq_all[neg_cand_idx] = round_freq

            if iteration < self.n_iterations:
                candidate_mask = freq_all >= (self.spy_folds * 0.4)  # called RN in ≥40% of spy folds
            else:
                cross_fold_freq = freq_all  # final round: full-length array

        # ---- Phase 2: bootstrap stability ----
        if self.verbose:
            print(f"  Bootstrap stability ({self.n_bootstrap} rounds)...")

        # Use final candidate set from refinement
        final_cand_idx = np.where(candidate_mask)[0]
        X_neg_final = X_unl[final_cand_idx]

        stability = self._bootstrap_stability(X_pos, X_unl, final_cand_idx,
                                               cross_fold_freq, rng)
        stable_mask = stability > self.stability_thr
        rn_local_idx = final_cand_idx[stable_mask]

        if self.verbose:
            print(f"  After stability filter: {len(rn_local_idx)} reliable negatives")

        rn_uids = [unl_arr[i] for i in rn_local_idx]
        self._last_n_rn = len(rn_uids)
        self._last_n_pos = len(pos_arr)
        self._last_n_unl = len(unl_arr)

        # Build O(1) lookup: unlabeled idx → position in stability array
        cand_pos_lookup = {int(idx): pos for pos, idx in enumerate(final_cand_idx)}

        # Fill pu_score for all unlabeled using a final L2-LR trained on pos vs RNs
        pu_scores = self._score_with_final_lr(X_pos, X_unl, rn_local_idx)

        # Build stats dict per unlabeled protein
        stats = {}
        for local_idx, uid in enumerate(unl_arr):
            stab_pos = cand_pos_lookup.get(local_idx)
            stab_val = float(stability[stab_pos]) if stab_pos is not None else 0.0
            stats[uid] = {
                "pu_score": float(pu_scores[local_idx]),
                "cross_fold_rn_freq": float(cross_fold_freq[local_idx]) / self.spy_folds,
                "bootstrap_stability": stab_val,
            }

        return rn_uids, stats

    # ------------------------------------------------------------------
    def _run_spy_round(self, X_pos, X_unl, neg_cand_idx, rng):
        """
        Run one round of spy sampling across spy_folds.
        Returns: (spy_score_list, per_unlabeled_rn_freq_array)
        """
        n_pos = len(X_pos)
        n_unl = len(X_unl)
        X_neg_cand = X_unl[neg_cand_idx]

        # Assign each positive to a spy fold
        spy_fold_assign = np.zeros(n_pos, dtype=int)
        fold_size = max(1, n_pos // self.spy_folds)
        shuffled = rng.permutation(n_pos)
        for i, idx in enumerate(shuffled):
            spy_fold_assign[idx] = i // fold_size if i // fold_size < self.spy_folds else self.spy_folds - 1

        all_spy_scores = []
        rn_freq = np.zeros(len(neg_cand_idx))

        for fold in range(self.spy_folds):
            spy_mask = spy_fold_assign == fold
            train_pos_mask = ~spy_mask

            X_train_pos = X_pos[train_pos_mask]
            X_spy = X_pos[spy_mask]

            # Combine: training positives + spy (disguised) + candidate negatives
            X_train = np.concatenate([X_train_pos, X_spy, X_neg_cand], axis=0)
            y_train = np.array(
                [1] * len(X_train_pos) + [0] * len(X_spy) + [0] * len(X_neg_cand),
                dtype=float
            )

            clf, scaler = self._fit_lr(X_train, y_train, rng)

            # Score everything
            X_all_scaled = scaler.transform(np.concatenate([X_spy, X_neg_cand], axis=0))
            scores = clf.predict_proba(X_all_scaled)[:, 1]

            spy_s = scores[:len(X_spy)]
            neg_s = scores[len(X_spy):]
            all_spy_scores.extend(spy_s.tolist())

            # Threshold at 15th percentile of spy scores
            if len(spy_s) > 0:
                thr = np.percentile(spy_s, self.threshold_pct)
                is_rn = neg_s < thr
                rn_freq += is_rn.astype(float)

        return all_spy_scores, rn_freq

    # ------------------------------------------------------------------
    def _bootstrap_stability(self, X_pos, X_unl, final_cand_idx, cross_fold_freq, rng):
        """
        100 bootstrap rounds to estimate stability of each candidate negative.
        Returns: stability array (len = len(final_cand_idx))
        """
        X_neg_cand = X_unl[final_cand_idx]
        n_pos = len(X_pos)
        n_neg = len(X_neg_cand)
        is_rn_count = np.zeros(n_neg, dtype=float)

        # Use cross_fold_freq for initial threshold
        # For each bootstrap round, use spy scores to call RNs
        for b_round in range(self.n_bootstrap):
            # Bootstrap sample
            pos_idx = rng.integers(0, n_pos, size=n_pos)
            neg_idx = rng.integers(0, n_neg, size=n_neg)
            X_pos_b = X_pos[pos_idx]
            X_neg_b = X_neg_cand[neg_idx]

            # Spy: hold out 20% of bootstrap positives as spies
            n_spy = max(1, n_pos // 5)
            spy_pos_idx = rng.choice(n_pos, size=n_spy, replace=False)
            spy_mask = np.zeros(n_pos, dtype=bool)
            spy_mask[spy_pos_idx] = True

            X_train_pos = X_pos_b[~spy_mask]
            X_spy = X_pos_b[spy_mask]

            X_train = np.concatenate([X_train_pos, X_spy, X_neg_b], axis=0)
            y_train = np.array(
                [1] * len(X_train_pos) + [0] * len(X_spy) + [0] * len(X_neg_b),
                dtype=float
            )
            clf, scaler = self._fit_lr(X_train, y_train, rng)

            # Score all candidate negatives
            X_all_scaled = scaler.transform(np.concatenate([X_spy, X_neg_cand], axis=0))
            scores = clf.predict_proba(X_all_scaled)[:, 1]
            spy_s = scores[:len(X_spy)]
            neg_s = scores[len(X_spy):]

            if len(spy_s) > 0:
                thr = np.percentile(spy_s, self.threshold_pct)
                is_rn_count += (neg_s < thr).astype(float)

        return is_rn_count / self.n_bootstrap

    # ------------------------------------------------------------------
    def _select_C(self, X_pos, X_unl, rng,
                  C_values=(0.01, 0.1, 1.0, 10.0), cv_folds=3):
        """
        Select L2 regularization C via 3-fold stratified CV on pos vs sample of unlabeled.
        Uses AUROC as selection criterion.
        Called once per mine() invocation; result stored in self._selected_C.
        """
        n_neg = min(len(X_unl), len(X_pos) * 10)
        neg_idx = rng.choice(len(X_unl), size=n_neg, replace=False)
        X_all = np.concatenate([X_pos, X_unl[neg_idx]], axis=0)
        y_all = np.array([1] * len(X_pos) + [0] * n_neg, dtype=float)

        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X_all)

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                              random_state=int(rng.integers(1000)))
        best_C = 0.1
        best_score = -1.0
        for C in C_values:
            fold_scores = []
            for tr_idx, va_idx in skf.split(X_sc, y_all):
                clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs",
                                         random_state=int(rng.integers(1000)))
                clf.fit(X_sc[tr_idx], y_all[tr_idx])
                preds = clf.predict_proba(X_sc[va_idx])[:, 1]
                if len(np.unique(y_all[va_idx])) > 1:
                    fold_scores.append(roc_auc_score(y_all[va_idx], preds))
            if fold_scores and np.mean(fold_scores) > best_score:
                best_score = np.mean(fold_scores)
                best_C = C

        if self.verbose:
            print(f"  C selected: {best_C} (3-fold CV AUROC={best_score:.4f})")
        return best_C

    # ------------------------------------------------------------------
    def _fit_lr(self, X, y, rng):
        """Fit L2-regularized logistic regression with standardization."""
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        clf = LogisticRegression(
            C=self._selected_C, max_iter=1000, solver="lbfgs",
            random_state=int(rng.integers(1000))
        )
        clf.fit(X_sc, y)
        return clf, scaler

    # ------------------------------------------------------------------
    def _score_with_final_lr(self, X_pos, X_unl, rn_idx):
        """Train final LR on all positives vs RNs, score all unlabeled."""
        if len(rn_idx) == 0:
            return np.zeros(len(X_unl))
        X_neg = X_unl[rn_idx]
        X_train = np.concatenate([X_pos, X_neg], axis=0)
        y_train = np.array([1] * len(X_pos) + [0] * len(X_neg), dtype=float)
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X_train)
        clf = LogisticRegression(C=self._selected_C, max_iter=1000, solver="lbfgs",
                                 random_state=self.seed)
        clf.fit(X_sc, y_train)
        X_unl_sc = scaler.transform(X_unl)
        return clf.predict_proba(X_unl_sc)[:, 1]

    # ------------------------------------------------------------------
    def estimate_threshold_sensitivity(self, X_pos, X_unl, rn_candidates,
                                       pcts=(5, 10, 15, 20, 25, 30)):
        """Sensitivity analysis: vary threshold percentile."""
        rng = np.random.default_rng(self.seed)
        results = []
        for pct in pcts:
            old_thr = self.threshold_pct
            self.threshold_pct = pct
            spy_s, rn_freq = self._run_spy_round(X_pos, X_unl, rn_candidates, rng)
            n_rn = int((rn_freq >= self.spy_folds * 0.4).sum())
            results.append({"threshold_pct": pct, "n_rn": n_rn})
            self.threshold_pct = old_thr
        return results

    def estimate_fold_sensitivity(self, X_pos, X_unl, rn_candidates,
                                  fold_vals=(3, 5, 10)):
        """Sensitivity analysis: vary number of spy folds."""
        rng = np.random.default_rng(self.seed)
        results = []
        for k in fold_vals:
            old_k = self.spy_folds
            self.spy_folds = k
            spy_s, rn_freq = self._run_spy_round(X_pos, X_unl, rn_candidates, rng)
            n_rn = int((rn_freq >= k * 0.4).sum())
            results.append({"spy_folds": k, "n_rn": n_rn})
            self.spy_folds = old_k
        return results
