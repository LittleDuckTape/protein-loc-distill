# Results

- baseline/      Milestone: data statistics and a preliminary student-alone baseline (3,000 proteins, logistic regression).
- fixed/         Distillation experiments, all 28,303 proteins, 5 folds x 3 seeds, decision threshold 0.5 (ablation).
- tuned/         Same experiments with per-class thresholds tuned on the validation split (main results).
- alpha_T_grid/  Validation grid over T in {2, 3, 5} and alpha in {0.3, 0.5, 0.7}, selected per fold and student (report Section 7.4). alpha = 0.7, T = 2 was chosen in all 20 fold-student combinations and changed test macro-F1 by at most 0.003; the main results keep the fixed alpha = 0.5, T = 2.
- timing/        Single-GPU embedding speed per model (Tesla T4), the single-node baseline for RQ3.
- distributed/   Teacher-serving sweep on 1, 2 and 4 nodes with static and dynamic load balancing, and the injected-failure runs (RQ3, RQ4).

Embeddings (.npy) are not stored here because of their size; regenerate them with src/embed.py.