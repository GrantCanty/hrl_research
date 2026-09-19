# Scientific Sweep Summary

## Detection (Student 1) vs Decision (Student 2) false positives

Primary rates use the change EVENT as the unit and option validity as the ground truth: a positive is an event that took the running option's target off the objective that actually earns reward, so Detection TP = fraction of those events at which M crossed tau while the option was invalidated, and Detection FP = fraction of the remaining events at which M crossed tau while the option was still valid. Decision TP/FP are the same for beta firing a non-natural switch.

The columns marked *(severity)* keep the older accounting, which called every conflicting episode a positive and every compatible/decoy one a negative. The two disagree because severity is defined against a list position while the meta-policy may pursue any outstanding colour; the per-condition line above each table counts the disagreements.

Detection rows are measured on the reference trajectory reported by the per-condition benchmark.

### conflicting / anchored_early — scheduled change step (mean) 2.21, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_conflicting_candidate |
|---|---|---|
| flat_rl | 2975 / 3000 | 25 |
| fixed_duration | 2975 / 3000 | 25 |
| goal_reached | 2975 / 3000 | 25 |
| immediate | 2975 / 3000 | 25 |
| value_based | 2975 / 3000 | 25 |
| delib_cost_0 | 2975 / 3000 | 25 |
| delib_cost_2 | 2975 / 3000 | 25 |
| delib_cost_5 | 2975 / 3000 | 25 |
| option_critic | 2975 / 3000 | 25 |
| trio | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.7 | 2975 / 3000 | 25 |
| learned | 2975 / 3000 | 25 |
| learned_watchdog | 2975 / 3000 | 25 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2975, mean diff -0.81, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2975, mean diff 9.49, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 897 of 2975 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 48.0% | 3.8% | n/a | 47.9% | 10.28 ± 1.69 | 1.50 | 3.50 | 5.00 |
| goal_reached | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.47 | 3.47 |
| immediate | 100.0% | 97.6% | n/a | 98.3% | 0.00 ± 0.00 | 0.97 | 2.88 | 3.86 |
| value_based | 23.4% | 59.1% | n/a | 58.3% | 0.01 ± 0.14 | 7.18 | 3.13 | 10.31 |
| delib_cost_0 | 32.8% | 78.4% | n/a | 72.8% | 0.01 ± 0.18 | 1.74 | 3.03 | 4.77 |
| delib_cost_2 | 21.0% | 58.7% | n/a | 57.3% | 0.01 ± 0.14 | 1.17 | 3.16 | 4.33 |
| delib_cost_5 | 10.4% | 27.1% | n/a | 30.0% | 0.01 ± 0.13 | 0.56 | 3.36 | 3.92 |
| option_critic | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.47 | 3.47 |
| trio | 26.0% | 47.1% | n/a | 53.0% | 0.46 ± 1.05 | 4.81 | 3.23 | 8.04 |
| mismatch_threshold_cusum_0.3 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 | 0.68 | 2.89 | 3.56 |
| mismatch_threshold_cusum_0.5 | 0.0% | 91.2% | n/a | 63.7% | 1.00 ± 0.00 | 0.63 | 2.92 | 3.55 |
| mismatch_threshold_cusum_0.7 | 0.0% | 91.2% | n/a | 63.7% | 1.00 ± 0.00 | 0.63 | 2.92 | 3.55 |
| mismatch_threshold_geometric_0.3 | 0.0% | 28.4% | n/a | 19.9% | 0.00 ± 0.00 | 0.20 | 3.29 | 3.49 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 | 0.01 | 3.47 | 3.47 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.47 | 3.47 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 | 0.68 | 2.89 | 3.56 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 | 0.68 | 2.89 | 3.56 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 | 0.68 | 2.89 | 3.56 |
| mismatch_threshold_predictive_0.3 | 0.0% | 56.5% | n/a | 39.5% | 0.00 ± 0.00 | 0.39 | 3.11 | 3.51 |
| mismatch_threshold_predictive_0.5 | 0.0% | 8.3% | n/a | 5.8% | 0.00 ± 0.00 | 0.06 | 3.42 | 3.47 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.6% | n/a | 0.4% | 0.00 ± 0.00 | 0.00 | 3.47 | 3.48 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 | 0.68 | 2.89 | 3.56 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 90.1% | n/a | 63.0% | 0.00 ± 0.00 | 0.62 | 2.93 | 3.56 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 32.6% | n/a | 22.8% | 0.00 ± 0.00 | 0.23 | 3.27 | 3.50 |
| mismatch_threshold_value_based_0.3 | 0.0% | 10.4% | n/a | 7.3% | 0.13 ± 1.17 | 0.07 | 3.42 | 3.49 |
| mismatch_threshold_value_based_0.5 | 0.0% | 2.1% | n/a | 1.4% | 0.14 ± 0.90 | 0.01 | 3.47 | 3.48 |
| mismatch_threshold_value_based_0.7 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 | 0.01 | 3.47 | 3.48 |
| learned | 6.0% | 38.9% | n/a | 32.2% | 1.59 ± 3.21 | 0.52 | 3.26 | 3.78 |
| learned_watchdog | 10.5% | 38.9% | n/a | 36.6% | 1.55 ± 2.77 | 0.88 | 3.27 | 4.15 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 3.30 ± 3.17 | n/a | n/a |
| goal_reached | 4.62 ± 17.53 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 1.07 ± 4.92 | n/a | n/a |
| delib_cost_0 | 0.51 ± 1.57 | n/a | n/a |
| delib_cost_2 | 1.08 ± 4.92 | n/a | n/a |
| delib_cost_5 | 2.41 ± 10.37 | n/a | n/a |
| option_critic | 4.62 ± 17.53 | n/a | n/a |
| trio | 1.31 ± 1.94 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 3.33 ± 15.13 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 4.59 ± 17.54 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 4.62 ± 17.53 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 2.19 ± 13.01 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 4.34 ± 17.55 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 4.60 ± 17.54 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.35 ± 4.67 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 2.95 ± 13.75 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 3.49 ± 13.74 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 4.18 ± 15.78 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 4.37 ± 16.39 | n/a | n/a |
| learned | 2.18 ± 2.94 | n/a | n/a |
| learned_watchdog | 2.17 ± 2.82 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 91.2% | n/a | 63.7% | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 91.2% | n/a | 63.7% | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 28.4% | n/a | 19.9% | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a |
| goal_identity | 0.3 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 56.5% | n/a | 39.5% | 0.00 ± 0.00 |
| predictive | 0.5 | 0.0% | 8.3% | n/a | 5.8% | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.6% | n/a | 0.4% | 0.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 97.6% | n/a | 68.2% | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 90.1% | n/a | 63.0% | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 32.6% | n/a | 22.8% | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 10.4% | n/a | 7.3% | 0.13 ± 1.17 |
| value_based | 0.5 | 0.0% | 2.1% | n/a | 1.4% | 0.14 ± 0.90 |
| value_based | 0.7 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.847 | 2028 | 897 |
| geometric | 0.500 | 1.000 | 2028 | 897 |
| goal_identity | 0.500 | 0.847 | 2028 | 897 |
| predictive | 0.500 | 1.000 | 2028 | 897 |
| successor_cosine | 0.500 | 1.000 | 2028 | 897 |
| value_based | 0.500 | 0.960 | 2028 | 897 |

### conflicting / anchored_mid — scheduled change step (mean) 3.91, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_conflicting_candidate |
|---|---|---|
| flat_rl | 2975 / 3000 | 25 |
| fixed_duration | 2975 / 3000 | 25 |
| goal_reached | 2975 / 3000 | 25 |
| immediate | 2975 / 3000 | 25 |
| value_based | 2975 / 3000 | 25 |
| delib_cost_0 | 2975 / 3000 | 25 |
| delib_cost_2 | 2975 / 3000 | 25 |
| delib_cost_5 | 2975 / 3000 | 25 |
| option_critic | 2975 / 3000 | 25 |
| trio | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.7 | 2975 / 3000 | 25 |
| learned | 2975 / 3000 | 25 |
| learned_watchdog | 2975 / 3000 | 25 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2975, mean diff -0.80, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2975, mean diff 8.26, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 893 of 2975 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 48.1% | 3.9% | n/a | 48.0% | 6.40 ± 3.47 | 1.50 | 3.50 | 5.00 |
| goal_reached | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| immediate | 99.0% | 97.6% | n/a | 98.0% | 0.00 ± 0.00 | 0.97 | 2.87 | 3.84 |
| value_based | 20.6% | 43.0% | n/a | 50.1% | 0.01 ± 0.22 | 7.55 | 3.23 | 10.78 |
| delib_cost_0 | 26.2% | 67.7% | n/a | 67.9% | 0.01 ± 0.18 | 1.82 | 3.10 | 4.92 |
| delib_cost_2 | 17.0% | 42.4% | n/a | 48.4% | 0.02 ± 0.22 | 1.14 | 3.26 | 4.40 |
| delib_cost_5 | 8.0% | 12.8% | n/a | 20.9% | 0.01 ± 0.09 | 0.50 | 3.45 | 3.94 |
| option_critic | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| trio | 22.7% | 39.3% | n/a | 48.8% | 0.21 ± 0.67 | 5.14 | 3.27 | 8.42 |
| mismatch_threshold_cusum_0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.88 | 3.55 |
| mismatch_threshold_cusum_0.5 | 0.0% | 81.0% | n/a | 56.7% | 1.00 ± 0.00 | 0.56 | 2.98 | 3.54 |
| mismatch_threshold_cusum_0.7 | 0.0% | 81.0% | n/a | 56.7% | 1.00 ± 0.00 | 0.56 | 2.98 | 3.54 |
| mismatch_threshold_geometric_0.3 | 0.0% | 28.4% | n/a | 19.9% | 0.00 ± 0.00 | 0.20 | 3.30 | 3.50 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 | 0.01 | 3.47 | 3.48 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.88 | 3.55 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.88 | 3.55 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.88 | 3.55 |
| mismatch_threshold_predictive_0.3 | 0.0% | 56.4% | n/a | 39.5% | 0.00 ± 0.00 | 0.39 | 3.12 | 3.51 |
| mismatch_threshold_predictive_0.5 | 0.0% | 8.3% | n/a | 5.8% | 0.00 ± 0.00 | 0.06 | 3.42 | 3.48 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.6% | n/a | 0.4% | 0.00 ± 0.00 | 0.00 | 3.47 | 3.48 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.88 | 3.55 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 90.2% | n/a | 63.1% | 0.00 ± 0.00 | 0.63 | 2.92 | 3.55 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 32.7% | n/a | 22.9% | 0.00 ± 0.00 | 0.23 | 3.27 | 3.50 |
| mismatch_threshold_value_based_0.3 | 0.0% | 4.3% | n/a | 3.0% | 0.19 ± 1.41 | 0.03 | 3.46 | 3.49 |
| mismatch_threshold_value_based_0.5 | 0.0% | 0.9% | n/a | 0.6% | 0.05 ± 0.22 | 0.01 | 3.47 | 3.48 |
| mismatch_threshold_value_based_0.7 | 0.0% | 0.4% | n/a | 0.3% | 0.00 ± 0.00 | 0.00 | 3.48 | 3.48 |
| learned | 5.8% | 36.8% | n/a | 30.8% | 0.81 ± 2.67 | 0.49 | 3.28 | 3.77 |
| learned_watchdog | 10.3% | 36.8% | n/a | 35.2% | 0.77 ± 2.11 | 0.84 | 3.29 | 4.13 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 2.21 ± 2.19 | n/a | n/a |
| goal_reached | 3.54 ± 17.22 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 1.09 ± 4.73 | n/a | n/a |
| delib_cost_0 | 0.56 ± 1.29 | n/a | n/a |
| delib_cost_2 | 1.10 ± 4.74 | n/a | n/a |
| delib_cost_5 | 2.18 ± 10.16 | n/a | n/a |
| option_critic | 3.54 ± 17.22 | n/a | n/a |
| trio | 1.05 ± 1.48 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 2.56 ± 14.77 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 3.52 ± 17.22 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 3.54 ± 17.22 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 1.71 ± 12.67 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 3.35 ± 17.23 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 3.52 ± 17.22 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.27 ± 4.43 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 2.23 ± 13.42 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 2.80 ± 13.52 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 3.23 ± 15.56 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 3.35 ± 16.14 | n/a | n/a |
| learned | 1.44 ± 2.18 | n/a | n/a |
| learned_watchdog | 1.43 ± 2.02 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 81.0% | n/a | 56.7% | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 81.0% | n/a | 56.7% | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 28.4% | n/a | 19.9% | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a |
| goal_identity | 0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 56.4% | n/a | 39.5% | 0.00 ± 0.00 |
| predictive | 0.5 | 0.0% | 8.3% | n/a | 5.8% | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.6% | n/a | 0.4% | 0.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 90.2% | n/a | 63.1% | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 32.7% | n/a | 22.9% | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 4.3% | n/a | 3.0% | 0.19 ± 1.41 |
| value_based | 0.5 | 0.0% | 0.9% | n/a | 0.6% | 0.05 ± 0.22 |
| value_based | 0.7 | 0.0% | 0.4% | n/a | 0.3% | 0.00 ± 0.00 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.847 | 2032 | 893 |
| geometric | 0.500 | 1.000 | 2032 | 893 |
| goal_identity | 0.500 | 0.847 | 2032 | 893 |
| predictive | 0.500 | 1.000 | 2032 | 893 |
| successor_cosine | 0.500 | 1.000 | 2032 | 893 |
| value_based | 0.500 | 0.944 | 2032 | 893 |

### conflicting / anchored_late — scheduled change step (mean) 5.71, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_conflicting_candidate |
|---|---|---|
| flat_rl | 2975 / 3000 | 25 |
| fixed_duration | 2975 / 3000 | 25 |
| goal_reached | 2975 / 3000 | 25 |
| immediate | 2975 / 3000 | 25 |
| value_based | 2975 / 3000 | 25 |
| delib_cost_0 | 2975 / 3000 | 25 |
| delib_cost_2 | 2975 / 3000 | 25 |
| delib_cost_5 | 2975 / 3000 | 25 |
| option_critic | 2975 / 3000 | 25 |
| trio | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.7 | 2975 / 3000 | 25 |
| learned | 2975 / 3000 | 25 |
| learned_watchdog | 2975 / 3000 | 25 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2975, mean diff 0.51, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2975, mean diff 7.11, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 885 of 2975 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 46.4% | 2.9% | n/a | 47.1% | 5.24 ± 3.10 | 1.50 | 3.50 | 5.00 |
| goal_reached | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| immediate | 97.9% | 97.6% | n/a | 97.7% | 0.00 ± 0.00 | 0.97 | 2.84 | 3.81 |
| value_based | 18.0% | 18.9% | n/a | 37.1% | 0.00 ± 0.10 | 8.64 | 3.39 | 12.03 |
| delib_cost_0 | 21.6% | 49.6% | n/a | 59.8% | 0.00 ± 0.08 | 1.79 | 3.21 | 5.00 |
| delib_cost_2 | 14.3% | 16.7% | n/a | 34.5% | 0.01 ± 0.10 | 1.03 | 3.44 | 4.46 |
| delib_cost_5 | 6.6% | 3.0% | n/a | 14.9% | 0.00 ± 0.00 | 0.46 | 3.51 | 3.97 |
| option_critic | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| trio | 18.8% | 23.7% | n/a | 40.8% | 0.05 ± 0.23 | 6.16 | 3.37 | 9.54 |
| mismatch_threshold_cusum_0.3 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 | 0.68 | 2.84 | 3.52 |
| mismatch_threshold_cusum_0.5 | 0.0% | 41.3% | n/a | 29.0% | 1.00 ± 0.00 | 0.29 | 3.22 | 3.51 |
| mismatch_threshold_cusum_0.7 | 0.0% | 41.3% | n/a | 29.0% | 1.00 ± 0.00 | 0.29 | 3.22 | 3.51 |
| mismatch_threshold_geometric_0.3 | 0.0% | 28.5% | n/a | 20.0% | 0.00 ± 0.00 | 0.20 | 3.29 | 3.49 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 | 0.01 | 3.47 | 3.48 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 | 0.68 | 2.84 | 3.52 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 | 0.68 | 2.84 | 3.52 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 | 0.68 | 2.84 | 3.52 |
| mismatch_threshold_predictive_0.3 | 0.0% | 56.5% | n/a | 39.7% | 0.00 ± 0.00 | 0.39 | 3.10 | 3.50 |
| mismatch_threshold_predictive_0.5 | 0.0% | 8.4% | n/a | 5.9% | 0.00 ± 0.00 | 0.06 | 3.42 | 3.48 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.7% | n/a | 0.5% | 0.00 ± 0.00 | 0.00 | 3.47 | 3.48 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 | 0.68 | 2.84 | 3.52 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 90.1% | n/a | 63.3% | 0.00 ± 0.00 | 0.63 | 2.89 | 3.52 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 32.6% | n/a | 22.9% | 0.00 ± 0.00 | 0.23 | 3.26 | 3.49 |
| mismatch_threshold_value_based_0.3 | 0.0% | 2.1% | n/a | 1.4% | 0.26 ± 1.51 | 0.01 | 3.47 | 3.49 |
| mismatch_threshold_value_based_0.5 | 0.0% | 0.5% | n/a | 0.3% | 0.00 ± 0.00 | 0.00 | 3.48 | 3.48 |
| mismatch_threshold_value_based_0.7 | 0.0% | 0.3% | n/a | 0.2% | 0.00 ± 0.00 | 0.00 | 3.48 | 3.48 |
| learned | 5.4% | 32.4% | n/a | 27.8% | 0.36 ± 2.39 | 0.48 | 3.29 | 3.77 |
| learned_watchdog | 9.9% | 32.4% | n/a | 32.4% | 0.31 ± 1.67 | 0.85 | 3.31 | 4.16 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 1.13 ± 1.28 | n/a | n/a |
| goal_reached | 2.47 ± 17.43 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 0.88 ± 4.49 | n/a | n/a |
| delib_cost_0 | 0.50 ± 0.81 | n/a | n/a |
| delib_cost_2 | 0.93 ± 4.50 | n/a | n/a |
| delib_cost_5 | 1.47 ± 9.97 | n/a | n/a |
| option_critic | 2.47 ± 17.43 | n/a | n/a |
| trio | 0.71 ± 0.82 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 1.80 ± 15.03 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 2.46 ± 17.43 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 2.47 ± 17.43 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 1.18 ± 12.37 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 2.36 ± 17.43 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 2.46 ± 17.43 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.18 ± 4.23 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 1.57 ± 13.77 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 1.82 ± 13.33 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 2.14 ± 15.35 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 2.23 ± 15.90 | n/a | n/a |
| learned | 0.76 ± 1.45 | n/a | n/a |
| learned_watchdog | 0.75 ± 1.20 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 41.3% | n/a | 29.0% | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 41.3% | n/a | 29.0% | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 28.5% | n/a | 20.0% | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a |
| goal_identity | 0.3 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 56.5% | n/a | 39.7% | 0.00 ± 0.00 |
| predictive | 0.5 | 0.0% | 8.4% | n/a | 5.9% | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.7% | n/a | 0.5% | 0.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 97.6% | n/a | 68.6% | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 90.1% | n/a | 63.3% | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 32.6% | n/a | 22.9% | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 2.1% | n/a | 1.4% | 0.26 ± 1.51 |
| value_based | 0.5 | 0.0% | 0.5% | n/a | 0.3% | 0.00 ± 0.00 |
| value_based | 0.7 | 0.0% | 0.3% | n/a | 0.2% | 0.00 ± 0.00 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.849 | 2040 | 885 |
| geometric | 0.500 | 1.000 | 2040 | 885 |
| goal_identity | 0.500 | 0.849 | 2040 | 885 |
| predictive | 0.500 | 1.000 | 2040 | 885 |
| successor_cosine | 0.500 | 1.000 | 2040 | 885 |
| value_based | 0.500 | 0.921 | 2040 | 885 |

### conflicting / anchored_random — scheduled change step (mean) 3.97, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_conflicting_candidate |
|---|---|---|
| flat_rl | 2975 / 3000 | 25 |
| fixed_duration | 2975 / 3000 | 25 |
| goal_reached | 2975 / 3000 | 25 |
| immediate | 2975 / 3000 | 25 |
| value_based | 2975 / 3000 | 25 |
| delib_cost_0 | 2975 / 3000 | 25 |
| delib_cost_2 | 2975 / 3000 | 25 |
| delib_cost_5 | 2975 / 3000 | 25 |
| option_critic | 2975 / 3000 | 25 |
| trio | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_cusum_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_geometric_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_goal_identity_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_predictive_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_successor_cosine_0.7 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.3 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.5 | 2975 / 3000 | 25 |
| mismatch_threshold_value_based_0.7 | 2975 / 3000 | 25 |
| learned | 2975 / 3000 | 25 |
| learned_watchdog | 2975 / 3000 | 25 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2975, mean diff -0.07, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2975, mean diff 9.15, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 892 of 2975 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 47.2% | 3.5% | n/a | 47.5% | 7.29 ± 3.55 | 1.50 | 3.50 | 5.00 |
| goal_reached | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| immediate | 99.4% | 97.6% | n/a | 98.2% | 0.00 ± 0.00 | 0.97 | 2.87 | 3.85 |
| value_based | 19.8% | 41.7% | n/a | 48.8% | 0.01 ± 0.13 | 7.51 | 3.24 | 10.75 |
| delib_cost_0 | 26.6% | 66.3% | n/a | 66.9% | 0.01 ± 0.12 | 1.79 | 3.11 | 4.90 |
| delib_cost_2 | 16.2% | 41.1% | n/a | 47.2% | 0.01 ± 0.13 | 1.11 | 3.27 | 4.39 |
| delib_cost_5 | 7.6% | 14.1% | n/a | 21.6% | 0.01 ± 0.08 | 0.50 | 3.44 | 3.94 |
| option_critic | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| trio | 22.1% | 36.9% | n/a | 47.4% | 0.26 ± 0.80 | 5.27 | 3.29 | 8.56 |
| mismatch_threshold_cusum_0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.87 | 3.55 |
| mismatch_threshold_cusum_0.5 | 0.0% | 73.9% | n/a | 51.8% | 1.00 ± 0.00 | 0.51 | 3.03 | 3.54 |
| mismatch_threshold_cusum_0.7 | 0.0% | 73.9% | n/a | 51.8% | 1.00 ± 0.00 | 0.51 | 3.03 | 3.54 |
| mismatch_threshold_geometric_0.3 | 0.0% | 28.4% | n/a | 19.9% | 0.00 ± 0.00 | 0.20 | 3.29 | 3.49 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 | 0.01 | 3.47 | 3.48 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.48 | 3.48 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.87 | 3.55 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.87 | 3.55 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.87 | 3.55 |
| mismatch_threshold_predictive_0.3 | 0.0% | 56.5% | n/a | 39.5% | 0.00 ± 0.00 | 0.39 | 3.11 | 3.50 |
| mismatch_threshold_predictive_0.5 | 0.0% | 8.3% | n/a | 5.8% | 0.00 ± 0.00 | 0.06 | 3.42 | 3.48 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.6% | n/a | 0.4% | 0.00 ± 0.00 | 0.00 | 3.47 | 3.48 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 | 0.68 | 2.87 | 3.55 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 90.2% | n/a | 63.1% | 0.00 ± 0.00 | 0.63 | 2.92 | 3.55 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 32.6% | n/a | 22.9% | 0.00 ± 0.00 | 0.23 | 3.27 | 3.50 |
| mismatch_threshold_value_based_0.3 | 0.0% | 5.5% | n/a | 3.9% | 0.17 ± 1.49 | 0.04 | 3.45 | 3.49 |
| mismatch_threshold_value_based_0.5 | 0.0% | 1.1% | n/a | 0.7% | 0.09 ± 0.42 | 0.01 | 3.47 | 3.48 |
| mismatch_threshold_value_based_0.7 | 0.0% | 0.5% | n/a | 0.3% | 0.00 ± 0.00 | 0.00 | 3.48 | 3.48 |
| learned | 5.6% | 35.6% | n/a | 30.0% | 0.94 ± 2.82 | 0.49 | 3.28 | 3.77 |
| learned_watchdog | 10.1% | 35.6% | n/a | 34.4% | 0.89 ± 2.27 | 0.86 | 3.29 | 4.15 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 2.20 ± 2.40 | n/a | n/a |
| goal_reached | 3.50 ± 17.23 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 1.00 ± 4.75 | n/a | n/a |
| delib_cost_0 | 0.51 ± 1.24 | n/a | n/a |
| delib_cost_2 | 1.01 ± 4.75 | n/a | n/a |
| delib_cost_5 | 2.04 ± 10.15 | n/a | n/a |
| option_critic | 3.50 ± 17.23 | n/a | n/a |
| trio | 1.01 ± 1.47 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.68 ± 0.47 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 2.53 ± 14.78 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 3.48 ± 17.23 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 3.50 ± 17.23 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 1.69 ± 12.63 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 3.31 ± 17.24 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 3.48 ± 17.23 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.25 ± 4.30 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 2.22 ± 13.46 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 2.71 ± 13.51 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 3.18 ± 15.59 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 3.30 ± 16.14 | n/a | n/a |
| learned | 1.45 ± 2.26 | n/a | n/a |
| learned_watchdog | 1.44 ± 2.10 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 73.9% | n/a | 51.8% | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 73.9% | n/a | 51.8% | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 28.4% | n/a | 19.9% | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 0.8% | n/a | 0.5% | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a |
| goal_identity | 0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 56.5% | n/a | 39.5% | 0.00 ± 0.00 |
| predictive | 0.5 | 0.0% | 8.3% | n/a | 5.8% | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.6% | n/a | 0.4% | 0.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 97.6% | n/a | 68.3% | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 90.2% | n/a | 63.1% | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 32.6% | n/a | 22.9% | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 5.5% | n/a | 3.9% | 0.17 ± 1.49 |
| value_based | 0.5 | 0.0% | 1.1% | n/a | 0.7% | 0.09 ± 0.42 |
| value_based | 0.7 | 0.0% | 0.5% | n/a | 0.3% | 0.00 ± 0.00 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.848 | 2033 | 892 |
| geometric | 0.500 | 1.000 | 2033 | 892 |
| goal_identity | 0.500 | 0.848 | 2033 | 892 |
| predictive | 0.500 | 1.000 | 2033 | 892 |
| successor_cosine | 0.500 | 1.000 | 2033 | 892 |
| value_based | 0.500 | 0.942 | 2033 | 892 |

### conflicting / progress_conditioned, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_conflicting_candidate | not_triggered | planned_item_already_collected |
|---|---|---|---|---|
| flat_rl | 2687 / 3000 | 25 | 15 | 273 |
| fixed_duration | 2683 / 3000 | 25 | 30 | 262 |
| goal_reached | 2677 / 3000 | 25 | 37 | 261 |
| immediate | 2677 / 3000 | 25 | 37 | 261 |
| value_based | 2673 / 3000 | 25 | 36 | 266 |
| delib_cost_0 | 2683 / 3000 | 25 | 24 | 268 |
| delib_cost_2 | 2681 / 3000 | 25 | 26 | 268 |
| delib_cost_5 | 2681 / 3000 | 25 | 27 | 267 |
| option_critic | 2677 / 3000 | 25 | 37 | 261 |
| trio | 2679 / 3000 | 25 | 30 | 266 |
| mismatch_threshold_cusum_0.3 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_cusum_0.5 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_cusum_0.7 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_geometric_0.3 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_geometric_0.5 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_geometric_0.7 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_goal_identity_0.3 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_goal_identity_0.5 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_goal_identity_0.7 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_predictive_0.3 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_predictive_0.5 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_predictive_0.7 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_successor_cosine_0.3 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_successor_cosine_0.5 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_successor_cosine_0.7 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_value_based_0.3 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_value_based_0.5 | 2677 / 3000 | 25 | 37 | 261 |
| mismatch_threshold_value_based_0.7 | 2677 / 3000 | 25 | 37 | 261 |
| learned | 2676 / 3000 | 25 | 37 | 262 |
| learned_watchdog | 2680 / 3000 | 25 | 34 | 261 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2676, mean diff -1.37, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2671, mean diff 9.56, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 408 of 2677 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 52.6% | 5.4% | n/a | 49.0% | 3.37 ± 2.89 | 1.59 | 3.55 | 5.13 |
| goal_reached | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.54 | 3.54 |
| immediate | 100.0% | 100.0% | n/a | 100.0% | 0.00 ± 0.00 | 0.89 | 2.84 | 3.73 |
| value_based | 16.5% | 43.3% | n/a | 54.2% | 0.01 ± 0.10 | 9.21 | 3.24 | 12.45 |
| delib_cost_0 | 17.8% | 66.5% | n/a | 71.9% | 0.01 ± 0.12 | 1.84 | 3.11 | 4.95 |
| delib_cost_2 | 12.7% | 40.7% | n/a | 50.9% | 0.01 ± 0.10 | 1.14 | 3.30 | 4.44 |
| delib_cost_5 | 6.3% | 12.4% | n/a | 21.4% | 0.01 ± 0.19 | 0.50 | 3.50 | 4.00 |
| option_critic | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.54 | 3.54 |
| trio | 17.9% | 43.6% | n/a | 55.3% | 0.12 ± 0.44 | 5.57 | 3.27 | 8.84 |
| mismatch_threshold_cusum_0.3 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 | 0.76 | 2.85 | 3.60 |
| mismatch_threshold_cusum_0.5 | 0.0% | 82.5% | n/a | 69.9% | 1.00 ± 0.00 | 0.62 | 2.97 | 3.59 |
| mismatch_threshold_cusum_0.7 | 0.0% | 82.5% | n/a | 69.9% | 1.00 ± 0.00 | 0.62 | 2.97 | 3.59 |
| mismatch_threshold_geometric_0.3 | 0.0% | 35.5% | n/a | 30.1% | 0.00 ± 0.14 | 0.27 | 3.29 | 3.56 |
| mismatch_threshold_geometric_0.5 | 0.0% | 3.0% | n/a | 2.5% | 0.00 ± 0.00 | 0.02 | 3.52 | 3.54 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.3% | n/a | 0.3% | 0.00 ± 0.00 | 0.00 | 3.54 | 3.54 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 | 0.76 | 2.85 | 3.60 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 | 0.76 | 2.85 | 3.60 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 | 0.76 | 2.85 | 3.60 |
| mismatch_threshold_predictive_0.3 | 0.0% | 62.4% | n/a | 52.9% | 0.00 ± 0.11 | 0.47 | 3.09 | 3.56 |
| mismatch_threshold_predictive_0.5 | 0.0% | 13.9% | n/a | 11.8% | 0.01 ± 0.22 | 0.11 | 3.44 | 3.54 |
| mismatch_threshold_predictive_0.7 | 0.0% | 1.6% | n/a | 1.4% | 0.00 ± 0.00 | 0.01 | 3.53 | 3.54 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 | 0.76 | 2.85 | 3.60 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 93.1% | n/a | 78.9% | 0.00 ± 0.00 | 0.70 | 2.89 | 3.59 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 36.9% | n/a | 31.3% | 0.00 ± 0.14 | 0.28 | 3.28 | 3.56 |
| mismatch_threshold_value_based_0.3 | 0.0% | 4.7% | n/a | 4.0% | 0.16 ± 1.27 | 0.04 | 3.51 | 3.55 |
| mismatch_threshold_value_based_0.5 | 0.0% | 0.2% | n/a | 0.2% | 0.00 ± 0.00 | 0.00 | 3.54 | 3.54 |
| mismatch_threshold_value_based_0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a | 0.00 | 3.54 | 3.54 |
| learned | 5.2% | 46.8% | n/a | 43.7% | 0.38 ± 0.99 | 0.61 | 3.23 | 3.83 |
| learned_watchdog | 10.8% | 46.9% | n/a | 47.7% | 0.38 ± 0.99 | 1.00 | 3.24 | 4.24 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 2.31 ± 1.98 | n/a | n/a |
| goal_reached | 3.02 ± 12.36 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 1.16 ± 4.74 | n/a | n/a |
| delib_cost_0 | 0.63 ± 1.30 | n/a | n/a |
| delib_cost_2 | 1.29 ± 6.24 | n/a | n/a |
| delib_cost_5 | 2.07 ± 6.58 | n/a | n/a |
| option_critic | 3.02 ± 12.36 | n/a | n/a |
| trio | 1.05 ± 1.44 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.76 ± 0.43 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.76 ± 0.43 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 1.87 ± 8.78 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 2.93 ± 12.37 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 3.01 ± 12.36 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 1.14 ± 6.63 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 2.52 ± 10.92 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 2.97 ± 12.36 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.17 ± 0.88 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 1.93 ± 10.77 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 2.50 ± 9.12 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 2.86 ± 10.98 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 3.02 ± 12.36 | n/a | n/a |
| learned | 1.26 ± 1.72 | n/a | n/a |
| learned_watchdog | 1.26 ± 1.72 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 82.5% | n/a | 69.9% | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 82.5% | n/a | 69.9% | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 35.5% | n/a | 30.1% | 0.00 ± 0.14 |
| geometric | 0.5 | 0.0% | 3.0% | n/a | 2.5% | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.3% | n/a | 0.3% | 0.00 ± 0.00 |
| goal_identity | 0.3 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 62.4% | n/a | 52.9% | 0.00 ± 0.11 |
| predictive | 0.5 | 0.0% | 13.9% | n/a | 11.8% | 0.01 ± 0.22 |
| predictive | 0.7 | 0.0% | 1.6% | n/a | 1.4% | 0.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 100.0% | n/a | 84.8% | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 93.1% | n/a | 78.9% | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 36.9% | n/a | 31.3% | 0.00 ± 0.14 |
| value_based | 0.3 | 0.0% | 4.7% | n/a | 4.0% | 0.16 ± 1.27 |
| value_based | 0.5 | 0.0% | 0.2% | n/a | 0.2% | 0.00 ± 0.00 |
| value_based | 0.7 | 0.0% | 0.0% | n/a | 0.0% | n/a |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.924 | 2269 | 408 |
| geometric | 0.500 | 1.000 | 2269 | 408 |
| goal_identity | 0.500 | 0.924 | 2269 | 408 |
| predictive | 0.500 | 1.000 | 2269 | 408 |
| successor_cosine | 0.500 | 1.000 | 2269 | 408 |
| value_based | 0.500 | 0.974 | 2269 | 408 |

### compatible / anchored_early — scheduled change step (mean) 4.41, anchor distance d0 (mean) 16.16, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_compatible_candidate |
|---|---|---|
| flat_rl | 2210 / 3000 | 790 |
| fixed_duration | 2210 / 3000 | 790 |
| goal_reached | 2210 / 3000 | 790 |
| immediate | 2210 / 3000 | 790 |
| value_based | 2210 / 3000 | 790 |
| delib_cost_0 | 2210 / 3000 | 790 |
| delib_cost_2 | 2210 / 3000 | 790 |
| delib_cost_5 | 2210 / 3000 | 790 |
| option_critic | 2210 / 3000 | 790 |
| trio | 2210 / 3000 | 790 |
| mismatch_threshold_cusum_0.3 | 2210 / 3000 | 790 |
| mismatch_threshold_cusum_0.5 | 2210 / 3000 | 790 |
| mismatch_threshold_cusum_0.7 | 2210 / 3000 | 790 |
| mismatch_threshold_geometric_0.3 | 2210 / 3000 | 790 |
| mismatch_threshold_geometric_0.5 | 2210 / 3000 | 790 |
| mismatch_threshold_geometric_0.7 | 2210 / 3000 | 790 |
| mismatch_threshold_goal_identity_0.3 | 2210 / 3000 | 790 |
| mismatch_threshold_goal_identity_0.5 | 2210 / 3000 | 790 |
| mismatch_threshold_goal_identity_0.7 | 2210 / 3000 | 790 |
| mismatch_threshold_predictive_0.3 | 2210 / 3000 | 790 |
| mismatch_threshold_predictive_0.5 | 2210 / 3000 | 790 |
| mismatch_threshold_predictive_0.7 | 2210 / 3000 | 790 |
| mismatch_threshold_successor_cosine_0.3 | 2210 / 3000 | 790 |
| mismatch_threshold_successor_cosine_0.5 | 2210 / 3000 | 790 |
| mismatch_threshold_successor_cosine_0.7 | 2210 / 3000 | 790 |
| mismatch_threshold_value_based_0.3 | 2210 / 3000 | 790 |
| mismatch_threshold_value_based_0.5 | 2210 / 3000 | 790 |
| mismatch_threshold_value_based_0.7 | 2210 / 3000 | 790 |
| learned | 2210 / 3000 | 790 |
| learned_watchdog | 2210 / 3000 | 790 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2210, mean diff 0.03, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2210, mean diff 4.26, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 195 of 2210 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 29.3% | 52.8% | 32.4% | n/a | 11.67 ± 1.67 | 0.67 | 2.98 | 3.65 |
| goal_reached | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.00 | 3.00 |
| immediate | 90.5% | 100.0% | 91.3% | n/a | 0.00 ± 0.00 | 0.67 | 2.94 | 3.61 |
| value_based | 24.3% | 95.4% | 29.2% | n/a | 0.00 ± 0.00 | 3.12 | 2.95 | 6.07 |
| delib_cost_0 | 34.6% | 98.6% | 38.8% | n/a | 0.00 ± 0.00 | 1.05 | 2.96 | 4.01 |
| delib_cost_2 | 22.6% | 95.5% | 27.7% | n/a | 0.05 ± 0.58 | 0.63 | 2.97 | 3.60 |
| delib_cost_5 | 10.6% | 85.8% | 16.7% | n/a | 0.09 ± 0.73 | 0.31 | 2.97 | 3.28 |
| option_critic | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.00 | 3.00 |
| trio | 24.0% | 98.8% | 29.7% | n/a | 0.19 ± 0.64 | 1.55 | 2.96 | 4.51 |
| mismatch_threshold_cusum_0.3 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_cusum_0.5 | 0.0% | 100.0% | 8.8% | n/a | 1.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_cusum_0.7 | 0.0% | 100.0% | 8.8% | n/a | 1.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_geometric_0.3 | 0.0% | 8.7% | 0.8% | n/a | 0.00 ± 0.00 | 0.01 | 2.99 | 3.00 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.00 | 3.00 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.00 | 3.00 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_predictive_0.3 | 0.0% | 24.1% | 2.1% | n/a | 0.09 ± 0.58 | 0.02 | 2.98 | 3.00 |
| mismatch_threshold_predictive_0.5 | 0.0% | 1.0% | 0.1% | n/a | 0.00 ± 0.00 | 0.00 | 3.00 | 3.00 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.00 | 3.00 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 | 0.07 | 2.94 | 3.01 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 84.1% | 7.4% | n/a | 0.00 ± 0.00 | 0.05 | 2.95 | 3.01 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 31.8% | 2.8% | n/a | 0.00 ± 0.00 | 0.02 | 2.98 | 3.00 |
| mismatch_threshold_value_based_0.3 | 0.0% | 70.8% | 6.2% | n/a | 0.04 ± 0.42 | 0.05 | 2.96 | 3.01 |
| mismatch_threshold_value_based_0.5 | 0.0% | 39.0% | 3.4% | n/a | 0.00 ± 0.00 | 0.03 | 2.98 | 3.01 |
| mismatch_threshold_value_based_0.7 | 0.0% | 13.3% | 1.2% | n/a | 0.23 ± 1.15 | 0.01 | 2.99 | 3.00 |
| learned | 4.0% | 86.2% | 11.3% | n/a | 2.52 ± 4.51 | 0.13 | 2.96 | 3.09 |
| learned_watchdog | 6.1% | 86.2% | 13.2% | n/a | 2.47 ± 4.18 | 0.27 | 2.96 | 3.23 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 0.70 ± 2.71 | n/a | n/a |
| goal_reached | 1.40 ± 12.24 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 0.03 ± 0.54 | n/a | n/a |
| delib_cost_0 | 0.01 ± 0.31 | n/a | n/a |
| delib_cost_2 | 0.03 ± 0.56 | n/a | n/a |
| delib_cost_5 | 0.10 ± 1.09 | n/a | n/a |
| option_critic | 1.40 ± 12.24 | n/a | n/a |
| trio | 0.02 ± 0.35 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.07 ± 0.25 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.07 ± 0.25 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 1.32 ± 12.20 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 1.40 ± 12.24 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 1.40 ± 12.24 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 1.18 ± 12.13 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 1.39 ± 12.24 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 1.40 ± 12.24 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.14 ± 1.47 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 0.97 ± 10.37 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 0.22 ± 1.69 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 0.55 ± 5.09 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 0.93 ± 8.29 | n/a | n/a |
| learned | 0.23 ± 1.54 | n/a | n/a |
| learned_watchdog | 0.23 ± 1.49 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 100.0% | 8.8% | n/a | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 100.0% | 8.8% | n/a | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 8.7% | 0.8% | n/a | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 0.0% | 0.0% | n/a | n/a |
| geometric | 0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a |
| goal_identity | 0.3 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 24.1% | 2.1% | n/a | 0.09 ± 0.58 |
| predictive | 0.5 | 0.0% | 1.0% | 0.1% | n/a | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a |
| successor_cosine | 0.3 | 0.0% | 100.0% | 8.8% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 84.1% | 7.4% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 31.8% | 2.8% | n/a | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 70.8% | 6.2% | n/a | 0.04 ± 0.42 |
| value_based | 0.5 | 0.0% | 39.0% | 3.4% | n/a | 0.00 ± 0.00 |
| value_based | 0.7 | 0.0% | 13.3% | 1.2% | n/a | 0.23 ± 1.15 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.544 | 195 | 2015 |
| geometric | 0.500 | 1.000 | 195 | 2015 |
| goal_identity | 0.500 | 0.544 | 195 | 2015 |
| predictive | 0.500 | 1.000 | 195 | 2015 |
| successor_cosine | 0.500 | 0.998 | 195 | 2015 |
| value_based | 0.500 | 0.998 | 195 | 2015 |

### compatible / anchored_mid — scheduled change step (mean) 8.33, anchor distance d0 (mean) 16.16, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_compatible_candidate | not_triggered | planned_item_already_collected |
|---|---|---|---|---|
| flat_rl | 2204 / 3000 | 786 | 8 | 2 |
| fixed_duration | 2207 / 3000 | 787 | 5 | 1 |
| goal_reached | 2207 / 3000 | 787 | 5 | 1 |
| immediate | 2207 / 3000 | 787 | 5 | 1 |
| value_based | 2206 / 3000 | 786 | 7 | 1 |
| delib_cost_0 | 2207 / 3000 | 786 | 7 | 0 |
| delib_cost_2 | 2206 / 3000 | 786 | 7 | 1 |
| delib_cost_5 | 2206 / 3000 | 786 | 7 | 1 |
| option_critic | 2207 / 3000 | 787 | 5 | 1 |
| trio | 2206 / 3000 | 786 | 7 | 1 |
| mismatch_threshold_cusum_0.3 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_cusum_0.5 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_cusum_0.7 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_geometric_0.3 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_geometric_0.5 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_geometric_0.7 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_goal_identity_0.3 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_goal_identity_0.5 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_goal_identity_0.7 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_predictive_0.3 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_predictive_0.5 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_predictive_0.7 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_successor_cosine_0.3 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_successor_cosine_0.5 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_successor_cosine_0.7 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_value_based_0.3 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_value_based_0.5 | 2207 / 3000 | 787 | 5 | 1 |
| mismatch_threshold_value_based_0.7 | 2207 / 3000 | 787 | 5 | 1 |
| learned | 2207 / 3000 | 787 | 5 | 1 |
| learned_watchdog | 2207 / 3000 | 787 | 5 | 1 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2207, mean diff -0.86, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2203, mean diff 4.37, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 473 of 2207 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 31.8% | 44.8% | 37.1% | n/a | 9.61 ± 3.01 | 0.73 | 3.03 | 3.76 |
| goal_reached | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.08 | 3.08 |
| immediate | 89.4% | 99.6% | 91.6% | n/a | 0.00 ± 0.00 | 0.67 | 2.95 | 3.62 |
| value_based | 17.6% | 90.2% | 31.6% | n/a | 0.00 ± 0.00 | 2.89 | 2.96 | 5.86 |
| delib_cost_0 | 24.8% | 93.2% | 37.8% | n/a | 0.00 ± 0.00 | 1.11 | 2.98 | 4.09 |
| delib_cost_2 | 15.5% | 89.4% | 29.8% | n/a | 0.01 ± 0.15 | 0.71 | 2.98 | 3.69 |
| delib_cost_5 | 7.6% | 75.8% | 22.0% | n/a | 0.12 ± 0.94 | 0.38 | 3.00 | 3.38 |
| option_critic | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.08 | 3.08 |
| trio | 18.2% | 94.0% | 33.2% | n/a | 0.23 ± 0.87 | 1.50 | 2.97 | 4.47 |
| mismatch_threshold_cusum_0.3 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_cusum_0.5 | 0.0% | 98.9% | 21.2% | n/a | 1.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_cusum_0.7 | 0.0% | 98.9% | 21.2% | n/a | 1.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_geometric_0.3 | 0.0% | 14.0% | 3.0% | n/a | 0.30 ± 2.01 | 0.02 | 3.06 | 3.08 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.6% | 0.1% | n/a | 5.33 ± 7.54 | 0.00 | 3.08 | 3.08 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.2% | 0.0% | n/a | 16.00 ± 0.00 | 0.00 | 3.08 | 3.08 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_predictive_0.3 | 0.0% | 30.7% | 6.6% | n/a | 0.14 ± 1.36 | 0.05 | 3.03 | 3.08 |
| mismatch_threshold_predictive_0.5 | 0.0% | 2.5% | 0.5% | n/a | 1.33 ± 4.42 | 0.00 | 3.07 | 3.08 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.2% | 0.0% | n/a | 16.00 ± 0.00 | 0.00 | 3.08 | 3.08 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 | 0.16 | 2.94 | 3.10 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 86.5% | 18.5% | n/a | 0.01 ± 0.25 | 0.14 | 2.96 | 3.10 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 31.7% | 6.9% | n/a | 0.00 ± 0.00 | 0.05 | 3.03 | 3.09 |
| mismatch_threshold_value_based_0.3 | 0.0% | 58.6% | 12.6% | n/a | 0.03 ± 0.44 | 0.09 | 3.00 | 3.09 |
| mismatch_threshold_value_based_0.5 | 0.0% | 27.9% | 6.0% | n/a | 0.05 ± 0.44 | 0.04 | 3.05 | 3.09 |
| mismatch_threshold_value_based_0.7 | 0.0% | 10.4% | 2.2% | n/a | 0.10 ± 0.42 | 0.02 | 3.07 | 3.08 |
| learned | 4.2% | 90.5% | 22.7% | n/a | 1.36 ± 2.97 | 0.22 | 2.96 | 3.18 |
| learned_watchdog | 6.5% | 90.5% | 24.6% | n/a | 1.33 ± 2.79 | 0.37 | 2.96 | 3.33 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 1.40 ± 3.46 | n/a | n/a |
| goal_reached | 2.86 ± 17.34 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 0.11 ± 1.01 | n/a | n/a |
| delib_cost_0 | 0.06 ± 0.78 | n/a | n/a |
| delib_cost_2 | 0.12 ± 1.09 | n/a | n/a |
| delib_cost_5 | 0.33 ± 1.78 | n/a | n/a |
| option_critic | 2.86 ± 17.34 | n/a | n/a |
| trio | 0.09 ± 0.78 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.16 ± 0.36 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.16 ± 0.36 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 2.62 ± 17.29 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 2.86 ± 17.34 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 2.86 ± 17.34 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 2.27 ± 16.68 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 2.81 ± 17.33 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 2.86 ± 17.34 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.30 ± 4.71 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 1.93 ± 14.26 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 0.68 ± 5.03 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 1.42 ± 9.32 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 2.30 ± 14.95 | n/a | n/a |
| learned | 0.30 ± 1.54 | n/a | n/a |
| learned_watchdog | 0.30 ± 1.49 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 98.9% | 21.2% | n/a | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 98.9% | 21.2% | n/a | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 14.0% | 3.0% | n/a | 0.30 ± 2.01 |
| geometric | 0.5 | 0.0% | 0.6% | 0.1% | n/a | 5.33 ± 7.54 |
| geometric | 0.7 | 0.0% | 0.2% | 0.0% | n/a | 16.00 ± 0.00 |
| goal_identity | 0.3 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 30.7% | 6.6% | n/a | 0.14 ± 1.36 |
| predictive | 0.5 | 0.0% | 2.5% | 0.5% | n/a | 1.33 ± 4.42 |
| predictive | 0.7 | 0.0% | 0.2% | 0.0% | n/a | 16.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 99.6% | 21.3% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 86.5% | 18.5% | n/a | 0.01 ± 0.25 |
| successor_cosine | 0.7 | 0.0% | 31.7% | 6.9% | n/a | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 58.6% | 12.6% | n/a | 0.03 ± 0.44 |
| value_based | 0.5 | 0.0% | 27.9% | 6.0% | n/a | 0.05 ± 0.44 |
| value_based | 0.7 | 0.0% | 10.4% | 2.2% | n/a | 0.10 ± 0.42 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.607 | 471 | 1734 |
| geometric | 0.500 | 1.000 | 471 | 1734 |
| goal_identity | 0.500 | 0.607 | 471 | 1734 |
| predictive | 0.500 | 1.000 | 471 | 1734 |
| successor_cosine | 0.500 | 1.000 | 471 | 1734 |
| value_based | 0.500 | 0.989 | 471 | 1734 |

### compatible / anchored_late — scheduled change step (mean) 12.50, anchor distance d0 (mean) 16.16, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_compatible_candidate | not_triggered | planned_item_already_collected |
|---|---|---|---|---|
| flat_rl | 2172 / 3000 | 771 | 43 | 14 |
| fixed_duration | 2188 / 3000 | 780 | 25 | 7 |
| goal_reached | 2188 / 3000 | 780 | 25 | 7 |
| immediate | 2188 / 3000 | 780 | 25 | 7 |
| value_based | 2184 / 3000 | 778 | 30 | 8 |
| delib_cost_0 | 2183 / 3000 | 778 | 31 | 8 |
| delib_cost_2 | 2184 / 3000 | 778 | 30 | 8 |
| delib_cost_5 | 2185 / 3000 | 778 | 29 | 8 |
| option_critic | 2188 / 3000 | 780 | 25 | 7 |
| trio | 2185 / 3000 | 778 | 29 | 8 |
| mismatch_threshold_cusum_0.3 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_cusum_0.5 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_cusum_0.7 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_geometric_0.3 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_geometric_0.5 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_geometric_0.7 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_goal_identity_0.3 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_goal_identity_0.5 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_goal_identity_0.7 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_predictive_0.3 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_predictive_0.5 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_predictive_0.7 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_successor_cosine_0.3 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_successor_cosine_0.5 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_successor_cosine_0.7 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_value_based_0.3 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_value_based_0.5 | 2188 / 3000 | 780 | 25 | 7 |
| mismatch_threshold_value_based_0.7 | 2188 / 3000 | 780 | 25 | 7 |
| learned | 2188 / 3000 | 780 | 25 | 7 |
| learned_watchdog | 2188 / 3000 | 780 | 25 | 7 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2188, mean diff -2.52, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2169, mean diff 4.14, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 965 of 2188 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 34.9% | 33.5% | 40.4% | n/a | 7.82 ± 4.21 | 0.81 | 3.16 | 3.97 |
| goal_reached | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.23 | 3.23 |
| immediate | 84.4% | 99.3% | 91.0% | n/a | 0.00 ± 0.00 | 0.66 | 2.94 | 3.61 |
| value_based | 14.1% | 80.6% | 43.1% | n/a | 0.00 ± 0.07 | 2.95 | 3.01 | 5.96 |
| delib_cost_0 | 18.4% | 85.9% | 47.5% | n/a | 0.00 ± 0.00 | 1.22 | 3.00 | 4.23 |
| delib_cost_2 | 12.4% | 77.0% | 41.0% | n/a | 0.01 ± 0.20 | 0.81 | 3.03 | 3.84 |
| delib_cost_5 | 5.9% | 57.2% | 29.7% | n/a | 0.09 ± 0.71 | 0.45 | 3.09 | 3.54 |
| option_critic | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.23 | 3.23 |
| trio | 15.0% | 85.9% | 46.4% | n/a | 0.29 ± 1.00 | 1.56 | 3.00 | 4.56 |
| mismatch_threshold_cusum_0.3 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 | 0.32 | 2.94 | 3.26 |
| mismatch_threshold_cusum_0.5 | 0.0% | 98.1% | 43.3% | n/a | 1.00 ± 0.00 | 0.32 | 2.95 | 3.26 |
| mismatch_threshold_cusum_0.7 | 0.0% | 98.1% | 43.3% | n/a | 1.00 ± 0.00 | 0.32 | 2.95 | 3.26 |
| mismatch_threshold_geometric_0.3 | 0.0% | 18.1% | 8.0% | n/a | 0.10 ± 0.94 | 0.06 | 3.17 | 3.23 |
| mismatch_threshold_geometric_0.5 | 0.0% | 2.4% | 1.1% | n/a | 0.74 ± 2.51 | 0.01 | 3.22 | 3.23 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.3% | 0.1% | n/a | 3.67 ± 5.19 | 0.00 | 3.23 | 3.23 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 | 0.32 | 2.94 | 3.26 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 | 0.32 | 2.94 | 3.26 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 | 0.32 | 2.94 | 3.26 |
| mismatch_threshold_predictive_0.3 | 0.0% | 36.6% | 16.1% | n/a | 0.05 ± 0.67 | 0.12 | 3.12 | 3.24 |
| mismatch_threshold_predictive_0.5 | 0.0% | 5.1% | 2.2% | n/a | 0.35 ± 1.76 | 0.02 | 3.22 | 3.23 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.6% | 0.3% | n/a | 1.83 ± 4.10 | 0.00 | 3.23 | 3.23 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 | 0.32 | 2.94 | 3.26 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 88.6% | 39.1% | n/a | 0.00 ± 0.00 | 0.29 | 2.97 | 3.26 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 36.6% | 16.3% | n/a | 0.00 ± 0.00 | 0.12 | 3.12 | 3.24 |
| mismatch_threshold_value_based_0.3 | 0.0% | 41.3% | 18.2% | n/a | 0.01 ± 0.12 | 0.13 | 3.12 | 3.25 |
| mismatch_threshold_value_based_0.5 | 0.0% | 16.1% | 7.1% | n/a | 0.07 ± 0.80 | 0.05 | 3.19 | 3.25 |
| mismatch_threshold_value_based_0.7 | 0.0% | 5.2% | 2.3% | n/a | 0.10 ± 0.57 | 0.02 | 3.22 | 3.24 |
| learned | 4.1% | 89.5% | 41.9% | n/a | 0.74 ± 2.42 | 0.38 | 2.98 | 3.36 |
| learned_watchdog | 7.3% | 89.5% | 43.8% | n/a | 0.73 ± 2.29 | 0.53 | 2.98 | 3.51 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 2.33 ± 3.94 | n/a | n/a |
| goal_reached | 4.38 ± 19.95 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 0.36 ± 1.74 | n/a | n/a |
| delib_cost_0 | 0.25 ± 1.44 | n/a | n/a |
| delib_cost_2 | 0.43 ± 1.89 | n/a | n/a |
| delib_cost_5 | 0.88 ± 2.61 | n/a | n/a |
| option_critic | 4.38 ± 19.95 | n/a | n/a |
| trio | 0.31 ± 1.45 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.32 ± 0.47 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.32 ± 0.47 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 3.65 ± 18.55 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 4.24 ± 19.50 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 4.37 ± 19.95 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 2.99 ± 17.51 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 4.08 ± 19.03 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 4.35 ± 19.95 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.47 ± 6.42 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 2.74 ± 15.87 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 1.38 ± 5.34 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 2.40 ± 9.39 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 3.56 ± 16.48 | n/a | n/a |
| learned | 0.39 ± 1.72 | n/a | n/a |
| learned_watchdog | 0.38 ± 1.67 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 98.1% | 43.3% | n/a | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 98.1% | 43.3% | n/a | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 18.1% | 8.0% | n/a | 0.10 ± 0.94 |
| geometric | 0.5 | 0.0% | 2.4% | 1.1% | n/a | 0.74 ± 2.51 |
| geometric | 0.7 | 0.0% | 0.3% | 0.1% | n/a | 3.67 ± 5.19 |
| goal_identity | 0.3 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 36.6% | 16.1% | n/a | 0.05 ± 0.67 |
| predictive | 0.5 | 0.0% | 5.1% | 2.2% | n/a | 0.35 ± 1.76 |
| predictive | 0.7 | 0.0% | 0.6% | 0.3% | n/a | 1.83 ± 4.10 |
| successor_cosine | 0.3 | 0.0% | 99.3% | 43.8% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 88.6% | 39.1% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 36.6% | 16.3% | n/a | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 41.3% | 18.2% | n/a | 0.01 ± 0.12 |
| value_based | 0.5 | 0.0% | 16.1% | 7.1% | n/a | 0.07 ± 0.80 |
| value_based | 0.7 | 0.0% | 5.2% | 2.3% | n/a | 0.10 ± 0.57 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.720 | 958 | 1223 |
| geometric | 0.500 | 1.000 | 958 | 1223 |
| goal_identity | 0.500 | 0.720 | 958 | 1223 |
| predictive | 0.500 | 1.000 | 958 | 1223 |
| successor_cosine | 0.500 | 1.000 | 958 | 1223 |
| value_based | 0.500 | 0.983 | 958 | 1223 |

### compatible / anchored_random — scheduled change step (mean) 8.48, anchor distance d0 (mean) 16.16, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_compatible_candidate | not_triggered | planned_item_already_collected |
|---|---|---|---|---|
| flat_rl | 2194 / 3000 | 782 | 19 | 5 |
| fixed_duration | 2201 / 3000 | 785 | 12 | 2 |
| goal_reached | 2201 / 3000 | 785 | 12 | 2 |
| immediate | 2201 / 3000 | 785 | 12 | 2 |
| value_based | 2199 / 3000 | 783 | 15 | 3 |
| delib_cost_0 | 2199 / 3000 | 783 | 15 | 3 |
| delib_cost_2 | 2199 / 3000 | 783 | 15 | 3 |
| delib_cost_5 | 2199 / 3000 | 783 | 15 | 3 |
| option_critic | 2201 / 3000 | 785 | 12 | 2 |
| trio | 2199 / 3000 | 783 | 15 | 3 |
| mismatch_threshold_cusum_0.3 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_cusum_0.5 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_cusum_0.7 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_geometric_0.3 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_geometric_0.5 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_geometric_0.7 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_goal_identity_0.3 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_goal_identity_0.5 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_goal_identity_0.7 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_predictive_0.3 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_predictive_0.5 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_predictive_0.7 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_successor_cosine_0.3 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_successor_cosine_0.5 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_successor_cosine_0.7 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_value_based_0.3 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_value_based_0.5 | 2201 / 3000 | 785 | 12 | 2 |
| mismatch_threshold_value_based_0.7 | 2201 / 3000 | 785 | 12 | 2 |
| learned | 2201 / 3000 | 785 | 12 | 2 |
| learned_watchdog | 2201 / 3000 | 785 | 12 | 2 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2201, mean diff -0.92, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2194, mean diff 3.87, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 516 of 2201 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 31.6% | 40.9% | 36.9% | n/a | 9.54 ± 3.48 | 0.72 | 3.05 | 3.77 |
| goal_reached | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.10 | 3.10 |
| immediate | 88.8% | 99.4% | 91.3% | n/a | 0.00 ± 0.00 | 0.67 | 2.95 | 3.62 |
| value_based | 18.6% | 87.1% | 33.7% | n/a | 0.01 ± 0.15 | 2.91 | 2.97 | 5.88 |
| delib_cost_0 | 24.8% | 90.2% | 39.0% | n/a | 0.00 ± 0.00 | 1.11 | 2.98 | 4.09 |
| delib_cost_2 | 16.7% | 84.4% | 31.8% | n/a | 0.02 ± 0.33 | 0.71 | 2.99 | 3.70 |
| delib_cost_5 | 7.7% | 71.8% | 22.9% | n/a | 0.12 ± 0.96 | 0.38 | 3.01 | 3.38 |
| option_critic | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 3.10 | 3.10 |
| trio | 18.7% | 91.2% | 35.0% | n/a | 0.27 ± 1.06 | 1.51 | 2.97 | 4.48 |
| mismatch_threshold_cusum_0.3 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 | 0.17 | 2.94 | 3.12 |
| mismatch_threshold_cusum_0.5 | 0.0% | 98.8% | 23.2% | n/a | 1.00 ± 0.00 | 0.17 | 2.95 | 3.12 |
| mismatch_threshold_cusum_0.7 | 0.0% | 98.8% | 23.2% | n/a | 1.00 ± 0.00 | 0.17 | 2.95 | 3.12 |
| mismatch_threshold_geometric_0.3 | 0.0% | 16.1% | 3.8% | n/a | 0.00 ± 0.00 | 0.03 | 3.07 | 3.10 |
| mismatch_threshold_geometric_0.5 | 0.0% | 1.6% | 0.4% | n/a | 0.00 ± 0.00 | 0.00 | 3.09 | 3.10 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.2% | 0.0% | n/a | 0.00 ± 0.00 | 0.00 | 3.10 | 3.10 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 | 0.17 | 2.94 | 3.12 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 | 0.17 | 2.94 | 3.12 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 | 0.17 | 2.94 | 3.12 |
| mismatch_threshold_predictive_0.3 | 0.0% | 32.9% | 7.7% | n/a | 0.00 ± 0.00 | 0.06 | 3.04 | 3.10 |
| mismatch_threshold_predictive_0.5 | 0.0% | 3.5% | 0.8% | n/a | 0.00 ± 0.00 | 0.01 | 3.09 | 3.10 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.4% | 0.1% | n/a | 0.00 ± 0.00 | 0.00 | 3.10 | 3.10 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 | 0.17 | 2.94 | 3.12 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 88.0% | 20.6% | n/a | 0.02 ± 0.33 | 0.15 | 2.96 | 3.11 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 34.7% | 8.2% | n/a | 0.00 ± 0.00 | 0.06 | 3.04 | 3.10 |
| mismatch_threshold_value_based_0.3 | 0.0% | 54.5% | 12.8% | n/a | 0.02 ± 0.30 | 0.09 | 3.02 | 3.11 |
| mismatch_threshold_value_based_0.5 | 0.0% | 24.8% | 5.8% | n/a | 0.02 ± 0.18 | 0.04 | 3.07 | 3.11 |
| mismatch_threshold_value_based_0.7 | 0.0% | 7.4% | 1.7% | n/a | 0.03 ± 0.16 | 0.01 | 3.09 | 3.10 |
| learned | 4.2% | 90.3% | 24.4% | n/a | 1.16 ± 2.96 | 0.24 | 2.96 | 3.20 |
| learned_watchdog | 6.4% | 90.3% | 26.1% | n/a | 1.14 ± 2.76 | 0.38 | 2.97 | 3.35 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 1.47 ± 3.50 | n/a | n/a |
| goal_reached | 2.68 ± 15.66 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 0.15 ± 1.19 | n/a | n/a |
| delib_cost_0 | 0.11 ± 1.06 | n/a | n/a |
| delib_cost_2 | 0.18 ± 1.31 | n/a | n/a |
| delib_cost_5 | 0.36 ± 1.82 | n/a | n/a |
| option_critic | 2.68 ± 15.66 | n/a | n/a |
| trio | 0.13 ± 1.01 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.17 ± 0.38 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.17 ± 0.38 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 2.40 ± 15.60 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 2.65 ± 15.65 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 2.68 ± 15.65 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 2.02 ± 14.89 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 2.62 ± 15.65 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 2.67 ± 15.65 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.20 ± 1.52 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 1.74 ± 12.84 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 0.72 ± 5.00 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 1.33 ± 7.02 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 2.09 ± 12.16 | n/a | n/a |
| learned | 0.30 ± 1.61 | n/a | n/a |
| learned_watchdog | 0.30 ± 1.56 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 98.8% | 23.2% | n/a | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 98.8% | 23.2% | n/a | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 16.1% | 3.8% | n/a | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 1.6% | 0.4% | n/a | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.2% | 0.0% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.3 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 32.9% | 7.7% | n/a | 0.00 ± 0.00 |
| predictive | 0.5 | 0.0% | 3.5% | 0.8% | n/a | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.4% | 0.1% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.3 | 0.0% | 99.4% | 23.3% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 88.0% | 20.6% | n/a | 0.02 ± 0.33 |
| successor_cosine | 0.7 | 0.0% | 34.7% | 8.2% | n/a | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 54.5% | 12.8% | n/a | 0.02 ± 0.30 |
| value_based | 0.5 | 0.0% | 24.8% | 5.8% | n/a | 0.02 ± 0.18 |
| value_based | 0.7 | 0.0% | 7.4% | 1.7% | n/a | 0.03 ± 0.16 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.617 | 513 | 1685 |
| geometric | 0.500 | 1.000 | 513 | 1685 |
| goal_identity | 0.500 | 0.617 | 513 | 1685 |
| predictive | 0.500 | 1.000 | 513 | 1685 |
| successor_cosine | 0.500 | 1.000 | 513 | 1685 |
| value_based | 0.500 | 0.987 | 513 | 1685 |

### compatible / progress_conditioned, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | no_compatible_candidate | not_triggered | planned_item_already_collected |
|---|---|---|---|---|
| flat_rl | 2103 / 3000 | 789 | 15 | 93 |
| fixed_duration | 2003 / 3000 | 782 | 30 | 185 |
| goal_reached | 2022 / 3000 | 780 | 37 | 161 |
| immediate | 2022 / 3000 | 780 | 37 | 161 |
| value_based | 2012 / 3000 | 785 | 36 | 167 |
| delib_cost_0 | 2040 / 3000 | 785 | 24 | 151 |
| delib_cost_2 | 2033 / 3000 | 786 | 26 | 155 |
| delib_cost_5 | 2028 / 3000 | 786 | 27 | 159 |
| option_critic | 2022 / 3000 | 780 | 37 | 161 |
| trio | 2011 / 3000 | 785 | 30 | 174 |
| mismatch_threshold_cusum_0.3 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_cusum_0.5 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_cusum_0.7 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_geometric_0.3 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_geometric_0.5 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_geometric_0.7 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_goal_identity_0.3 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_goal_identity_0.5 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_goal_identity_0.7 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_predictive_0.3 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_predictive_0.5 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_predictive_0.7 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_successor_cosine_0.3 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_successor_cosine_0.5 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_successor_cosine_0.7 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_value_based_0.3 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_value_based_0.5 | 2022 / 3000 | 780 | 37 | 161 |
| mismatch_threshold_value_based_0.7 | 2022 / 3000 | 780 | 37 | 161 |
| learned | 2020 / 3000 | 780 | 37 | 163 |
| learned_watchdog | 2020 / 3000 | 781 | 34 | 165 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2000, mean diff 0.36, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=1970, mean diff 2.57, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 127 of 2022 'compatible' events removed the pursued item; 0 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 26.8% | 41.4% | 28.2% | n/a | 10.28 ± 4.49 | 0.69 | 2.97 | 3.66 |
| goal_reached | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 2.98 | 2.98 |
| immediate | 100.0% | 100.0% | 100.0% | n/a | 0.00 ± 0.00 | 0.67 | 2.93 | 3.60 |
| value_based | 15.5% | 88.0% | 18.9% | n/a | 0.00 ± 0.00 | 3.02 | 2.94 | 5.96 |
| delib_cost_0 | 25.0% | 91.4% | 28.1% | n/a | 0.00 ± 0.00 | 0.91 | 2.96 | 3.87 |
| delib_cost_2 | 14.0% | 87.6% | 17.6% | n/a | 0.00 ± 0.00 | 0.51 | 2.96 | 3.47 |
| delib_cost_5 | 5.9% | 76.1% | 9.9% | n/a | 0.12 ± 0.82 | 0.23 | 2.96 | 3.19 |
| option_critic | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 2.98 | 2.98 |
| trio | 15.7% | 91.6% | 19.8% | n/a | 0.36 ± 1.18 | 1.37 | 2.95 | 4.32 |
| mismatch_threshold_cusum_0.3 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_cusum_0.5 | 0.0% | 97.6% | 6.1% | n/a | 1.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_cusum_0.7 | 0.0% | 97.6% | 6.1% | n/a | 1.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_geometric_0.3 | 0.0% | 12.6% | 0.8% | n/a | 0.00 ± 0.00 | 0.01 | 2.97 | 2.98 |
| mismatch_threshold_geometric_0.5 | 0.0% | 0.8% | 0.0% | n/a | 0.00 ± 0.00 | 0.00 | 2.98 | 2.98 |
| mismatch_threshold_geometric_0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 2.98 | 2.98 |
| mismatch_threshold_goal_identity_0.3 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_goal_identity_0.5 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_goal_identity_0.7 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_predictive_0.3 | 0.0% | 25.2% | 1.6% | n/a | 0.00 ± 0.00 | 0.01 | 2.97 | 2.98 |
| mismatch_threshold_predictive_0.5 | 0.0% | 3.1% | 0.2% | n/a | 0.00 ± 0.00 | 0.00 | 2.98 | 2.98 |
| mismatch_threshold_predictive_0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a | 0.00 | 2.98 | 2.98 |
| mismatch_threshold_successor_cosine_0.3 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 | 0.04 | 2.94 | 2.98 |
| mismatch_threshold_successor_cosine_0.5 | 0.0% | 84.3% | 5.3% | n/a | 0.00 ± 0.00 | 0.04 | 2.95 | 2.98 |
| mismatch_threshold_successor_cosine_0.7 | 0.0% | 33.1% | 2.1% | n/a | 0.00 ± 0.00 | 0.01 | 2.96 | 2.98 |
| mismatch_threshold_value_based_0.3 | 0.0% | 60.6% | 3.8% | n/a | 0.06 ± 0.57 | 0.03 | 2.96 | 2.98 |
| mismatch_threshold_value_based_0.5 | 0.0% | 31.5% | 2.0% | n/a | 0.00 ± 0.00 | 0.01 | 2.97 | 2.98 |
| mismatch_threshold_value_based_0.7 | 0.0% | 12.6% | 0.8% | n/a | 0.00 ± 0.00 | 0.01 | 2.97 | 2.98 |
| learned | 3.3% | 82.7% | 8.3% | n/a | 1.74 ± 3.49 | 0.13 | 2.95 | 3.08 |
| learned_watchdog | 5.2% | 82.7% | 10.1% | n/a | 1.74 ± 3.49 | 0.30 | 2.95 | 3.25 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 0.40 ± 2.04 | n/a | n/a |
| goal_reached | 0.61 ± 6.79 | n/a | n/a |
| immediate | 0.00 ± 0.00 | n/a | n/a |
| value_based | 0.02 ± 0.36 | n/a | n/a |
| delib_cost_0 | 0.01 ± 0.26 | n/a | n/a |
| delib_cost_2 | 0.02 ± 0.41 | n/a | n/a |
| delib_cost_5 | 0.07 ± 0.78 | n/a | n/a |
| option_critic | 0.61 ± 6.79 | n/a | n/a |
| trio | 0.02 ± 0.33 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 0.04 ± 0.20 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 0.04 ± 0.20 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 0.54 ± 6.72 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 0.60 ± 6.78 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 0.61 ± 6.79 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 0.48 ± 6.68 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 0.59 ± 6.77 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 0.61 ± 6.79 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 0.00 ± 0.00 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 0.06 ± 0.87 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 0.46 ± 6.66 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 0.13 ± 1.17 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 0.35 ± 4.85 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 0.53 ± 6.70 | n/a | n/a |
| learned | 0.12 ± 1.07 | n/a | n/a |
| learned_watchdog | 0.12 ± 1.07 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 |
| cusum | 0.5 | 0.0% | 97.6% | 6.1% | n/a | 1.00 ± 0.00 |
| cusum | 0.7 | 0.0% | 97.6% | 6.1% | n/a | 1.00 ± 0.00 |
| geometric | 0.3 | 0.0% | 12.6% | 0.8% | n/a | 0.00 ± 0.00 |
| geometric | 0.5 | 0.0% | 0.8% | 0.0% | n/a | 0.00 ± 0.00 |
| geometric | 0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a |
| goal_identity | 0.3 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.5 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 |
| goal_identity | 0.7 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 |
| predictive | 0.3 | 0.0% | 25.2% | 1.6% | n/a | 0.00 ± 0.00 |
| predictive | 0.5 | 0.0% | 3.1% | 0.2% | n/a | 0.00 ± 0.00 |
| predictive | 0.7 | 0.0% | 0.0% | 0.0% | n/a | n/a |
| successor_cosine | 0.3 | 0.0% | 100.0% | 6.3% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.5 | 0.0% | 84.3% | 5.3% | n/a | 0.00 ± 0.00 |
| successor_cosine | 0.7 | 0.0% | 33.1% | 2.1% | n/a | 0.00 ± 0.00 |
| value_based | 0.3 | 0.0% | 60.6% | 3.8% | n/a | 0.06 ± 0.57 |
| value_based | 0.5 | 0.0% | 31.5% | 2.0% | n/a | 0.00 ± 0.00 |
| value_based | 0.7 | 0.0% | 12.6% | 0.8% | n/a | 0.00 ± 0.00 |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.500 | 0.531 | 127 | 1895 |
| geometric | 0.500 | 1.000 | 127 | 1895 |
| goal_identity | 0.500 | 0.531 | 127 | 1895 |
| predictive | 0.500 | 1.000 | 127 | 1895 |
| successor_cosine | 0.500 | 0.996 | 127 | 1895 |
| value_based | 0.500 | 0.978 | 127 | 1895 |

### decoy / anchored_early — scheduled change step (mean) 2.21, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | 
|---|---|
| flat_rl | 3000 / 3000 |
| fixed_duration | 3000 / 3000 |
| goal_reached | 3000 / 3000 |
| immediate | 3000 / 3000 |
| value_based | 3000 / 3000 |
| delib_cost_0 | 3000 / 3000 |
| delib_cost_2 | 3000 / 3000 |
| delib_cost_5 | 3000 / 3000 |
| option_critic | 3000 / 3000 |
| trio | 3000 / 3000 |
| mismatch_threshold_cusum_0.3 | 3000 / 3000 |
| mismatch_threshold_cusum_0.5 | 3000 / 3000 |
| mismatch_threshold_cusum_0.7 | 3000 / 3000 |
| mismatch_threshold_geometric_0.3 | 3000 / 3000 |
| mismatch_threshold_geometric_0.5 | 3000 / 3000 |
| mismatch_threshold_geometric_0.7 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.3 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.5 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.7 | 3000 / 3000 |
| mismatch_threshold_predictive_0.3 | 3000 / 3000 |
| mismatch_threshold_predictive_0.5 | 3000 / 3000 |
| mismatch_threshold_predictive_0.7 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.3 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.5 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.7 | 3000 / 3000 |
| mismatch_threshold_value_based_0.3 | 3000 / 3000 |
| mismatch_threshold_value_based_0.5 | 3000 / 3000 |
| mismatch_threshold_value_based_0.7 | 3000 / 3000 |
| learned | 3000 / 3000 |
| learned_watchdog | 3000 / 3000 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=3000, mean diff 1.08, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=3000, mean diff 2.05, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 2044 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 1.6% | n/a | 43.5% | n/a | n/a | 1.16 | 3.49 | 4.65 |
| goal_reached | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.51 | 3.51 |
| immediate | 98.3% | n/a | 99.6% | n/a | n/a | 1.66 | 4.28 | 5.94 |
| value_based | 55.4% | n/a | 71.2% | n/a | n/a | 5.70 | 4.35 | 10.05 |
| delib_cost_0 | 70.7% | n/a | 84.2% | n/a | n/a | 2.09 | 4.45 | 6.54 |
| delib_cost_2 | 54.4% | n/a | 70.1% | n/a | n/a | 1.42 | 4.36 | 5.78 |
| delib_cost_5 | 28.0% | n/a | 42.3% | n/a | n/a | 0.71 | 4.13 | 4.84 |
| option_critic | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.51 | 3.51 |
| trio | 45.1% | n/a | 65.3% | n/a | n/a | 4.11 | 4.22 | 8.33 |
| mismatch_threshold_cusum_0.3 | 68.1% | n/a | 78.4% | n/a | n/a | 0.98 | 3.95 | 4.93 |
| mismatch_threshold_cusum_0.5 | 63.7% | n/a | 74.6% | n/a | n/a | 0.92 | 3.74 | 4.66 |
| mismatch_threshold_cusum_0.7 | 63.7% | n/a | 74.6% | n/a | n/a | 0.91 | 3.74 | 4.65 |
| mismatch_threshold_geometric_0.3 | 12.8% | n/a | 21.6% | n/a | n/a | 0.22 | 3.49 | 3.71 |
| mismatch_threshold_geometric_0.5 | 0.2% | n/a | 1.8% | n/a | n/a | 0.02 | 3.50 | 3.51 |
| mismatch_threshold_geometric_0.7 | 0.0% | n/a | 0.2% | n/a | n/a | 0.00 | 3.51 | 3.51 |
| mismatch_threshold_goal_identity_0.3 | 68.1% | n/a | 78.4% | n/a | n/a | 0.97 | 3.95 | 4.92 |
| mismatch_threshold_goal_identity_0.5 | 68.1% | n/a | 78.4% | n/a | n/a | 0.97 | 3.95 | 4.92 |
| mismatch_threshold_goal_identity_0.7 | 68.1% | n/a | 78.4% | n/a | n/a | 0.97 | 3.95 | 4.92 |
| mismatch_threshold_predictive_0.3 | 28.1% | n/a | 39.5% | n/a | n/a | 0.43 | 3.56 | 3.99 |
| mismatch_threshold_predictive_0.5 | 3.2% | n/a | 7.3% | n/a | n/a | 0.07 | 3.48 | 3.55 |
| mismatch_threshold_predictive_0.7 | 0.2% | n/a | 1.0% | n/a | n/a | 0.01 | 3.51 | 3.52 |
| mismatch_threshold_successor_cosine_0.3 | 68.1% | n/a | 78.4% | n/a | n/a | 0.97 | 3.95 | 4.92 |
| mismatch_threshold_successor_cosine_0.5 | 60.8% | n/a | 72.1% | n/a | n/a | 0.87 | 3.88 | 4.75 |
| mismatch_threshold_successor_cosine_0.7 | 19.5% | n/a | 29.9% | n/a | n/a | 0.32 | 3.54 | 3.87 |
| mismatch_threshold_value_based_0.3 | 10.2% | n/a | 18.5% | n/a | n/a | 0.19 | 3.78 | 3.96 |
| mismatch_threshold_value_based_0.5 | 2.2% | n/a | 5.5% | n/a | n/a | 0.06 | 3.58 | 3.64 |
| mismatch_threshold_value_based_0.7 | 0.6% | n/a | 1.9% | n/a | n/a | 0.02 | 3.53 | 3.54 |
| learned | 26.1% | n/a | 48.6% | n/a | n/a | 0.67 | 3.50 | 4.18 |
| learned_watchdog | 26.1% | n/a | 50.6% | n/a | n/a | 0.91 | 3.52 | 4.43 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 4.05 ± 5.27 | n/a | n/a |
| goal_reached | 4.93 ± 14.33 | n/a | n/a |
| immediate | 4.76 ± 4.63 | n/a | n/a |
| value_based | 4.62 ± 6.28 | n/a | n/a |
| delib_cost_0 | 4.80 ± 6.35 | n/a | n/a |
| delib_cost_2 | 4.73 ± 7.77 | n/a | n/a |
| delib_cost_5 | 4.46 ± 8.95 | n/a | n/a |
| option_critic | 4.93 ± 14.33 | n/a | n/a |
| trio | 4.36 ± 6.16 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 3.97 ± 4.48 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 3.85 ± 4.26 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 3.85 ± 4.26 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 4.10 ± 11.13 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 4.83 ± 14.31 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 4.92 ± 14.33 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 3.97 ± 4.48 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 3.97 ± 4.48 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 3.97 ± 4.48 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 3.99 ± 9.34 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 4.46 ± 12.12 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 4.90 ± 14.33 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 3.97 ± 4.48 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 4.09 ± 7.74 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 4.21 ± 11.12 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 3.99 ± 8.93 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 4.30 ± 11.04 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 4.52 ± 11.99 | n/a | n/a |
| learned | 3.20 ± 4.18 | n/a | n/a |
| learned_watchdog | 3.19 ± 4.10 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 68.1% | n/a | 78.4% | n/a | n/a |
| cusum | 0.5 | 63.7% | n/a | 74.6% | n/a | n/a |
| cusum | 0.7 | 63.7% | n/a | 74.6% | n/a | n/a |
| geometric | 0.3 | 12.8% | n/a | 21.6% | n/a | n/a |
| geometric | 0.5 | 0.2% | n/a | 1.8% | n/a | n/a |
| geometric | 0.7 | 0.0% | n/a | 0.2% | n/a | n/a |
| goal_identity | 0.3 | 68.1% | n/a | 78.4% | n/a | n/a |
| goal_identity | 0.5 | 68.1% | n/a | 78.4% | n/a | n/a |
| goal_identity | 0.7 | 68.1% | n/a | 78.4% | n/a | n/a |
| predictive | 0.3 | 28.1% | n/a | 39.5% | n/a | n/a |
| predictive | 0.5 | 3.2% | n/a | 7.3% | n/a | n/a |
| predictive | 0.7 | 0.2% | n/a | 1.0% | n/a | n/a |
| successor_cosine | 0.3 | 68.1% | n/a | 78.4% | n/a | n/a |
| successor_cosine | 0.5 | 60.8% | n/a | 72.1% | n/a | n/a |
| successor_cosine | 0.7 | 19.5% | n/a | 29.9% | n/a | n/a |
| value_based | 0.3 | 10.2% | n/a | 18.5% | n/a | n/a |
| value_based | 0.5 | 2.2% | n/a | 5.5% | n/a | n/a |
| value_based | 0.7 | 0.6% | n/a | 1.9% | n/a | n/a |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.157 | 0.503 | 20 | 2980 |
| geometric | 0.157 | 0.503 | 20 | 2980 |
| goal_identity | 0.157 | 0.003 | 20 | 2980 |
| predictive | 0.157 | 0.503 | 20 | 2980 |
| successor_cosine | 0.157 | 0.503 | 20 | 2980 |
| value_based | 0.242 | 0.003 | 20 | 2980 |

### decoy / anchored_mid — scheduled change step (mean) 3.91, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | 
|---|---|
| flat_rl | 3000 / 3000 |
| fixed_duration | 3000 / 3000 |
| goal_reached | 3000 / 3000 |
| immediate | 3000 / 3000 |
| value_based | 3000 / 3000 |
| delib_cost_0 | 3000 / 3000 |
| delib_cost_2 | 3000 / 3000 |
| delib_cost_5 | 3000 / 3000 |
| option_critic | 3000 / 3000 |
| trio | 3000 / 3000 |
| mismatch_threshold_cusum_0.3 | 3000 / 3000 |
| mismatch_threshold_cusum_0.5 | 3000 / 3000 |
| mismatch_threshold_cusum_0.7 | 3000 / 3000 |
| mismatch_threshold_geometric_0.3 | 3000 / 3000 |
| mismatch_threshold_geometric_0.5 | 3000 / 3000 |
| mismatch_threshold_geometric_0.7 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.3 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.5 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.7 | 3000 / 3000 |
| mismatch_threshold_predictive_0.3 | 3000 / 3000 |
| mismatch_threshold_predictive_0.5 | 3000 / 3000 |
| mismatch_threshold_predictive_0.7 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.3 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.5 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.7 | 3000 / 3000 |
| mismatch_threshold_value_based_0.3 | 3000 / 3000 |
| mismatch_threshold_value_based_0.5 | 3000 / 3000 |
| mismatch_threshold_value_based_0.7 | 3000 / 3000 |
| learned | 3000 / 3000 |
| learned_watchdog | 3000 / 3000 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=3000, mean diff 0.54, Wilcoxon p=0.004; learned_vs_reactive_navigation_steps: n=3000, mean diff 1.37, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 2048 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 5.5% | n/a | 43.5% | n/a | n/a | 1.17 | 3.66 | 4.83 |
| goal_reached | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.68 | 3.68 |
| immediate | 98.0% | n/a | 99.5% | n/a | n/a | 1.69 | 4.10 | 5.79 |
| value_based | 44.6% | n/a | 64.3% | n/a | n/a | 5.55 | 4.20 | 9.75 |
| delib_cost_0 | 62.3% | n/a | 79.5% | n/a | n/a | 2.12 | 4.28 | 6.40 |
| delib_cost_2 | 42.9% | n/a | 62.6% | n/a | n/a | 1.35 | 4.21 | 5.55 |
| delib_cost_5 | 17.6% | n/a | 33.7% | n/a | n/a | 0.62 | 3.95 | 4.57 |
| option_critic | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.68 | 3.68 |
| trio | 39.8% | n/a | 61.8% | n/a | n/a | 3.78 | 4.12 | 7.90 |
| mismatch_threshold_cusum_0.3 | 68.3% | n/a | 80.5% | n/a | n/a | 1.00 | 3.86 | 4.86 |
| mismatch_threshold_cusum_0.5 | 56.8% | n/a | 71.2% | n/a | n/a | 0.87 | 3.68 | 4.54 |
| mismatch_threshold_cusum_0.7 | 56.8% | n/a | 71.2% | n/a | n/a | 0.86 | 3.68 | 4.53 |
| mismatch_threshold_geometric_0.3 | 12.8% | n/a | 21.8% | n/a | n/a | 0.23 | 3.60 | 3.83 |
| mismatch_threshold_geometric_0.5 | 0.2% | n/a | 1.8% | n/a | n/a | 0.02 | 3.66 | 3.68 |
| mismatch_threshold_geometric_0.7 | 0.0% | n/a | 0.2% | n/a | n/a | 0.00 | 3.67 | 3.68 |
| mismatch_threshold_goal_identity_0.3 | 68.3% | n/a | 80.5% | n/a | n/a | 0.99 | 3.86 | 4.85 |
| mismatch_threshold_goal_identity_0.5 | 68.3% | n/a | 80.5% | n/a | n/a | 0.99 | 3.86 | 4.85 |
| mismatch_threshold_goal_identity_0.7 | 68.3% | n/a | 80.5% | n/a | n/a | 0.99 | 3.86 | 4.85 |
| mismatch_threshold_predictive_0.3 | 28.1% | n/a | 40.0% | n/a | n/a | 0.43 | 3.62 | 4.06 |
| mismatch_threshold_predictive_0.5 | 3.2% | n/a | 7.3% | n/a | n/a | 0.07 | 3.64 | 3.71 |
| mismatch_threshold_predictive_0.7 | 0.2% | n/a | 1.0% | n/a | n/a | 0.01 | 3.67 | 3.68 |
| mismatch_threshold_successor_cosine_0.3 | 68.3% | n/a | 80.5% | n/a | n/a | 0.99 | 3.86 | 4.85 |
| mismatch_threshold_successor_cosine_0.5 | 60.9% | n/a | 74.1% | n/a | n/a | 0.89 | 3.82 | 4.71 |
| mismatch_threshold_successor_cosine_0.7 | 19.5% | n/a | 30.9% | n/a | n/a | 0.33 | 3.65 | 3.98 |
| mismatch_threshold_value_based_0.3 | 4.1% | n/a | 12.8% | n/a | n/a | 0.13 | 3.71 | 3.84 |
| mismatch_threshold_value_based_0.5 | 0.7% | n/a | 4.0% | n/a | n/a | 0.04 | 3.68 | 3.72 |
| mismatch_threshold_value_based_0.7 | 0.3% | n/a | 1.4% | n/a | n/a | 0.01 | 3.68 | 3.69 |
| learned | 25.3% | n/a | 49.2% | n/a | n/a | 0.66 | 3.61 | 4.27 |
| learned_watchdog | 25.3% | n/a | 51.2% | n/a | n/a | 0.90 | 3.63 | 4.53 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 4.71 ± 5.43 | n/a | n/a |
| goal_reached | 5.63 ± 14.98 | n/a | n/a |
| immediate | 4.47 ± 4.54 | n/a | n/a |
| value_based | 4.45 ± 4.42 | n/a | n/a |
| delib_cost_0 | 4.53 ± 4.47 | n/a | n/a |
| delib_cost_2 | 4.44 ± 4.51 | n/a | n/a |
| delib_cost_5 | 4.35 ± 6.42 | n/a | n/a |
| option_critic | 5.63 ± 14.98 | n/a | n/a |
| trio | 4.31 ± 4.27 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 3.95 ± 4.37 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 3.86 ± 4.17 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 3.86 ± 4.17 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 4.93 ± 13.54 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 5.54 ± 14.96 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 5.62 ± 14.98 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 3.95 ± 4.37 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 3.95 ± 4.37 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 3.95 ± 4.37 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 4.73 ± 12.86 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 5.25 ± 13.62 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 5.59 ± 14.97 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 3.95 ± 4.37 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 4.17 ± 7.66 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 4.86 ± 12.75 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 4.32 ± 9.00 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 4.93 ± 11.91 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 5.23 ± 12.81 | n/a | n/a |
| learned | 3.60 ± 4.29 | n/a | n/a |
| learned_watchdog | 3.59 ± 4.25 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 68.3% | n/a | 80.5% | n/a | n/a |
| cusum | 0.5 | 56.8% | n/a | 71.2% | n/a | n/a |
| cusum | 0.7 | 56.8% | n/a | 71.2% | n/a | n/a |
| geometric | 0.3 | 12.8% | n/a | 21.8% | n/a | n/a |
| geometric | 0.5 | 0.2% | n/a | 1.8% | n/a | n/a |
| geometric | 0.7 | 0.0% | n/a | 0.2% | n/a | n/a |
| goal_identity | 0.3 | 68.3% | n/a | 80.5% | n/a | n/a |
| goal_identity | 0.5 | 68.3% | n/a | 80.5% | n/a | n/a |
| goal_identity | 0.7 | 68.3% | n/a | 80.5% | n/a | n/a |
| predictive | 0.3 | 28.1% | n/a | 40.0% | n/a | n/a |
| predictive | 0.5 | 3.2% | n/a | 7.3% | n/a | n/a |
| predictive | 0.7 | 0.2% | n/a | 1.0% | n/a | n/a |
| successor_cosine | 0.3 | 68.3% | n/a | 80.5% | n/a | n/a |
| successor_cosine | 0.5 | 60.9% | n/a | 74.1% | n/a | n/a |
| successor_cosine | 0.7 | 19.5% | n/a | 30.9% | n/a | n/a |
| value_based | 0.3 | 4.1% | n/a | 12.8% | n/a | n/a |
| value_based | 0.5 | 0.7% | n/a | 4.0% | n/a | n/a |
| value_based | 0.7 | 0.3% | n/a | 1.4% | n/a | n/a |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.156 | 0.504 | 26 | 2974 |
| geometric | 0.156 | 0.504 | 26 | 2974 |
| goal_identity | 0.156 | 0.004 | 26 | 2974 |
| predictive | 0.156 | 0.504 | 26 | 2974 |
| successor_cosine | 0.156 | 0.504 | 26 | 2974 |
| value_based | 0.277 | 0.004 | 26 | 2974 |

### decoy / anchored_late — scheduled change step (mean) 5.71, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | 
|---|---|
| flat_rl | 3000 / 3000 |
| fixed_duration | 3000 / 3000 |
| goal_reached | 3000 / 3000 |
| immediate | 3000 / 3000 |
| value_based | 3000 / 3000 |
| delib_cost_0 | 3000 / 3000 |
| delib_cost_2 | 3000 / 3000 |
| delib_cost_5 | 3000 / 3000 |
| option_critic | 3000 / 3000 |
| trio | 3000 / 3000 |
| mismatch_threshold_cusum_0.3 | 3000 / 3000 |
| mismatch_threshold_cusum_0.5 | 3000 / 3000 |
| mismatch_threshold_cusum_0.7 | 3000 / 3000 |
| mismatch_threshold_geometric_0.3 | 3000 / 3000 |
| mismatch_threshold_geometric_0.5 | 3000 / 3000 |
| mismatch_threshold_geometric_0.7 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.3 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.5 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.7 | 3000 / 3000 |
| mismatch_threshold_predictive_0.3 | 3000 / 3000 |
| mismatch_threshold_predictive_0.5 | 3000 / 3000 |
| mismatch_threshold_predictive_0.7 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.3 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.5 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.7 | 3000 / 3000 |
| mismatch_threshold_value_based_0.3 | 3000 / 3000 |
| mismatch_threshold_value_based_0.5 | 3000 / 3000 |
| mismatch_threshold_value_based_0.7 | 3000 / 3000 |
| learned | 3000 / 3000 |
| learned_watchdog | 3000 / 3000 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=3000, mean diff 0.44, Wilcoxon p=0.171; learned_vs_reactive_navigation_steps: n=3000, mean diff 0.64, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 2057 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 5.7% | n/a | 43.1% | n/a | n/a | 1.18 | 3.90 | 5.08 |
| goal_reached | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.92 | 3.92 |
| immediate | 97.7% | n/a | 99.4% | n/a | n/a | 1.70 | 3.98 | 5.67 |
| value_based | 27.0% | n/a | 50.5% | n/a | n/a | 5.09 | 4.07 | 9.16 |
| delib_cost_0 | 51.3% | n/a | 72.7% | n/a | n/a | 2.01 | 4.16 | 6.17 |
| delib_cost_2 | 24.4% | n/a | 47.9% | n/a | n/a | 1.14 | 4.06 | 5.21 |
| delib_cost_5 | 8.7% | n/a | 24.9% | n/a | n/a | 0.51 | 3.95 | 4.46 |
| option_critic | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.92 | 3.92 |
| trio | 29.4% | n/a | 54.1% | n/a | n/a | 3.71 | 4.07 | 7.78 |
| mismatch_threshold_cusum_0.3 | 68.6% | n/a | 81.4% | n/a | n/a | 1.02 | 3.79 | 4.80 |
| mismatch_threshold_cusum_0.5 | 29.3% | n/a | 51.7% | n/a | n/a | 0.60 | 3.73 | 4.33 |
| mismatch_threshold_cusum_0.7 | 29.3% | n/a | 51.7% | n/a | n/a | 0.59 | 3.73 | 4.32 |
| mismatch_threshold_geometric_0.3 | 12.9% | n/a | 21.9% | n/a | n/a | 0.23 | 3.82 | 4.05 |
| mismatch_threshold_geometric_0.5 | 0.2% | n/a | 1.8% | n/a | n/a | 0.02 | 3.90 | 3.92 |
| mismatch_threshold_geometric_0.7 | 0.0% | n/a | 0.3% | n/a | n/a | 0.00 | 3.92 | 3.92 |
| mismatch_threshold_goal_identity_0.3 | 68.6% | n/a | 81.4% | n/a | n/a | 1.01 | 3.79 | 4.80 |
| mismatch_threshold_goal_identity_0.5 | 68.6% | n/a | 81.4% | n/a | n/a | 1.01 | 3.79 | 4.80 |
| mismatch_threshold_goal_identity_0.7 | 68.6% | n/a | 81.4% | n/a | n/a | 1.01 | 3.79 | 4.80 |
| mismatch_threshold_predictive_0.3 | 28.1% | n/a | 40.2% | n/a | n/a | 0.44 | 3.79 | 4.23 |
| mismatch_threshold_predictive_0.5 | 3.3% | n/a | 7.7% | n/a | n/a | 0.08 | 3.87 | 3.95 |
| mismatch_threshold_predictive_0.7 | 0.2% | n/a | 1.2% | n/a | n/a | 0.01 | 3.91 | 3.92 |
| mismatch_threshold_successor_cosine_0.3 | 68.6% | n/a | 81.4% | n/a | n/a | 1.01 | 3.79 | 4.80 |
| mismatch_threshold_successor_cosine_0.5 | 61.2% | n/a | 74.8% | n/a | n/a | 0.91 | 3.79 | 4.69 |
| mismatch_threshold_successor_cosine_0.7 | 19.6% | n/a | 31.4% | n/a | n/a | 0.34 | 3.82 | 4.16 |
| mismatch_threshold_value_based_0.3 | 1.2% | n/a | 9.7% | n/a | n/a | 0.10 | 3.87 | 3.97 |
| mismatch_threshold_value_based_0.5 | 0.3% | n/a | 3.5% | n/a | n/a | 0.03 | 3.90 | 3.94 |
| mismatch_threshold_value_based_0.7 | 0.2% | n/a | 1.6% | n/a | n/a | 0.02 | 3.91 | 3.93 |
| learned | 22.8% | n/a | 47.7% | n/a | n/a | 0.64 | 3.76 | 4.40 |
| learned_watchdog | 22.9% | n/a | 49.9% | n/a | n/a | 0.90 | 3.77 | 4.66 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 5.41 ± 5.56 | n/a | n/a |
| goal_reached | 6.48 ± 16.12 | n/a | n/a |
| immediate | 4.42 ± 4.45 | n/a | n/a |
| value_based | 4.54 ± 4.38 | n/a | n/a |
| delib_cost_0 | 4.58 ± 4.43 | n/a | n/a |
| delib_cost_2 | 4.55 ± 4.51 | n/a | n/a |
| delib_cost_5 | 4.85 ± 8.86 | n/a | n/a |
| option_critic | 6.48 ± 16.12 | n/a | n/a |
| trio | 4.52 ± 4.30 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 4.12 ± 4.33 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 4.11 ± 4.18 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 4.11 ± 4.18 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 5.54 ± 13.47 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 6.39 ± 16.11 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 6.47 ± 16.12 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 4.12 ± 4.33 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 4.12 ± 4.33 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 4.12 ± 4.33 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 5.40 ± 14.18 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 5.99 ± 14.22 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 6.43 ± 16.11 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 4.12 ± 4.33 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 4.63 ± 10.67 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 5.63 ± 14.74 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 5.08 ± 10.87 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 5.77 ± 13.37 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 6.04 ± 14.14 | n/a | n/a |
| learned | 4.05 ± 4.34 | n/a | n/a |
| learned_watchdog | 4.05 ± 4.34 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 68.6% | n/a | 81.4% | n/a | n/a |
| cusum | 0.5 | 29.3% | n/a | 51.7% | n/a | n/a |
| cusum | 0.7 | 29.3% | n/a | 51.7% | n/a | n/a |
| geometric | 0.3 | 12.9% | n/a | 21.9% | n/a | n/a |
| geometric | 0.5 | 0.2% | n/a | 1.8% | n/a | n/a |
| geometric | 0.7 | 0.0% | n/a | 0.3% | n/a | n/a |
| goal_identity | 0.3 | 68.6% | n/a | 81.4% | n/a | n/a |
| goal_identity | 0.5 | 68.6% | n/a | 81.4% | n/a | n/a |
| goal_identity | 0.7 | 68.6% | n/a | 81.4% | n/a | n/a |
| predictive | 0.3 | 28.1% | n/a | 40.2% | n/a | n/a |
| predictive | 0.5 | 3.3% | n/a | 7.7% | n/a | n/a |
| predictive | 0.7 | 0.2% | n/a | 1.2% | n/a | n/a |
| successor_cosine | 0.3 | 68.6% | n/a | 81.4% | n/a | n/a |
| successor_cosine | 0.5 | 61.2% | n/a | 74.8% | n/a | n/a |
| successor_cosine | 0.7 | 19.6% | n/a | 31.4% | n/a | n/a |
| value_based | 0.3 | 1.2% | n/a | 9.7% | n/a | n/a |
| value_based | 0.5 | 0.3% | n/a | 3.5% | n/a | n/a |
| value_based | 0.7 | 0.2% | n/a | 1.6% | n/a | n/a |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.154 | 0.505 | 28 | 2972 |
| geometric | 0.154 | 0.505 | 28 | 2972 |
| goal_identity | 0.154 | 0.005 | 28 | 2972 |
| predictive | 0.154 | 0.005 | 28 | 2972 |
| successor_cosine | 0.154 | 0.505 | 28 | 2972 |
| value_based | 0.326 | 0.005 | 28 | 2972 |

### decoy / anchored_random — scheduled change step (mean) 4.00, anchor distance d0 (mean) 7.32, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | 
|---|---|
| flat_rl | 3000 / 3000 |
| fixed_duration | 3000 / 3000 |
| goal_reached | 3000 / 3000 |
| immediate | 3000 / 3000 |
| value_based | 3000 / 3000 |
| delib_cost_0 | 3000 / 3000 |
| delib_cost_2 | 3000 / 3000 |
| delib_cost_5 | 3000 / 3000 |
| option_critic | 3000 / 3000 |
| trio | 3000 / 3000 |
| mismatch_threshold_cusum_0.3 | 3000 / 3000 |
| mismatch_threshold_cusum_0.5 | 3000 / 3000 |
| mismatch_threshold_cusum_0.7 | 3000 / 3000 |
| mismatch_threshold_geometric_0.3 | 3000 / 3000 |
| mismatch_threshold_geometric_0.5 | 3000 / 3000 |
| mismatch_threshold_geometric_0.7 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.3 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.5 | 3000 / 3000 |
| mismatch_threshold_goal_identity_0.7 | 3000 / 3000 |
| mismatch_threshold_predictive_0.3 | 3000 / 3000 |
| mismatch_threshold_predictive_0.5 | 3000 / 3000 |
| mismatch_threshold_predictive_0.7 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.3 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.5 | 3000 / 3000 |
| mismatch_threshold_successor_cosine_0.7 | 3000 / 3000 |
| mismatch_threshold_value_based_0.3 | 3000 / 3000 |
| mismatch_threshold_value_based_0.5 | 3000 / 3000 |
| mismatch_threshold_value_based_0.7 | 3000 / 3000 |
| learned | 3000 / 3000 |
| learned_watchdog | 3000 / 3000 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=3000, mean diff 0.31, Wilcoxon p=0.020; learned_vs_reactive_navigation_steps: n=3000, mean diff 1.34, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 2050 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 4.7% | n/a | 43.3% | n/a | n/a | 1.19 | 3.67 | 4.86 |
| goal_reached | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.69 | 3.69 |
| immediate | 98.0% | n/a | 99.5% | n/a | n/a | 1.68 | 4.12 | 5.80 |
| value_based | 42.5% | n/a | 62.7% | n/a | n/a | 5.28 | 4.20 | 9.48 |
| delib_cost_0 | 62.6% | n/a | 80.2% | n/a | n/a | 2.10 | 4.31 | 6.41 |
| delib_cost_2 | 40.9% | n/a | 61.2% | n/a | n/a | 1.30 | 4.20 | 5.50 |
| delib_cost_5 | 17.6% | n/a | 33.7% | n/a | n/a | 0.61 | 4.00 | 4.61 |
| option_critic | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.69 | 3.69 |
| trio | 37.9% | n/a | 60.9% | n/a | n/a | 3.58 | 4.13 | 7.71 |
| mismatch_threshold_cusum_0.3 | 68.3% | n/a | 80.6% | n/a | n/a | 1.00 | 3.86 | 4.87 |
| mismatch_threshold_cusum_0.5 | 52.2% | n/a | 67.8% | n/a | n/a | 0.83 | 3.72 | 4.54 |
| mismatch_threshold_cusum_0.7 | 52.2% | n/a | 67.8% | n/a | n/a | 0.82 | 3.72 | 4.54 |
| mismatch_threshold_geometric_0.3 | 12.8% | n/a | 22.1% | n/a | n/a | 0.23 | 3.64 | 3.87 |
| mismatch_threshold_geometric_0.5 | 0.2% | n/a | 1.9% | n/a | n/a | 0.02 | 3.68 | 3.70 |
| mismatch_threshold_geometric_0.7 | 0.0% | n/a | 0.2% | n/a | n/a | 0.00 | 3.69 | 3.69 |
| mismatch_threshold_goal_identity_0.3 | 68.3% | n/a | 80.6% | n/a | n/a | 0.99 | 3.86 | 4.86 |
| mismatch_threshold_goal_identity_0.5 | 68.3% | n/a | 80.6% | n/a | n/a | 0.99 | 3.86 | 4.86 |
| mismatch_threshold_goal_identity_0.7 | 68.3% | n/a | 80.6% | n/a | n/a | 0.99 | 3.86 | 4.86 |
| mismatch_threshold_predictive_0.3 | 28.1% | n/a | 40.5% | n/a | n/a | 0.44 | 3.65 | 4.09 |
| mismatch_threshold_predictive_0.5 | 3.2% | n/a | 7.7% | n/a | n/a | 0.08 | 3.65 | 3.73 |
| mismatch_threshold_predictive_0.7 | 0.2% | n/a | 1.1% | n/a | n/a | 0.01 | 3.69 | 3.70 |
| mismatch_threshold_successor_cosine_0.3 | 68.3% | n/a | 80.6% | n/a | n/a | 0.99 | 3.86 | 4.86 |
| mismatch_threshold_successor_cosine_0.5 | 61.0% | n/a | 74.0% | n/a | n/a | 0.89 | 3.82 | 4.71 |
| mismatch_threshold_successor_cosine_0.7 | 19.6% | n/a | 31.5% | n/a | n/a | 0.34 | 3.65 | 3.99 |
| mismatch_threshold_value_based_0.3 | 4.9% | n/a | 13.6% | n/a | n/a | 0.14 | 3.77 | 3.91 |
| mismatch_threshold_value_based_0.5 | 1.2% | n/a | 4.5% | n/a | n/a | 0.05 | 3.72 | 3.77 |
| mismatch_threshold_value_based_0.7 | 0.4% | n/a | 1.8% | n/a | n/a | 0.02 | 3.70 | 3.72 |
| learned | 25.1% | n/a | 48.9% | n/a | n/a | 0.65 | 3.61 | 4.26 |
| learned_watchdog | 25.1% | n/a | 51.0% | n/a | n/a | 0.90 | 3.63 | 4.53 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 4.77 ± 5.46 | n/a | n/a |
| goal_reached | 5.70 ± 14.98 | n/a | n/a |
| immediate | 4.53 ± 4.54 | n/a | n/a |
| value_based | 4.53 ± 4.45 | n/a | n/a |
| delib_cost_0 | 4.64 ± 4.51 | n/a | n/a |
| delib_cost_2 | 4.62 ± 6.35 | n/a | n/a |
| delib_cost_5 | 4.61 ± 8.92 | n/a | n/a |
| option_critic | 5.70 ± 14.98 | n/a | n/a |
| trio | 4.37 ± 4.28 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 3.99 ± 4.38 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 3.92 ± 4.19 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 3.92 ± 4.19 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 4.90 ± 12.82 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 5.60 ± 14.97 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 5.69 ± 14.98 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 3.99 ± 4.38 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 3.99 ± 4.38 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 3.99 ± 4.38 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 4.69 ± 12.10 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 5.30 ± 13.63 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 5.66 ± 14.98 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 3.99 ± 4.38 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 4.22 ± 7.69 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 4.87 ± 12.77 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 4.43 ± 9.01 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 5.02 ± 11.92 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 5.27 ± 12.80 | n/a | n/a |
| learned | 3.62 ± 4.31 | n/a | n/a |
| learned_watchdog | 3.61 ± 4.26 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 68.3% | n/a | 80.6% | n/a | n/a |
| cusum | 0.5 | 52.2% | n/a | 67.8% | n/a | n/a |
| cusum | 0.7 | 52.2% | n/a | 67.8% | n/a | n/a |
| geometric | 0.3 | 12.8% | n/a | 22.1% | n/a | n/a |
| geometric | 0.5 | 0.2% | n/a | 1.9% | n/a | n/a |
| geometric | 0.7 | 0.0% | n/a | 0.2% | n/a | n/a |
| goal_identity | 0.3 | 68.3% | n/a | 80.6% | n/a | n/a |
| goal_identity | 0.5 | 68.3% | n/a | 80.6% | n/a | n/a |
| goal_identity | 0.7 | 68.3% | n/a | 80.6% | n/a | n/a |
| predictive | 0.3 | 28.1% | n/a | 40.5% | n/a | n/a |
| predictive | 0.5 | 3.2% | n/a | 7.7% | n/a | n/a |
| predictive | 0.7 | 0.2% | n/a | 1.1% | n/a | n/a |
| successor_cosine | 0.3 | 68.3% | n/a | 80.6% | n/a | n/a |
| successor_cosine | 0.5 | 61.0% | n/a | 74.0% | n/a | n/a |
| successor_cosine | 0.7 | 19.6% | n/a | 31.5% | n/a | n/a |
| value_based | 0.3 | 4.9% | n/a | 13.6% | n/a | n/a |
| value_based | 0.5 | 1.2% | n/a | 4.5% | n/a | n/a |
| value_based | 0.7 | 0.4% | n/a | 1.8% | n/a | n/a |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | 0.155 | 0.504 | 25 | 2975 |
| geometric | 0.155 | 0.504 | 25 | 2975 |
| goal_identity | 0.155 | 0.004 | 25 | 2975 |
| predictive | 0.155 | 0.504 | 25 | 2975 |
| successor_cosine | 0.155 | 0.504 | 25 | 2975 |
| value_based | 0.279 | 0.004 | 25 | 2975 |

### decoy / progress_conditioned, oracle clairvoyance: schedule

Exposure: episodes in which the order change actually fired, per controller. A skipped episode contains no change; `planned_item_already_collected` means this controller collected the planned item before the trigger, `no_*_candidate` means no unused item met the detour rule (identical for every controller).

| Controller | Changed / total | not_triggered | planned_item_already_collected |
|---|---|---|---|
| flat_rl | 2712 / 3000 | 15 | 273 |
| fixed_duration | 2708 / 3000 | 30 | 262 |
| goal_reached | 2702 / 3000 | 37 | 261 |
| immediate | 2702 / 3000 | 37 | 261 |
| value_based | 2698 / 3000 | 36 | 266 |
| delib_cost_0 | 2708 / 3000 | 24 | 268 |
| delib_cost_2 | 2706 / 3000 | 26 | 268 |
| delib_cost_5 | 2706 / 3000 | 27 | 267 |
| option_critic | 2702 / 3000 | 37 | 261 |
| trio | 2704 / 3000 | 30 | 266 |
| mismatch_threshold_cusum_0.3 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_cusum_0.5 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_cusum_0.7 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_geometric_0.3 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_geometric_0.5 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_geometric_0.7 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_goal_identity_0.3 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_goal_identity_0.5 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_goal_identity_0.7 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_predictive_0.3 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_predictive_0.5 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_predictive_0.7 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_successor_cosine_0.3 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_successor_cosine_0.5 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_successor_cosine_0.7 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_value_based_0.3 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_value_based_0.5 | 2702 / 3000 | 37 | 261 |
| mismatch_threshold_value_based_0.7 | 2702 / 3000 | 37 | 261 |
| learned | 2701 / 3000 | 37 | 262 |
| learned_watchdog | 2705 / 3000 | 34 | 261 |

Paired tests restricted to episodes where both controllers experienced the change: learned_vs_fixed_steps: n=2701, mean diff 2.79, Wilcoxon p=0.000; learned_vs_reactive_navigation_steps: n=2696, mean diff 2.17, Wilcoxon p=0.000

Severity name vs option validity (on the reference trajectory): 0 of 0 'conflicting' events left the running option valid; 0 of 0 'compatible' events removed the pursued item; 2291 decoy announcements hid the pursued item without changing what is rewarded.

| Strategy | Decision FP | Decision TP | Decision FP (severity) | Decision TP (severity) | Decision delay | Switches/ep (beta) | Natural/ep | Total term/ep |
|---|---|---|---|---|---|---|---|---|
| fixed_duration | 6.9% | n/a | 39.8% | n/a | n/a | 1.16 | 3.65 | 4.81 |
| goal_reached | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.62 | 3.62 |
| immediate | 100.0% | n/a | 100.0% | n/a | n/a | 1.51 | 4.09 | 5.60 |
| value_based | 49.0% | n/a | 64.2% | n/a | n/a | 5.61 | 4.13 | 9.74 |
| delib_cost_0 | 67.6% | n/a | 80.5% | n/a | n/a | 2.06 | 4.21 | 6.27 |
| delib_cost_2 | 45.4% | n/a | 61.0% | n/a | n/a | 1.28 | 4.12 | 5.40 |
| delib_cost_5 | 17.6% | n/a | 30.5% | n/a | n/a | 0.56 | 3.85 | 4.41 |
| option_critic | 0.0% | n/a | 0.0% | n/a | n/a | 0.00 | 3.62 | 3.62 |
| trio | 47.3% | n/a | 64.4% | n/a | n/a | 3.49 | 4.12 | 7.62 |
| mismatch_threshold_cusum_0.3 | 84.8% | n/a | 90.6% | n/a | n/a | 1.06 | 3.98 | 5.04 |
| mismatch_threshold_cusum_0.5 | 70.1% | n/a | 79.4% | n/a | n/a | 0.91 | 3.77 | 4.68 |
| mismatch_threshold_cusum_0.7 | 70.1% | n/a | 79.4% | n/a | n/a | 0.90 | 3.77 | 4.67 |
| mismatch_threshold_geometric_0.3 | 18.5% | n/a | 27.0% | n/a | n/a | 0.27 | 3.57 | 3.84 |
| mismatch_threshold_geometric_0.5 | 0.8% | n/a | 2.3% | n/a | n/a | 0.03 | 3.61 | 3.63 |
| mismatch_threshold_geometric_0.7 | 0.1% | n/a | 0.2% | n/a | n/a | 0.00 | 3.62 | 3.62 |
| mismatch_threshold_goal_identity_0.3 | 84.8% | n/a | 90.5% | n/a | n/a | 1.04 | 3.98 | 5.02 |
| mismatch_threshold_goal_identity_0.5 | 84.8% | n/a | 90.5% | n/a | n/a | 1.04 | 3.98 | 5.02 |
| mismatch_threshold_goal_identity_0.7 | 84.8% | n/a | 90.5% | n/a | n/a | 1.04 | 3.98 | 5.02 |
| mismatch_threshold_predictive_0.3 | 37.5% | n/a | 47.2% | n/a | n/a | 0.49 | 3.62 | 4.10 |
| mismatch_threshold_predictive_0.5 | 5.8% | n/a | 10.0% | n/a | n/a | 0.10 | 3.58 | 3.69 |
| mismatch_threshold_predictive_0.7 | 0.5% | n/a | 1.3% | n/a | n/a | 0.01 | 3.62 | 3.63 |
| mismatch_threshold_successor_cosine_0.3 | 84.8% | n/a | 90.6% | n/a | n/a | 1.04 | 3.98 | 5.02 |
| mismatch_threshold_successor_cosine_0.5 | 76.2% | n/a | 83.4% | n/a | n/a | 0.94 | 3.92 | 4.86 |
| mismatch_threshold_successor_cosine_0.7 | 26.0% | n/a | 36.4% | n/a | n/a | 0.37 | 3.66 | 4.04 |
| mismatch_threshold_value_based_0.3 | 3.9% | n/a | 11.4% | n/a | n/a | 0.10 | 3.66 | 3.77 |
| mismatch_threshold_value_based_0.5 | 0.0% | n/a | 3.0% | n/a | n/a | 0.03 | 3.60 | 3.63 |
| mismatch_threshold_value_based_0.7 | 0.0% | n/a | 1.3% | n/a | n/a | 0.01 | 3.61 | 3.63 |
| learned | 39.1% | n/a | 57.9% | n/a | n/a | 0.75 | 3.76 | 4.51 |
| learned_watchdog | 39.2% | n/a | 59.2% | n/a | n/a | 1.02 | 3.78 | 4.80 |

Wasted steps = primitive actions selected after the change while the executing option's target was absent from the true rewarded order; the ratio divides by the paired oracle's post-change primitive actions.

| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |
|---|---|---|---|
| fixed_duration | 4.24 ± 5.31 | n/a | n/a |
| goal_reached | 5.05 ± 15.44 | n/a | n/a |
| immediate | 4.63 ± 4.66 | n/a | n/a |
| value_based | 4.35 ± 4.52 | n/a | n/a |
| delib_cost_0 | 4.41 ± 4.55 | n/a | n/a |
| delib_cost_2 | 4.30 ± 4.61 | n/a | n/a |
| delib_cost_5 | 3.98 ± 6.42 | n/a | n/a |
| option_critic | 5.05 ± 15.44 | n/a | n/a |
| trio | 4.37 ± 4.40 | n/a | n/a |
| mismatch_threshold_cusum_0.3 | 4.43 ± 4.61 | n/a | n/a |
| mismatch_threshold_cusum_0.5 | 4.18 ± 4.36 | n/a | n/a |
| mismatch_threshold_cusum_0.7 | 4.18 ± 4.36 | n/a | n/a |
| mismatch_threshold_geometric_0.3 | 4.58 ± 13.35 | n/a | n/a |
| mismatch_threshold_geometric_0.5 | 5.03 ± 15.42 | n/a | n/a |
| mismatch_threshold_geometric_0.7 | 5.05 ± 15.44 | n/a | n/a |
| mismatch_threshold_goal_identity_0.3 | 4.42 ± 4.61 | n/a | n/a |
| mismatch_threshold_goal_identity_0.5 | 4.42 ± 4.61 | n/a | n/a |
| mismatch_threshold_goal_identity_0.7 | 4.42 ± 4.61 | n/a | n/a |
| mismatch_threshold_predictive_0.3 | 4.37 ± 10.27 | n/a | n/a |
| mismatch_threshold_predictive_0.5 | 4.83 ± 14.11 | n/a | n/a |
| mismatch_threshold_predictive_0.7 | 5.04 ± 15.43 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.3 | 4.42 ± 4.61 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.5 | 4.55 ± 7.78 | n/a | n/a |
| mismatch_threshold_successor_cosine_0.7 | 4.59 ± 11.92 | n/a | n/a |
| mismatch_threshold_value_based_0.3 | 3.93 ± 8.97 | n/a | n/a |
| mismatch_threshold_value_based_0.5 | 4.38 ± 12.50 | n/a | n/a |
| mismatch_threshold_value_based_0.7 | 4.63 ± 13.32 | n/a | n/a |
| learned | 4.01 ± 4.52 | n/a | n/a |
| learned_watchdog | 4.01 ± 4.48 | n/a | n/a |

| Detector | tau | Detection FP | Detection TP | Detection FP (severity) | Detection TP (severity) | Detection delay |
|---|---|---|---|---|---|---|
| cusum | 0.3 | 84.8% | n/a | 90.6% | n/a | n/a |
| cusum | 0.5 | 70.1% | n/a | 79.4% | n/a | n/a |
| cusum | 0.7 | 70.1% | n/a | 79.4% | n/a | n/a |
| geometric | 0.3 | 18.5% | n/a | 27.0% | n/a | n/a |
| geometric | 0.5 | 0.8% | n/a | 2.3% | n/a | n/a |
| geometric | 0.7 | 0.1% | n/a | 0.2% | n/a | n/a |
| goal_identity | 0.3 | 84.8% | n/a | 90.5% | n/a | n/a |
| goal_identity | 0.5 | 84.8% | n/a | 90.5% | n/a | n/a |
| goal_identity | 0.7 | 84.8% | n/a | 90.5% | n/a | n/a |
| predictive | 0.3 | 37.5% | n/a | 47.2% | n/a | n/a |
| predictive | 0.5 | 5.8% | n/a | 10.0% | n/a | n/a |
| predictive | 0.7 | 0.5% | n/a | 1.3% | n/a | n/a |
| successor_cosine | 0.3 | 84.8% | n/a | 90.6% | n/a | n/a |
| successor_cosine | 0.5 | 76.2% | n/a | 83.4% | n/a | n/a |
| successor_cosine | 0.7 | 26.0% | n/a | 36.4% | n/a | n/a |
| value_based | 0.3 | 3.9% | n/a | 11.4% | n/a | n/a |
| value_based | 0.5 | 0.0% | n/a | 3.0% | n/a | n/a |
| value_based | 0.7 | 0.0% | n/a | 1.3% | n/a | n/a |

| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |
|---|---|---|---|---|
| cusum | undefined (single class) | undefined (single class) | 0 | 2702 |
| geometric | undefined (single class) | undefined (single class) | 0 | 2702 |
| goal_identity | undefined (single class) | undefined (single class) | 0 | 2702 |
| predictive | undefined (single class) | undefined (single class) | 0 | 2702 |
| successor_cosine | undefined (single class) | undefined (single class) | 0 | 2702 |
| value_based | undefined (single class) | undefined (single class) | 0 | 2702 |

This condition's change events carry only one class, so its own AUROC/AUPRC are undefined; see the pooled curves below.

## Detector ROC / PR (severities pooled per timing mode)

Conditions are pooled across severity names within a timing mode to increase the number of both option-validity classes. Severity does not define the label: a positive event actually invalidated the running option, while a negative event left it valid. Figures live in `detector_roc_<timing>/`.

Steps inside one episode are correlated and long episodes dominate a step-pooled curve. The primary analysis therefore uses one score per change event at its first observable post-change state. Window maxima remain latency diagnostics only. CIs are episode-clustered bootstraps (500 resamples) of the rank AUROC.

### anchored_early (369052 steps, 8135 events)

| Detector | Unit | AUROC (rank) | AUROC 95% CI | AUROC (tau grid) | AUPRC | AP | #pos | #neg |
|---|---|---|---|---|---|---|---|---|
| cusum | event (primary) | 0.822 | [0.816, 0.829] | 0.822 | 0.757 | 0.519 | 2243 | 5892 |
| geometric | event (primary) | 0.848 | [0.840, 0.855] | 0.848 | 0.586 | 0.577 | 2243 | 5892 |
| goal_identity | event (primary) | 0.822 | [0.816, 0.829] | 0.822 | 0.757 | 0.519 | 2243 | 5892 |
| predictive | event (primary) | 0.851 | [0.843, 0.859] | 0.851 | 0.594 | 0.587 | 2243 | 5892 |
| successor_cosine | event (primary) | 0.833 | [0.825, 0.842] | 0.833 | 0.539 | 0.538 | 2243 | 5892 |
| value_based | event (primary) | 0.749 | [0.738, 0.761] | 0.749 | 0.511 | 0.478 | 2243 | 5892 |
| cusum | step | 0.919 | [0.912, 0.926] | 0.919 | 0.792 | 0.673 | 31000 | 338052 |
| geometric | step | 0.919 | [0.912, 0.925] | 0.919 | 0.722 | 0.674 | 31000 | 338052 |
| goal_identity | step | 0.918 | [0.911, 0.924] | 0.918 | 0.803 | 0.642 | 31000 | 338052 |
| predictive | step | 0.919 | [0.912, 0.926] | 0.919 | 0.724 | 0.677 | 31000 | 338052 |
| successor_cosine | step | 0.919 | [0.912, 0.926] | 0.919 | 0.723 | 0.680 | 31000 | 338052 |
| value_based | step | 0.838 | [0.822, 0.852] | 0.838 | 0.723 | 0.614 | 31000 | 338052 |

AUPRC definition: trapezoid over the (recall, precision) points of the tau grid; average_precision is empirical non-interpolated AP, sum_n (R_n - R_{n-1}) * P_n at each distinct detector score

### anchored_mid (377643 steps, 8130 events)

| Detector | Unit | AUROC (rank) | AUROC 95% CI | AUROC (tau grid) | AUPRC | AP | #pos | #neg |
|---|---|---|---|---|---|---|---|---|
| cusum | event (primary) | 0.812 | [0.805, 0.819] | 0.812 | 0.771 | 0.548 | 2529 | 5601 |
| geometric | event (primary) | 0.834 | [0.826, 0.842] | 0.834 | 0.605 | 0.597 | 2529 | 5601 |
| goal_identity | event (primary) | 0.812 | [0.805, 0.819] | 0.812 | 0.771 | 0.548 | 2529 | 5601 |
| predictive | event (primary) | 0.838 | [0.829, 0.845] | 0.838 | 0.611 | 0.605 | 2529 | 5601 |
| successor_cosine | event (primary) | 0.822 | [0.813, 0.830] | 0.822 | 0.572 | 0.570 | 2529 | 5601 |
| value_based | event (primary) | 0.737 | [0.725, 0.747] | 0.737 | 0.591 | 0.545 | 2529 | 5601 |
| cusum | step | 0.908 | [0.898, 0.916] | 0.908 | 0.830 | 0.726 | 33744 | 343899 |
| geometric | step | 0.906 | [0.897, 0.914] | 0.906 | 0.761 | 0.699 | 33744 | 343899 |
| goal_identity | step | 0.906 | [0.896, 0.914] | 0.906 | 0.823 | 0.681 | 33744 | 343899 |
| predictive | step | 0.906 | [0.897, 0.914] | 0.906 | 0.762 | 0.701 | 33744 | 343899 |
| successor_cosine | step | 0.906 | [0.897, 0.915] | 0.906 | 0.768 | 0.709 | 33744 | 343899 |
| value_based | step | 0.837 | [0.821, 0.851] | 0.837 | 0.784 | 0.661 | 33744 | 343899 |

AUPRC definition: trapezoid over the (recall, precision) points of the tau grid; average_precision is empirical non-interpolated AP, sum_n (R_n - R_{n-1}) * P_n at each distinct detector score

### anchored_late (388714 steps, 8106 events)

| Detector | Unit | AUROC (rank) | AUROC 95% CI | AUROC (tau grid) | AUPRC | AP | #pos | #neg |
|---|---|---|---|---|---|---|---|---|
| cusum | event (primary) | 0.793 | [0.786, 0.799] | 0.793 | 0.794 | 0.591 | 3026 | 5080 |
| geometric | event (primary) | 0.814 | [0.805, 0.822] | 0.814 | 0.645 | 0.637 | 3026 | 5080 |
| goal_identity | event (primary) | 0.793 | [0.786, 0.799] | 0.793 | 0.794 | 0.591 | 3026 | 5080 |
| predictive | event (primary) | 0.817 | [0.807, 0.825] | 0.817 | 0.645 | 0.640 | 3026 | 5080 |
| successor_cosine | event (primary) | 0.807 | [0.797, 0.815] | 0.807 | 0.628 | 0.627 | 3026 | 5080 |
| value_based | event (primary) | 0.730 | [0.718, 0.740] | 0.730 | 0.696 | 0.632 | 3026 | 5080 |
| cusum | step | 0.898 | [0.888, 0.907] | 0.898 | 0.874 | 0.783 | 36932 | 351782 |
| geometric | step | 0.896 | [0.886, 0.905] | 0.896 | 0.825 | 0.745 | 36932 | 351782 |
| goal_identity | step | 0.896 | [0.886, 0.904] | 0.896 | 0.855 | 0.732 | 36932 | 351782 |
| predictive | step | 0.896 | [0.886, 0.905] | 0.896 | 0.825 | 0.745 | 36932 | 351782 |
| successor_cosine | step | 0.896 | [0.886, 0.905] | 0.896 | 0.827 | 0.749 | 36932 | 351782 |
| value_based | step | 0.836 | [0.821, 0.851] | 0.836 | 0.826 | 0.689 | 36932 | 351782 |

AUPRC definition: trapezoid over the (recall, precision) points of the tau grid; average_precision is empirical non-interpolated AP, sum_n (R_n - R_{n-1}) * P_n at each distinct detector score

### anchored_random (377856 steps, 8123 events)

| Detector | Unit | AUROC (rank) | AUROC 95% CI | AUROC (tau grid) | AUPRC | AP | #pos | #neg |
|---|---|---|---|---|---|---|---|---|
| cusum | event (primary) | 0.811 | [0.804, 0.817] | 0.811 | 0.774 | 0.552 | 2571 | 5552 |
| geometric | event (primary) | 0.834 | [0.825, 0.841] | 0.834 | 0.612 | 0.604 | 2571 | 5552 |
| goal_identity | event (primary) | 0.811 | [0.804, 0.817] | 0.811 | 0.774 | 0.552 | 2571 | 5552 |
| predictive | event (primary) | 0.837 | [0.829, 0.845] | 0.837 | 0.616 | 0.610 | 2571 | 5552 |
| successor_cosine | event (primary) | 0.822 | [0.813, 0.830] | 0.822 | 0.578 | 0.577 | 2571 | 5552 |
| value_based | event (primary) | 0.737 | [0.726, 0.748] | 0.737 | 0.594 | 0.546 | 2571 | 5552 |
| cusum | step | 0.906 | [0.896, 0.914] | 0.906 | 0.826 | 0.721 | 33226 | 344630 |
| geometric | step | 0.904 | [0.895, 0.912] | 0.904 | 0.763 | 0.698 | 33226 | 344630 |
| goal_identity | step | 0.904 | [0.894, 0.911] | 0.904 | 0.821 | 0.677 | 33226 | 344630 |
| predictive | step | 0.904 | [0.895, 0.912] | 0.904 | 0.765 | 0.701 | 33226 | 344630 |
| successor_cosine | step | 0.905 | [0.895, 0.912] | 0.905 | 0.769 | 0.707 | 33226 | 344630 |
| value_based | step | 0.833 | [0.817, 0.846] | 0.833 | 0.774 | 0.648 | 33226 | 344630 |

AUPRC definition: trapezoid over the (recall, precision) points of the tau grid; average_precision is empirical non-interpolated AP, sum_n (R_n - R_{n-1}) * P_n at each distinct detector score

### progress_conditioned (373179 steps, 7401 events)

| Detector | Unit | AUROC (rank) | AUROC 95% CI | AUROC (tau grid) | AUPRC | AP | #pos | #neg |
|---|---|---|---|---|---|---|---|---|
| cusum | event (primary) | 0.771 | [0.763, 0.778] | 0.771 | 0.162 | 0.511 | 2396 | 5005 |
| geometric | event (primary) | 0.814 | [0.806, 0.823] | 0.814 | 0.601 | 0.592 | 2396 | 5005 |
| goal_identity | event (primary) | 0.771 | [0.764, 0.778] | 0.771 | 0.662 | 0.511 | 2396 | 5005 |
| predictive | event (primary) | 0.819 | [0.810, 0.828] | 0.819 | 0.608 | 0.601 | 2396 | 5005 |
| successor_cosine | event (primary) | 0.790 | [0.779, 0.799] | 0.790 | 0.537 | 0.537 | 2396 | 5005 |
| value_based | event (primary) | 0.685 | [0.673, 0.697] | 0.685 | 0.515 | 0.478 | 2396 | 5005 |
| cusum | step | 0.879 | [0.868, 0.889] | 0.879 | 0.748 | 0.619 | 23826 | 349353 |
| geometric | step | 0.879 | [0.867, 0.889] | 0.879 | 0.689 | 0.611 | 23826 | 349353 |
| goal_identity | step | 0.877 | [0.866, 0.887] | 0.877 | 0.754 | 0.571 | 23826 | 349353 |
| predictive | step | 0.879 | [0.868, 0.889] | 0.879 | 0.698 | 0.623 | 23826 | 349353 |
| successor_cosine | step | 0.879 | [0.867, 0.889] | 0.879 | 0.681 | 0.610 | 23826 | 349353 |
| value_based | step | 0.797 | [0.778, 0.814] | 0.797 | 0.706 | 0.561 | 23826 | 349353 |

AUPRC definition: trapezoid over the (recall, precision) points of the tau grid; average_precision is empirical non-interpolated AP, sum_n (R_n - R_{n-1}) * P_n at each distinct detector score
