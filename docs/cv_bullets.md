# CV bullets

Replace each `[placeholder]`. The other numbers come from this repository, on **synthetic** data. Keep
that word, because an interviewer will ask.

- Built a real-time fraud scoring service ([your role / course / personal project]) with FastAPI, PostgreSQL,
  Redis and XGBoost that gave identical features in training and live use across 489,245 replayed synthetic
  payments, with p95 latency of [your own measured p95] ms at 100 requests/s.
- Designed safe model replacement: silent testing beside the live model, six fixed promotion rules and a
  one-command rollback that took under 1 second. Covered by 239 automated tests and
  demonstrated with one Docker command at github.com/Naresheswar/DriftGuard.
- Compared four retraining strategies over 4.9 million held-back synthetic payments, 4 change scenarios
  and 5 seeds. Showed that a 12-week schedule cut cost by 34% against never retraining and beat my own alert-based
  design, then traced the gap to two specific design flaws. [What you did next]

Pick one of these if the job fits:

- Built a graph neural network (PyTorch Geometric) over customer and merchant links that raised PR-AUC from 0.83 to
  0.91 on synthetic validation data, and ruled out leakage by scrambling all future data with no change in any score.
- Moved scoring onto Kafka and Flink with no lost payments after 12 forced crashes in 60,000 synthetic payments,
  and found and fixed an offset bug that had lost decisions.
- Ran the service on Kubernetes with autoscaling and an ONNX model that matched the original on 1 million payments
  with no changed decisions.
