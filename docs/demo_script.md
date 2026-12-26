# Two-minute demo

**Before you start** (about 10 minutes the first time): run
`docker compose -f compose.demo.yaml up --build` and wait for `>> MODEL:` lines to appear. If your
WSL has no Docker bridge networking, use `compose.demo.hostnet.yaml`. Open
http://127.0.0.1:3000 (dashboard) and http://127.0.0.1:8000/docs (API). The demo uses generated
data, so say so.

| Time | Show | Say |
|---|---|---|
| 0:00 | Dashboard, top row | "DriftGuard scores card payments live. Fraudsters change their methods, and the true answer arrives a week late. So the question isn't only 'is the model good?' but 'when is it safe to replace it?'" |
| 0:20 | API page, send one payment to `/score` | "Every answer has a score, a decision, three reasons and the model version. Sending the same payment twice doesn't count it twice." |
| 0:40 | "Performance" table | "On 1 March the generated fraud changes completely. The ranking score falls from 0.95 to 0.06, but we only see that once labels arrive." |
| 1:00 | "Model history" panel | "The alert doesn't replace the model. It trains a challenger that scores silently. It is judged once, on fixed rules." |
| 1:20 | `why` column of the rejected and promoted rows | "The first challenger was rejected and the next one passed all six rules. Remember the rejected one." |
| 1:35 | Run the rollback command below, refresh the panel | "If it turns out to be bad, one command brings the old model back, without a restart." |
| 1:50 | Chart in `docs/experiment_report.md` | "Then I tested my own design on three years of held-back data, and a simple schedule beat it. That first rejection shows why: my calibration rule was too strict." |

Rollback command:

```
docker compose -f compose.demo.yaml exec api driftguard --config configs/demo.yaml rollback
```

**If you have another minute:** open http://127.0.0.1:8000/review. "People check the payments the model is least sure
about. In my simulation, 50 guided reviews a day tripled the ranking score of the next models compared with
random reviews. Checking the riskiest payments first did even better, which surprised me."
