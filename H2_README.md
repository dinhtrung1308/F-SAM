# H2

[H2_REPORT.md](H2_REPORT.md) is the single consolidated report: hypothesis,
methods, both architecture results, combined figures, checkpoint provenance,
limitations and reproduction instructions.

Main data and audits are under `reports/h2/`. To rebuild the report and figures
from those saved measurements, without running inference or training:

```bash
conda activate fsam
bash run_h2.sh report
```
