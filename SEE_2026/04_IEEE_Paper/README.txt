Karnataka groundwater paper   |   Reproduction notes

Groundwater_Karnataka.pdf is the four-page review draft. The corresponding
LaTeX source uses IEEEtran in conference mode. To edit in Overleaf, upload
Groundwater_Karnataka.tex, IEEEtran.cls, performance.pdf and screen.pdf
as one project. Set the main document to Groundwater_Karnataka.tex.
Choose XeLaTeX. The source uses Times New Roman when installed and
TeX Gyre Termes as a fallback.
The PDF supplied here was built with Tectonic 0.17.0.

To rerun the comparison from the Project directory on the original machine,
use the main implementation directory without a number suffix.

cd SEE_2026/04_IEEE_Paper
../../Week4_Task4_Core_Implementation/.venv/bin/python evaluate.py ../../Week4_Task4_Core_Implementation > rerun.txt

The script requires the original local project tree. It imports the taluk
name normalizer and reads the clean well table, monthly rain table and
saved risk file. Input hashes and versions appear in results.txt. The
script does not retrain the historical Phase 1 pipeline. It refits the two
forecasting models, repeats the seed checks, and reconstructs the 177
risk scores and their classes from the archived indicators. The script
checks the reconstructed values against the saved results.

The output tuples give RMSE in metres, MAE in metres and R-squared.
'y' carries the origin reading forward. 'dry' and 'wet' refer to model
inputs without and with rainfall. Gain 1 compares persistence and the rain
model. Gain 2 compares trees without and with rain. The 2024 origin group
contains one pair, so its R-squared is undefined. Its forecast date is
May 5, 2024, and the target observation is dated August 25, 2024. The screened units are
shown by mean observation coordinates, without interpolation.

Before circulation, all authors should review the evidence, approve the
byline and all five email addresses, and check the target venue's instructions.
No conference or journal was selected. This draft has not been submitted,
accepted or published.

IEEE author resources
https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/
