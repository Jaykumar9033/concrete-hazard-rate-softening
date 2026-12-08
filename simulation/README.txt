Supplementary material: code and data

Every number, table and figure of the manuscript is computed by the Python scripts in code/ from the
stored results in code/output/ (JSON) and the test curves in data/.

  cd code
  python3 make_figures.py      # figures and table bodies
  python3 text_numbers.py      # all numbers quoted in the text (tables/numbers.tex)

Main scripts: hazardlaws.py (laws, hazard rate, zeta), verify_theory.py (closed-form checks), bar1d.py
(1D bar), beam2d.py (2D crack band), studies2d.py (prisms), exp_hoover.py and fit2.py (Hoover-Bazant beams),
greg_extract.py, greg_runs.py, greg_fit.py and greg_robust.py (Gregoire et al. curves), measured_zeta.py.
Requirements: Python 3 with numpy, scipy and matplotlib.
