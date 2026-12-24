# Position: Toward a Computational Theory of Scientific Discovery

**When does better AI performance translate into a validated discovery?** The paper separates three questions. Can a system solve the target problem? When does a viable procedure become available? How long does validation take? The evidence shows why a forecast can improve on average and still get worse for the task that matters.

[Paper (30 pages)](manuscript/paper.pdf) · [Figure 1 (PDF)](manuscript/figures/joint_effects_main.pdf) · [Source](manuscript/paper.tex) · [Validation record](VALIDATION.md)

## What the evidence shows

Across 73 language models and two reasoning task families, adding the number of objects to a predictor based on three capability components reduced average error when both model and task families were held out. The seven-object results show where the gain came from.

| Held-out predictions | Cells | Capability alone | With object count |
|---|---:|---:|---:|
| All sizes | 438 | 0.0379 | 0.0285 |
| Seven objects, both tasks | 146 | 0.0392 | 0.0209 |
| ↳ Logical deduction | 73 | 0.0168 | 0.0180 |
| ↳ Shuffled-object tracking | 73 | 0.0616 | 0.0238 |

Lower mean squared error in predicted success rates is better. The last two rows partition the seven-object test. Tracking drove the pooled gain. Deduction worsened at the point estimate, and its refit interval includes zero. This exploratory comparison does not establish a universal measure of complexity. See [the source table](manuscript/figures/joint_main_comparison.tex), [scores](evidence/joint_holdout_2026-09-19_151855/results/scores.json) and [independent score checks](evidence/joint_holdout_2026-09-19_151855/results/independent_score_checks.json).

A second retrospective study found that the value of early observations depended on the success criterion and observation budget. Neither study validates future completion dates.

## Which version does this reproduce?

- **Repository** — The 2 October 2026 artifact reproduces the 30 September development draft. [Export provenance](EXPORT_PROVENANCE.json) distinguishes the source PDF from the bundled rebuild. The fixed build timestamp is unrelated to the revision date.
- **Named website paper** — This is the 4 October 2026 research revision. Its text matches that day's author-blinded draft apart from the first-page author block and footer. It revises the abstract and explanations while retaining the Figure 1 comparison above. Use the bundled PDF for exact wording and pagination when checking this artifact.
- **Workshop submission** — The accepted AgenticLS attachment is a separate earlier version. The repository retains the development draft's author placeholders. This public archive makes no anonymity guarantee.

## Reproduce the paper

From the repository root, verify the checkout before regenerating files. On Linux, `sha256sum -c SHA256SUMS` also works.

```sh
shasum -a 256 -c SHA256SUMS
```

**Offline build** with TeX Live and `latexmk` uses the included figures and tables. The output is `manuscript/build/paper.pdf`.

```sh
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper.tex
cd ..
```

**Full reproduction** uses Python 3.11 and the same TeX tools. Work in a disposable checkout because the build regenerates evidence, figures, tables and `manuscript/paper.pdf`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_sources.py
python scripts/build_paper.py
```

Installation and input retrieval require internet access. The calculations run locally on CPU without API keys. Allow about 200 MB excluding Python and TeX. If a checksum fails, recover the pinned source before continuing. [Release inventory](RELEASE_FILES.json) and [checksums](SHA256SUMS) cover the distributed files except the checksum list itself.

## Sources and reuse

- [ObsScaling](https://github.com/ryoungj/ObsScaling/tree/4d6e1e43fd2635d04654aa77d1df9d5266ea0382) supplies the bundled aggregate score subset under its Apache 2.0 terms.
- [Source records](SOURCE_DATA.json) pin the GOLLuM inputs. Raw tables and detailed outcome traces are excluded. Check the upstream dataset terms separately from the code license.
- [METR input records](METR_INPUTS.json) identify the historical inputs. Redistribution permission was unconfirmed, so the raw files are excluded.

Cite *Position: Toward a Computational Theory of Scientific Discovery*, 30 September 2026 development revision, 2 October 2026 reproducibility artifact, and the commit used. The existing [license](LICENSE) covers original reproduction code under MIT and manuscript prose and original figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party materials retain their own terms and attribution.
