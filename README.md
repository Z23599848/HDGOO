# HDGOO

## Higher-Dimensional Geometric Origin of Gravity Hypothesis

**Ali Ganji · 13 December 2026 · Preliminary research note v0.1**

[Read the four-page PDF](paper/HDGOO.pdf) · [LaTeX entry point](paper/HDGOO.tex) · [Lean 4 proofs](HDGOO)

Can a sharp tip and a rounded surface produce different local signals under the same load? The paper compares a solid four-ball with a four-dimensional cone of equal mass and hypervolume.

At a cut depth of 1% of the ball radius and a cone half-angle of 45 degrees, the assumed uniform load gives a pressure ratio of about **2,807 to 1**. The linear model predicts the same ratio for the central acceleration gradients. Outside both contact regions, the model predicts **identical fields**.

The gravitational interpretation remains hypothetical. Static spatial bending alone does not produce the proposed acceleration law. The paper identifies the extra coupling and the limits of the small-slope approximation.

## Read and reproduce

| Module | Purpose |
| --- | --- |
| [Hypothesis](paper/sections/hypothesis.tex) | Embedding, loading and point contact |
| [Contact](paper/sections/contact.tex) | Matched volumes, diagram and pressure ratio |
| [Field](paper/sections/field.tex) | Interior and exterior solutions, validity range |
| [Tests](paper/sections/tests.tex) | Physical limitations, possible tests and proof index |
| [Geometry.lean](HDGOO/Geometry.lean) | Integer slice identities and radius ordering |
| [Pressure.lean](HDGOO/Pressure.lean) | Natural-number pressure ordering and unbounded squared-ratio samples |

Use Lean 4.19.0 with Lake (version pinned in lean-toolchain), GNU Make and a TeX Live installation with pdfLaTeX, AMS packages, booktabs, fancyhdr, geometry, hyperref and TikZ. Lean uses only the bundled standard library.

```sh
make proofs    # lake build
make paper     # two pdfLaTeX passes, then check the log
make           # both targets
```

The checked PDF is included for readers without TeX. Lean checks eight discrete statements. The real-valued limit, differential equations and physical interpretation are outside the formalisation.

## Mathematical writing standard

1. Put each new section in paper/sections and include it from the [entry point](paper/HDGOO.tex). Keep notation, numbering and typography in [standard.tex](paper/standard.tex).
2. Define the domain, units and boundary conditions before using a quantity. Distinguish a solid ball from its boundary, a cut from a contact patch, and an exact contact from a one-sided limit.
3. Use the assumption environment for physical inputs and proposition with proof for deductions. Label equations and refer to them with eqref. State which predictions could distinguish the model.
4. Give each formal statement a named Lean declaration and record its domain in the paper's proof index. Avoid proof placeholders and new axioms. Rebuild both targets and review the PDF before committing.

[Existing repository license](LICENSE)
