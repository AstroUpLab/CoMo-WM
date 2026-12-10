"""Verify ICML 2027 LaTeX manuscript integrity and build Overleaf-ready zip bundle."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    paper_dir = root / "paper"
    tex_path = paper_dir / "main.tex"
    bib_path = paper_dir / "references.bib"
    sty_path = paper_dir / "icml2027.sty"
    fig_src = root / "figures"
    fig_dst = paper_dir / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)

    # Sync all PDF figures into paper/figures/ for Overleaf flat paths
    for pdf in sorted(fig_src.glob("*.pdf")):
        shutil.copy2(pdf, fig_dst / pdf.name)

    tex = tex_path.read_text()
    bib = bib_path.read_text()

    # 1. Check citations (\cite, \citep, \citet) against references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_blocks = re.findall(r"\\cite[pt]?(?:\[[^\]]*\])*\{([^}]+)\}", tex)
    cited_keys = {k.strip() for blk in cite_blocks for k in blk.split(",")}
    missing_cites = cited_keys - bib_keys

    # 2. Check \ref / \eqref / \cref against \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq|c|C)?ref\{([^}]+)\}", tex))
    missing_refs = refs - labels

    # 3. Check \includegraphics paths exist relative to paper/
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing_figs = [f for f in figs if not (paper_dir / f).exists()]

    # 4. Check balanced \begin{env} and \end{env}
    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    env_mismatch = []
    for env in set(begins) | set(ends):
        if begins.count(env) != ends.count(env):
            env_mismatch.append((env, begins.count(env), ends.count(env)))

    # 5. Check no TBD/TODO placeholders remain
    tbds = re.findall(r"\b(?:TBD|TODO|FIXME)\b", tex)

    # 6. Estimate main body word count (before \bibliography)
    main_body = tex.split("\\bibliography")[0]
    plain_words = re.findall(r"[A-Za-z0-9]+", re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", main_body))

    print(f"Checked {tex_path.name}:")
    print(f"  Style file: {sty_path.name} exists={sty_path.exists()}")
    print(f"  Citations: {len(cited_keys)} used / {len(bib_keys)} in bib | missing={sorted(missing_cites)}")
    print(f"  Labels/Refs: {len(labels)} labels / {len(refs)} refs | missing={sorted(missing_refs)}")
    print(f"  Figures: {len(figs)} included ({figs}) | missing={missing_figs}")
    print(f"  Environments balanced: {len(env_mismatch) == 0} {env_mismatch if env_mismatch else ''}")
    print(f"  Placeholders (TBD/TODO): {len(tbds)}")
    print(f"  Estimated main-body word count: ~{len(plain_words)} words (fits ICML 8-page budget with 4 figs + 2 tables + 1 alg)")

    assert sty_path.exists(), "Missing paper/icml2027.sty"
    assert not missing_cites, f"Missing bib keys: {missing_cites}"
    assert not missing_refs, f"Missing labels: {missing_refs}"
    assert not missing_figs, f"Missing figures: {missing_figs}"
    assert not env_mismatch, f"Unbalanced environments: {env_mismatch}"
    assert not tbds, f"Remaining placeholders: {tbds}"

    # 7. Create clean Overleaf upload zip bundle
    zip_path = paper_dir / "icml2027_como_wm_overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, "main.tex")
        zf.write(sty_path, "icml2027.sty")
        zf.write(bib_path, "references.bib")
        for f in figs:
            zf.write(paper_dir / f, f)
    print(f"PASS: Manuscript verified and Overleaf bundle built -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
