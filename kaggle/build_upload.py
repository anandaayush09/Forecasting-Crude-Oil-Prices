"""Build kaggle/oilfc-residual.zip: the code, data and script the Kaggle notebook needs.

    .venv/Scripts/python.exe kaggle/build_upload.py

Upload the zip as a Kaggle dataset named `oilfc-residual` (Datasets > New Dataset > upload the file),
then open notebooks/kaggle_transformer_residual.ipynb, kaggle_dl_addendum.ipynb, kaggle_dl_arch.ipynb kaggle_dl_pooled.ipynb or
kaggle_dl_long.ipynb in a Kaggle notebook with that dataset attached (a new version of the same dataset works for all of them).
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "oilfc-residual.zip"
FILES = [
    ROOT / "experiments" / "vol_residual_seq.py",
    ROOT / "experiments" / "vol_dl_addendum.py",
    ROOT / "experiments" / "vol_dl_arch.py",
    ROOT / "experiments" / "vol_dl_pooled.py",
    ROOT / "experiments" / "vol_dl_long.py",
    ROOT / "experiments" / "price_density.py",
    ROOT / "experiments" / "price_study_deep.py",
    *(
        ROOT / "results" / "price_study" / f"{a}_{h}d.csv"  # the origins of the deep price jobs
        for a in ("brent", "wti")
        for h in (1, 5, 22, 66, 130)
    ),
    ROOT / "results" / "dl_arch" / "hparams.json",
    ROOT / "data" / "processed" / "panel_daily.parquet",
    ROOT / "data" / "processed" / "panel_companions.parquet",
]

README = """oilfc-residual: code and data for notebooks/kaggle_transformer_residual.ipynb.
src/oilfc/        research code (pure Python; torch, pandas, scikit-learn, scipy needed; `arch` optional)
experiments/      vol_residual_seq.py, vol_dl_addendum.py, vol_dl_arch.py, vol_dl_pooled.py, vol_dl_long.py, price_density.py and price_study_deep.py (the experiments)
results/price_study/  the 10 origin-level price forecasts (price_study_deep.py takes its origins from them)
results/dl_arch/  hparams.json (tuned before 2012, read by vol_dl_arch.py)
data/processed/   panel_daily.parquet (Brent, WTI, OVX, VIX, ... with release-date alignment) and
                  panel_companions.parquet (the six Stage B companions and EVZ, dated at availability)
"""


def main():
    missing = [f for f in FILES if not f.exists()]
    assert not missing, f"missing: {missing} (run the data build first)"
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "src" / "oilfc").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
        for p in FILES:
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr("README.txt", README)
    names = zipfile.ZipFile(OUT).namelist()
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(names)} files)")


if __name__ == "__main__":
    main()
