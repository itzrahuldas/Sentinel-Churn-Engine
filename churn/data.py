"""Read the KKBox files and keep a sample of the members.

    python -m churn.data --raw data/raw --out data/sample --share 0.1

The files come from Kaggle and may not be passed on, so nothing in the folder data is ever committed.
"""

import argparse
import shutil
import string
from datetime import date
from pathlib import Path

import polars as pl

USER = pl.String
TRANSACTIONS = {
    "msno": USER, "payment_method_id": pl.Int32, "payment_plan_days": pl.Int32, "plan_list_price": pl.Int32,
    "actual_amount_paid": pl.Int32, "is_auto_renew": pl.Int8, "transaction_date": pl.Int32,
    "membership_expire_date": pl.Int32, "is_cancel": pl.Int8,
}  # fmt: skip
FIRST_DAY = date(2015, 1, 1)
LABELS = {"msno": USER, "is_churn": pl.Int8}
FILES = {
    "transactions.csv": TRANSACTIONS,
    "transactions_v2.csv": TRANSACTIONS,
    "train.csv": LABELS,
    "train_v2.csv": LABELS,
}
ID_LETTERS = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"  # the ids are random Base64 text


def unpack(raw: Path) -> None:
    """Unpack the .7z files that are not unpacked yet. Only the four expected files are written."""
    for name in FILES:
        target, archive = raw / name, raw / f"{name}.7z"
        if target.exists():
            continue
        if not archive.exists():
            raise SystemExit(f"{archive} is missing. The README says which files to download.")
        import py7zr

        folder = raw / f"{name}.unpacking"
        shutil.rmtree(folder, ignore_errors=True)
        with py7zr.SevenZipFile(archive) as packed:
            inside = [entry for entry in packed.getnames() if Path(entry).name == name]
            if len(inside) != 1:
                raise SystemExit(f"{archive} does not hold {name}")
            packed.extract(path=folder, targets=inside)
        (folder / inside[0]).rename(target)
        shutil.rmtree(folder)


def in_sample(share: float) -> pl.Expr:
    """Choose members by the first two letters of their random id, so that every file keeps the same people."""
    pairs = [first + second for second in ID_LETTERS for first in ID_LETTERS]
    return pl.col("msno").str.slice(0, 2).is_in(pairs[: round(share * len(pairs))])


def as_date(column: str) -> pl.Expr:
    """The data starts in 2015. Earlier dates like 1 January 1970 stand for "unknown" and become empty."""
    day = pl.col(column).cast(pl.String).str.to_date("%Y%m%d", strict=False)
    return pl.when(day >= FIRST_DAY).then(day).alias(column)


def read(path: Path, share: float) -> pl.DataFrame:
    frame = pl.scan_csv(path, schema=FILES[path.name]).filter(in_sample(share))
    dates = [name for name in ("transaction_date", "membership_expire_date") if name in FILES[path.name]]
    return frame.with_columns(as_date(name) for name in dates).collect(engine="streaming")


def make_sample(raw: Path, out: Path, share: float) -> dict[str, int]:
    """Write one file with all payments and one with KKBox's own labels."""
    unpack(raw)
    out.mkdir(parents=True, exist_ok=True)
    payments = pl.concat([read(raw / "transactions.csv", share), read(raw / "transactions_v2.csv", share)]).unique()
    payments = payments.filter(pl.col("transaction_date").is_not_null())
    labels = pl.concat([
        read(raw / "train.csv", share).with_columns(month=pl.date(2017, 2, 1)),
        read(raw / "train_v2.csv", share).with_columns(month=pl.date(2017, 3, 1)),
    ])  # fmt: skip
    for name, frame in {"payments": payments, "labels": labels}.items():
        frame.sort(frame.columns).write_parquet(out / f"{name}.parquet")
    return {
        "payments": payments.height,
        "members": payments["msno"].n_unique(),
        "payments without a usable end date": payments["membership_expire_date"].null_count(),
        "labels from KKBox": labels.height,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--share", type=float, default=0.1, help="share of the members to keep (default: 0.1)")
    options = parser.parse_args()
    for name, count in make_sample(options.raw, options.out, options.share).items():
        print(f"{count:>12,} {name}")


if __name__ == "__main__":
    main()
