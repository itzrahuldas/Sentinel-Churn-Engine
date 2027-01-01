"""Turn payments into one table per month: who is asked about, what was known, and who left.

Everything is seen from the last day before the month. On that day the company knows whose membership
ends in the coming month and wants to know who will leave. Nothing that happens later may be used.
"""

from datetime import date, timedelta

import polars as pl

GRACE_DAYS = 30  # KKBox's rule: a member has left when 30 days pass after the end without a new subscription
CATEGORIES = ["payment_method", "city", "registered_via", "gender"]


def month_start(text: str) -> date:
    return date.fromisoformat(f"{text}-01")


def next_month(start: date) -> date:
    return (start + timedelta(days=32)).replace(day=1)


def in_order(payments: pl.DataFrame) -> pl.DataFrame:
    """Payments of each member in the order in which they count. On the same day, a cancellation comes last."""
    return payments.sort("msno", "transaction_date", "is_cancel", "membership_expire_date")


def ending_memberships(payments: pl.DataFrame, start: date) -> pl.DataFrame:
    """Members whose current membership, as known before `start`, ends in the month that begins then."""
    known = in_order(payments.filter(pl.col("transaction_date") < start))
    last = known.group_by("msno", maintain_order=True).last()
    return last.filter(pl.col("membership_expire_date").is_between(start, next_month(start), closed="left")).select(
        "msno", ends=pl.col("membership_expire_date")
    )


def left(payments: pl.DataFrame, start: date) -> pl.DataFrame:
    """Did the members leave? Follows each membership after `start` until it is renewed or 30 days have passed.

    A cancellation moves the end of the membership, so the 30 days are counted from the end that is valid
    when the next payment happens.
    """
    asked = ending_memberships(payments, start)
    later = in_order(payments.filter(pl.col("transaction_date") >= start).join(asked, on="msno"))
    later = later.with_columns(end_before=pl.col("membership_expire_date").shift(1).over("msno").fill_null(pl.col("ends")))
    waited = (pl.col("transaction_date") - pl.col("end_before")).dt.total_days()
    later = later.with_columns(
        number=pl.int_range(pl.len()).over("msno"),
        too_late=waited >= GRACE_DAYS,
        renewed=(pl.col("is_cancel") == 0) & (pl.col("membership_expire_date") > pl.col("end_before")),
    )
    first = later.group_by("msno").agg(
        gone=pl.col("number").filter(pl.col("too_late")).min(),
        back=pl.col("number").filter(pl.col("renewed") & ~pl.col("too_late")).min(),
    )
    stayed = pl.col("back").is_not_null() & (pl.col("gone").is_null() | (pl.col("back") < pl.col("gone")))
    return asked.join(first, on="msno", how="left").select("msno", churn=(~stayed).cast(pl.Int8))


def days_since(column: str, start: date) -> pl.Expr:
    return (pl.lit(start) - pl.col(column)).dt.total_days()


def features(payments: pl.DataFrame, members: pl.DataFrame, start: date) -> pl.DataFrame:
    """What the company knows about each member on the day before `start`."""
    asked = ending_memberships(payments, start)
    known = in_order(payments.filter(pl.col("transaction_date") < start).join(asked, on="msno"))
    known = known.with_columns(end_before=pl.col("membership_expire_date").shift(1).over("msno"))
    paid = pl.col("is_cancel") == 0
    gap = (pl.col("transaction_date") - pl.col("end_before")).dt.total_days()
    history = known.group_by("msno", maintain_order=True).agg(
        days_until_end=(pl.col("ends").last() - pl.lit(start)).dt.total_days(),
        days_since_last_payment=days_since("transaction_date", start).last(),
        days_since_first_payment=days_since("transaction_date", start).first(),
        plan_days=pl.col("payment_plan_days").last(),
        list_price=pl.col("plan_list_price").last(),
        paid_price=pl.col("actual_amount_paid").last(),
        discount=(pl.col("plan_list_price") - pl.col("actual_amount_paid")).last(),
        auto_renew=pl.col("is_auto_renew").last(),
        cancelled=pl.col("is_cancel").last(),
        payment_method=pl.col("payment_method_id").last(),
        payments=paid.sum(),
        cancellations=(~paid).sum(),
        total_paid=pl.col("actual_amount_paid").sum(),
        auto_renew_share=pl.col("is_auto_renew").mean(),
        payment_methods=pl.col("payment_method_id").n_unique(),
        late_renewals=(paid & (gap > 0)).sum(),
        longest_break=gap.clip(lower_bound=0).max().fill_null(0),
    )
    people = members.select(
        "msno",
        "city",
        "registered_via",
        "gender",
        age=pl.when(pl.col("bd").is_between(10, 90)).then(pl.col("bd")),  # the rest is nonsense like -7000 or 2015
        days_since_registration=days_since("registration_init_time", start),
    )
    table = history.join(people, on="msno", how="left").sort("msno")
    return table.with_columns(pl.col("gender").fill_null("unknown"), *(pl.col(name).fill_null(-1) for name in ("city", "registered_via")))


def month_table(payments: pl.DataFrame, members: pl.DataFrame, start: date) -> pl.DataFrame:
    """One row per member: id, month, features and whether they left."""
    table = features(payments, members, start).join(left(payments, start), on="msno", validate="1:1")
    return table.with_columns(month=pl.lit(start))
