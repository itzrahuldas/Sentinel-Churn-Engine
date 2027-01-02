"""Turn payments into one table per month: who is asked about, what was known, and who left.

Everything is seen from the last day before the month. On that day the company knows whose membership
ends in the coming month and wants to know who will leave. Nothing that happens later may be used.
"""

from datetime import date, timedelta

import polars as pl

GRACE_DAYS = 30  # KKBox's rule: a member has left when 30 days pass after the end without a new subscription
HISTORY_DAYS = 600  # the data starts in January 2015, so every month from September 2016 on can look back this far
CATEGORIES = ["payment_method"]
PLAN = ["payment_method_id", "payment_plan_days", "plan_list_price"]


def month_start(text: str) -> date:
    return date.fromisoformat(f"{text}-01")


def next_month(start: date) -> date:
    return (start + timedelta(days=32)).replace(day=1)


def in_order(payments: pl.DataFrame) -> pl.DataFrame:
    """Payments of each member in the order in which they count.

    On the same day, a cancellation comes after the payment for the same plan. A cancellation of another plan comes
    first, because this member changed the plan.
    """
    paid = pl.col("is_cancel") == 0
    place = pl.when(paid).then(1).when(paid.any().over("msno", "transaction_date", *PLAN)).then(2).otherwise(0)
    return payments.with_columns(place=place).sort("msno", "transaction_date", "place", "membership_expire_date").drop("place")


def known_before(payments: pl.DataFrame, start: date) -> pl.DataFrame:
    """The payments that the company can look at on the day before `start`."""
    return payments.filter(pl.col("transaction_date").is_between(start - timedelta(days=HISTORY_DAYS), start, closed="left"))


def ending_memberships(payments: pl.DataFrame, start: date) -> pl.DataFrame:
    """Members whose current membership, as known before `start`, ends in the month that begins then."""
    known = in_order(known_before(payments, start).filter(pl.col("membership_expire_date").is_not_null()))
    last = known.group_by("msno", maintain_order=True).last()
    return last.filter(pl.col("membership_expire_date").is_between(start, next_month(start), closed="left")).select(
        "msno", ends=pl.col("membership_expire_date")
    )


def left(payments: pl.DataFrame, start: date) -> pl.DataFrame:
    """Did the members leave? This follows the script with which KKBox made its own labels.

    The next payment that is no cancellation counts as the renewal. A member has left if it comes 30 days or more
    after the end, or never. A cancellation can move the end to an earlier day, but never to a later one.
    """
    asked = ending_memberships(payments, start)
    later = in_order(payments.filter(pl.col("transaction_date") >= start).join(asked, on="msno"))
    cancelled_to = pl.when(pl.col("is_cancel") == 1).then(pl.col("membership_expire_date"))
    later = later.with_columns(end_before=pl.min_horizontal("ends", cancelled_to.cum_min().forward_fill().shift(1).over("msno")))
    renewals = later.filter(pl.col("is_cancel") == 0).group_by("msno", maintain_order=True).first()
    waited = (pl.col("transaction_date") - pl.col("end_before")).dt.total_days()
    stayed = renewals.filter(waited < GRACE_DAYS).select("msno", stayed=pl.lit(True))
    return asked.join(stayed, on="msno", how="left").select("msno", churn=pl.col("stayed").is_null().cast(pl.Int8))


def days_since(column: str, start: date) -> pl.Expr:
    return (pl.lit(start) - pl.col(column)).dt.total_days()


def features(payments: pl.DataFrame, start: date) -> pl.DataFrame:
    """What the company knows about each member on the day before `start`, from the payments alone."""
    asked = ending_memberships(payments, start)
    known = in_order(known_before(payments, start).join(asked, on="msno"))
    known = known.with_columns(end_before=pl.col("membership_expire_date").forward_fill().shift(1).over("msno"))
    paid = pl.col("is_cancel") == 0
    gap = (pl.col("transaction_date") - pl.col("end_before")).dt.total_days()
    table = known.group_by("msno", maintain_order=True).agg(
        days_until_end=(pl.col("ends").last() - pl.lit(start)).dt.total_days(),
        days_since_last_payment=days_since("transaction_date", start).last(),
        days_since_first_payment=days_since("transaction_date", start).first(),
        plan_days=pl.col("payment_plan_days").last(),
        list_price=pl.col("plan_list_price").last(),
        paid_price=pl.col("actual_amount_paid").last(),
        discount=(pl.col("plan_list_price") - pl.col("actual_amount_paid")).last(),
        auto_renew=pl.col("is_auto_renew").last(),
        cancelled=pl.col("is_cancel").last(),
        payment_method=pl.col("payment_method_id").last().fill_null(-1),
        payments=paid.sum(),
        cancellations=(~paid).sum(),
        total_paid=pl.col("actual_amount_paid").sum(),
        auto_renew_share=pl.col("is_auto_renew").mean(),
        payment_methods=pl.col("payment_method_id").n_unique(),
        late_renewals=(paid & (gap > 0)).sum(),
        longest_break=gap.clip(lower_bound=0).max().fill_null(0),
    )
    return table.sort("msno")


def month_table(payments: pl.DataFrame, labels: pl.DataFrame, start: date) -> pl.DataFrame:
    """One row per member with a label: id, features, whether they left, and the month."""
    return features(payments, start).join(labels, on="msno", validate="1:1").with_columns(month=pl.lit(start))
