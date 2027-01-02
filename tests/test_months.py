"""Who is asked about, who left, and what was known at the time."""

from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from churn.months import HISTORY_DAYS, ending_memberships, features, left, month_start, next_month
from churn.run import CHOOSE, INVENTED_MEMBER, TRAIN

FEBRUARY = date(2017, 2, 1)
SCHEMA = {
    "msno": pl.String, "payment_method_id": pl.Int32, "payment_plan_days": pl.Int32, "plan_list_price": pl.Int32,
    "actual_amount_paid": pl.Int32, "is_auto_renew": pl.Int8, "transaction_date": pl.Date, "membership_expire_date": pl.Date, "is_cancel": pl.Int8,
}  # fmt: skip


def payments(*rows, name="a"):
    """Each row: day of the payment, new end of the membership, and optionally 1 for a cancellation."""
    return pl.DataFrame([(name, 41, 30, 149, 149, 1, row[0], row[1], row[2] if len(row) > 2 else 0) for row in rows], schema=SCHEMA, orient="row")


def churn(*later):
    """Did a member leave whose membership ends on 10 February, if these payments follow?"""
    return left(payments((date(2017, 1, 10), date(2017, 2, 10)), *later), FEBRUARY)["churn"].to_list()


def test_months():
    assert next_month(month_start("2016-12")) == date(2017, 1, 1) and next_month(FEBRUARY) == date(2017, 3, 1)


def test_only_memberships_that_end_in_the_month_are_asked_about():
    table = pl.concat([
        payments((date(2017, 1, 1), date(2017, 1, 31)), name="too early"),
        payments((date(2017, 1, 2), date(2017, 2, 1)), name="first day"),
        payments((date(2017, 1, 29), date(2017, 2, 28)), name="last day"),
        payments((date(2017, 1, 30), date(2017, 3, 1)), name="too late"),
        payments((date(2017, 2, 1), date(2017, 2, 20)), name="not known yet"),
        payments((date(2017, 1, 2), date(2017, 2, 5)), (date(2017, 1, 20), date(2017, 1, 21), 1), name="cancelled before"),
    ])  # fmt: skip
    assert sorted(ending_memberships(table, FEBRUARY)["msno"]) == ["first day", "last day"]


def test_a_member_without_another_payment_left():
    assert churn() == [1]


def test_a_renewal_before_the_end_or_within_30_days_counts():
    assert churn((date(2017, 2, 3), date(2017, 3, 10))) == [0]
    assert churn((date(2017, 2, 10) + timedelta(days=29), date(2017, 4, 10))) == [0]


def test_a_renewal_after_30_days_is_too_late():
    assert churn((date(2017, 2, 10) + timedelta(days=30), date(2017, 4, 11))) == [1]


def test_a_cancellation_is_no_renewal_and_moves_the_end():
    cancelled = (date(2017, 2, 3), date(2017, 2, 4), 1)
    assert churn(cancelled) == [1]
    assert churn(cancelled, (date(2017, 2, 25), date(2017, 3, 25))) == [0]  # changed the plan
    assert churn(cancelled, (date(2017, 3, 8), date(2017, 4, 8))) == [1]  # 32 days after the new end, 26 after the old one


def test_what_happens_after_a_renewal_does_not_matter():
    assert churn((date(2017, 2, 10), date(2017, 3, 10)), (date(2017, 2, 20), date(2017, 2, 21), 1)) == [0]


def test_any_payment_that_is_no_cancellation_is_a_renewal():
    """KKBox's script doesn't look at the new end date, and in the real data some are missing."""
    assert churn((date(2017, 2, 3), date(2017, 2, 10))) == [0]
    assert churn((date(2017, 2, 3), None)) == [0]


def test_a_cancellation_never_moves_the_end_to_a_later_day():
    late = (date(2017, 3, 1), date(2017, 3, 1), 1)
    assert churn(late, (date(2017, 3, 20), date(2017, 4, 20))) == [1]  # 38 days after the end, 19 after the cancellation


def test_changing_the_plan_is_no_cancellation():
    """The old plan is cancelled and a new one starts on the same day."""
    old = payments((date(2016, 12, 20), date(2017, 1, 19)), (date(2017, 1, 10), date(2017, 1, 10), 1))
    new = payments((date(2017, 1, 10), date(2017, 2, 9))).with_columns(payment_plan_days=pl.lit(31, dtype=pl.Int32))
    table = pl.concat([old, new])
    assert ending_memberships(table, FEBRUARY)["ends"].to_list() == [date(2017, 2, 9)]
    assert features(table, FEBRUARY)["cancelled"].to_list() == [0]


def test_cancelling_the_plan_that_was_just_paid_counts():
    table = payments((date(2017, 1, 31), date(2017, 2, 1), 1), (date(2017, 1, 31), date(2017, 3, 2)))
    assert ending_memberships(table, FEBRUARY)["ends"].to_list() == [date(2017, 2, 1)]


def test_kkbox_second_example():
    """From the description of the data: cancelled on 15 March, a new plan on 1 April. This member did not leave."""
    rows = [(date(2017, 1, 1), date(2017, 2, 28)), (date(2017, 2, 25), date(2017, 3, 30)),
            (date(2017, 3, 15), date(2017, 3, 16), 1), (date(2017, 4, 1), date(2017, 6, 30))]  # fmt: skip
    assert left(payments(*rows), date(2017, 3, 1))["churn"].to_list() == [0]


def test_features_of_one_member():
    table = payments(
        (date(2016, 12, 1), date(2016, 12, 31)),
        (date(2017, 1, 5), date(2017, 2, 4)),
        (date(2017, 1, 30), date(2017, 2, 2), 1),
    )
    row = features(table, FEBRUARY).row(0, named=True)
    assert (row["days_until_end"], row["days_since_last_payment"], row["days_since_first_payment"]) == (1, 2, 62)
    assert (row["payments"], row["cancellations"], row["cancelled"], row["late_renewals"], row["longest_break"]) == (2, 1, 1, 1, 5)


def test_the_invented_member_could_exist():
    """Six payments for 30 days each. Two of them came 5 days late."""
    days = [date(2016, 8, 5), date(2016, 9, 4), date(2016, 10, 9), date(2016, 11, 13), date(2016, 12, 13), date(2017, 1, 12)]
    table = payments(*[(day, day + timedelta(days=30)) for day in days]).with_columns(
        payment_method_id=pl.lit(38, pl.Int32), is_auto_renew=pl.lit(0, pl.Int8)
    )
    assert features(table, FEBRUARY).drop("msno").row(0, named=True) == INVENTED_MEMBER


def test_a_missing_end_date_changes_nothing():
    """1970 in the real file means unknown. It must not look like a break of 47 years, and the member must stay in."""
    unknown = [(date(2016, 12, 31), None), (date(2017, 1, 6), None)]
    table = payments((date(2016, 12, 1), date(2016, 12, 31)), unknown[0], (date(2017, 1, 5), date(2017, 2, 4)), unknown[1])
    row = features(table, FEBRUARY).row(0, named=True)
    assert (row["longest_break"], row["late_renewals"], row["days_until_end"]) == (5, 1, 3)


def test_only_600_days_are_looked_at():
    """Otherwise the later months would hold longer histories than any member had in training."""
    table = payments((date(2015, 1, 5), date(2015, 2, 5)), (date(2017, 1, 5), date(2017, 2, 4)))
    assert features(table, FEBRUARY)["days_since_first_payment"].to_list() == [27]
    assert FEBRUARY - timedelta(days=HISTORY_DAYS) > month_start(TRAIN[0]) - timedelta(days=HISTORY_DAYS) >= date(2015, 1, 1)


@pytest.mark.parametrize("month", ["2016-12", "2017-02"])
def test_the_future_changes_no_feature(frames, month):
    """The most important test here. Without it, a model can look perfect and be useless."""
    everything, _ = frames
    start = month_start(month)
    known = everything.filter(pl.col("transaction_date") < start)
    assert known.height < everything.height
    assert_frame_equal(features(everything, start), features(known, start))


def test_the_labels_for_the_cut_off_are_known_on_31_january(frames):
    """The cut-off is chosen on that day, so no label of December may depend on a payment from February or later."""
    everything, _ = frames
    start = month_start(CHOOSE)
    known = everything.filter(pl.col("transaction_date") < FEBRUARY)
    assert_frame_equal(left(everything, start).sort("msno"), left(known, start).sort("msno"))


def test_labels_follow_the_invented_truth(tables):
    data, checks = tables
    both = data["2017-02"]
    assert both.height > 1000 and (both["churn"] == both["churn_by_rule"]).mean() > 0.99
    assert checks["2017-02"]["their_leavers_who_left_by_rule"] > 0.95
    assert all(check["asked"] - check["without_their_label"] == data[month].height for month, check in checks.items())
