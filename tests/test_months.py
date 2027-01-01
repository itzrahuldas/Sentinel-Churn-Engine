"""Who is asked about, who left, and what was known at the time."""

from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from churn.months import ending_memberships, features, left, month_start, next_month

FEBRUARY = date(2017, 2, 1)
SCHEMA = {
    "msno": pl.String, "payment_method_id": pl.Int32, "payment_plan_days": pl.Int32, "plan_list_price": pl.Int32,
    "actual_amount_paid": pl.Int32, "is_auto_renew": pl.Int8, "transaction_date": pl.Date, "membership_expire_date": pl.Date, "is_cancel": pl.Int8,
}  # fmt: skip
MEMBERS = pl.DataFrame(
    {"msno": ["a"], "city": [5], "bd": [2015], "gender": ["male"], "registered_via": [7], "registration_init_time": [date(2016, 2, 1)]}
)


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
    row = features(table, MEMBERS, FEBRUARY).row(0, named=True)
    assert (row["days_until_end"], row["days_since_last_payment"], row["days_since_first_payment"]) == (1, 2, 62)
    assert (row["payments"], row["cancellations"], row["cancelled"], row["late_renewals"], row["longest_break"]) == (2, 1, 1, 1, 5)
    assert row["age"] is None and row["days_since_registration"] == 366 and row["city"] == 5


def test_a_member_without_personal_data_is_kept():
    row = features(payments((date(2017, 1, 10), date(2017, 2, 10)), name="b"), MEMBERS, FEBRUARY).row(0, named=True)
    assert (row["gender"], row["city"], row["age"]) == ("unknown", -1, None)


@pytest.mark.parametrize("month", ["2016-12", "2017-02"])
def test_the_future_changes_no_feature(frames, month):
    """The most important test here. Without it, a model can look perfect and be useless."""
    everything, members, _ = frames
    start = month_start(month)
    known = everything.filter(pl.col("transaction_date") < start)
    assert known.height < everything.height
    assert_frame_equal(features(everything, members, start), features(known, members, start))


def test_labels_follow_the_invented_truth(tables):
    _, checks = tables
    assert checks["members_with_both_labels"] > 500 and checks["labels_agree"] > 0.98
