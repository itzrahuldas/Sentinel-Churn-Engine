"""Write small invented files in KKBox's format, to try the program without the real data.

    python tests/fake_kkbox.py data/fake

The members are invented. Numbers that come out of these files say nothing about real customers.
"""

import csv
import random
import sys
from base64 import b64encode
from datetime import date, timedelta
from pathlib import Path

LAST_DAY = date(2017, 3, 31)  # the real data ends here too
OLD_FILE_ENDS = date(2017, 2, 28)
PAYMENT = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid", "is_auto_renew",
           "transaction_date", "membership_expire_date", "is_cancel"]  # fmt: skip


def number(day: date) -> str:
    return f"{day:%Y%m%d}"


def life_of_a_member(chance: random.Random, name: str) -> tuple[list[list], dict[str, int]]:
    """All payments of one member, and who really left in February and March 2017."""
    auto = chance.random() < 0.8
    method, price = chance.choice([41, 40, 38, 36]), chance.choice([149, 149, 99, 129])
    day = date(2015, 6, 1) + timedelta(days=chance.randint(0, 600))
    payments, left = [], {}
    while day <= date(2017, 5, 15):
        end = day + timedelta(days=30)
        payments.append([name, method, 30, price, price if chance.random() < 0.95 else 0, int(auto), number(day), number(end), 0])
        leaves = chance.random() < (0.02 if auto else 0.25) + (0.03 if price == 149 else 0)
        if leaves and auto:  # leaves by cancelling a few days before the end
            cancelled = end - timedelta(days=chance.randint(1, 12))
            end = cancelled + timedelta(days=1)
            payments.append([name, method, 30, price, 0, 1, number(cancelled), number(end), 1])
        for month, first, last in (("2017-02", date(2017, 2, 1), date(2017, 2, 28)), ("2017-03", date(2017, 3, 1), LAST_DAY)):
            if first <= end <= last:
                left[month] = int(leaves)
        if leaves and chance.random() < 0.6:
            break
        day = end + timedelta(days=chance.randint(35, 120) if leaves else 0 if auto else chance.randint(0, 9))
    return payments, left


def write(folder: Path, members: int = 3000, seed: int = 1) -> None:
    chance = random.Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    old, new, people, labels = [], [], [], {"2017-02": [], "2017-03": []}
    for _ in range(members):
        name = b64encode(chance.randbytes(32)).decode()
        payments, left = life_of_a_member(chance, name)
        for row in payments:
            if row[6] <= number(OLD_FILE_ENDS):
                old.append(row)
            elif row[6] <= number(LAST_DAY):
                new.append(row)
        for month, value in left.items():
            labels[month].append([name, value])
        if chance.random() < 0.9:  # the real file doesn't know every member either
            people.append([name, chance.randint(1, 22), chance.choice([0, 0, 25, 31, 47, 1030, -40]), chance.choice(["", "male", "female"]),
                           chance.choice([3, 4, 7, 9]), payments[0][6]])  # fmt: skip
    files = {
        "transactions.csv": (PAYMENT, old),
        "transactions_v2.csv": (PAYMENT, new),
        "members_v3.csv": (["msno", "city", "bd", "gender", "registered_via", "registration_init_time"], people),
        "train.csv": (["msno", "is_churn"], labels["2017-02"]),
        "train_v2.csv": (["msno", "is_churn"], labels["2017-03"]),
    }
    for name, (header, rows) in files.items():
        with (folder / name).open("w", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows([header, *rows])


if __name__ == "__main__":
    write(Path(sys.argv[1] if len(sys.argv) > 1 else "data/fake"))
