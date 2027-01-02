# Sentinel-Churn-Engine

[![CI](https://github.com/itzrahuldas/Sentinel-Churn-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/itzrahuldas/Sentinel-Churn-Engine/actions/workflows/ci.yml)

Which members of a music streaming service will leave next month, and who should get an offer to stay? Trained and tested on real payments of [KKBox](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge).

**February 2017:** 88,546 members, 5.6% left

| | AUC | Precision | Recall | Offers per 1,000 members | Gain per 1,000 members |
|---|---:|---:|---:|---:|---:|
| Nobody leaves | 0.500 | none sent | 0% | 0 | 0 NTD |
| Simple rule | 0.787 | 30% | 67% | 124 | 1,716 NTD |
| Logistic regression | 0.829 | 46% | 36% | 44 | 1,852 NTD |
| XGBoost | 0.836 | 45% | 44% | 55 | 2,231 NTD |

**March 2017:** 86,675 members, 7.2% left

| | AUC | Precision | Recall | Offers per 1,000 members | Gain per 1,000 members |
|---|---:|---:|---:|---:|---:|
| Nobody leaves | 0.500 | none sent | 0% | 0 | 0 NTD |
| Simple rule | 0.798 | 39% | 68% | 127 | 3,719 NTD |
| Logistic regression | 0.831 | 58% | 36% | 45 | 2,866 NTD |
| XGBoost | 0.842 | 56% | 42% | 54 | 3,273 NTD |

"Gain" is an estimate [under my assumptions](#where-the-cut-off-comes-from). `python -m churn.run` prints the numbers on this page and saves all of them in [`reports/results.json`](reports/results.json). They come from a random 10 % of KKBox's members.

What I take from this:

- **XGBoost sorts members best.** Its lead over logistic regression is small, but unlikely to be chance: 0.003 to 0.011 in February and 0.008 to 0.014 in March (95 % intervals).
- **In money, it wins in February, but not in March.** There, a simple rule would have earned more: send an offer to everyone who cancelled or doesn't renew automatically.
- **Why: two ways to count leavers.** I train with labels made by KKBox's published rule, because the older months have no others. KKBox's own list, which the test uses, counts more people as leavers. In March the list says 7.2 %, the published rule 4.9 %, and the model expected 3.6 %. So the cut-off is too strict for that list. I don't know why the list differs from the rule.
- **The winner depends on the count.** Measured by the published rule, XGBoost earns the most in both months:

| Gain per 1,000 members, by the published rule | February | March |
|---|---:|---:|
| Simple rule | 22 NTD | 1,576 NTD |
| Logistic regression | 1,182 NTD | 1,711 NTD |
| XGBoost | 1,482 NTD | 2,081 NTD |

- **A better cut-off would not change much in March.** With the best one, which nobody can know in advance, logistic regression would have earned 3,893 NTD by KKBox's list, XGBoost 3,853 and the simple rule 3,719.
- **What I would try next:** send offers to a fixed share of the members instead of everyone above a fixed risk. That needs a new test month, because I have already seen these two.

## The question

It is the last day of a month. The company knows whose membership ends in the coming month. An offer can keep some of the leavers, but it costs money for everyone who gets one. So the model doesn't only have to sort people by risk. It also has to say where to stop.

**Who left:** a member has left when 30 days pass after the end of the membership without a new payment. That is KKBox's own rule. A cancellation alone doesn't count, because many people cancel to change their plan.

## How the test copies real life

| Months | Used for |
|---|---|
| September, October, November 2016 | training |
| December 2016 | choosing the cut-off, nothing else |
| January 2017 | nothing. On 31 January nobody can know yet who left in January, because that takes 30 days |
| February, March 2017 | the test, with the labels that KKBox made |

- **Nothing from the future.** Every feature uses only payments from before the month. A test removes all later payments and checks that no feature changes.
- **No personal data.** KKBox also offers age, gender and city. I don't use them: that file was written months after the test, and an offer shouldn't depend on someone's age or gender.
- **One cut-off.** It is chosen once, in December, and used unchanged in both test months.

## Where the cut-off comes from

An offer goes to everyone above the cut-off that earned the most in December, under these assumptions. They are mine, because KKBox doesn't publish such numbers:

- An offer costs 40 NTD (New Taiwan dollars) for everyone who gets one.
- It keeps 1 of 5 leavers.
- A member who stays pays 149 NTD a month for 6 more months.

So an offer pays off from a risk of about 22 % (40 / (0.2 × 149 × 6)). "Gain" means payments kept minus the cost of the offers. Music licences and other costs are not counted. The answer depends on them: if an offer keeps 3 of 10 leavers, the simple rule also earns the most in February (5,062 against 5,011 NTD). If it keeps only 1 of 10, offers are hardly worth sending (86 NTD at best). Other numbers need another cut-off. They are in the class `Money` in `churn/model.py`.

## Why does the model say that?

The app shows the reasons for single members as SHAP values. They say how much each fact moved the risk. This member is invented, because I may not show the data of real ones: a 30-day plan without automatic renewal, twice renewed a little late. Risk: 10 %.

| Fact | Effect on the risk (log-odds) |
|---|---:|
| doesn't renew automatically | +1.00 |
| payment method 38 | +0.46 |
| longest break so far: 5 days | -0.25 |
| 6 payments so far | -0.20 |
| last payment 20 days ago | -0.18 |

## Run it

You need Python 3.11 or newer.

```
git clone https://github.com/itzrahuldas/Sentinel-Churn-Engine.git
cd Sentinel-Churn-Engine
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux use `source .venv/bin/activate`.

**Without the real data:** this writes invented members in the same format and runs everything on them. The numbers mean nothing, but you can see how it works.

```
python tests/fake_kkbox.py data/fake
python -m churn.data --raw data/fake --out data/fake_sample --share 1
python -m churn.run --data data/fake_sample --report data/fake_sample/results.json --models data/fake_models
```

**With the real data:** accept the rules on the [data page](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data) and put these four files into `data/raw`: `train.csv.7z`, `train_v2.csv.7z`, `transactions.csv.7z` and `transactions_v2.csv.7z`.

```
python -m churn.data --share 0.1
python -m churn.run
streamlit run app.py
```

The first command keeps the same 10 % of the members in every file. The second trains, tests and writes `reports/results.json`. The app shows the results and the reasons for single members.

**Tests:**

```
pip install -r requirements-dev.txt
pytest
ruff check .
```

## What is in the repo

- `churn/data.py`: reads the KKBox files and draws the sample
- `churn/months.py`: who is asked about, who left, and what was known at the time
- `churn/model.py`: the four models, the cut-off and the scores
- `churn/run.py`: training, test and report
- `app.py`: the app
- `tests/`: tests, and the invented data

## Limits

- The data is from 2015 to 2017 and from one service.
- The labels for training are not the same as the labels for the test. Of the members who left by KKBox's list, only 70 % also left by its published rule in February, and 54 % in March. The data ends on 31 March, so the rule can't see every late renewal of that month.
- KKBox's list holds members that I don't ask about: 11,153 in February and 10,818 in March. Most of them had already paid again shortly before the month began. They leave more often (12.9 % and 23.1 %), and the test doesn't show how the models do on them. In March, 2,438 members that I ask about have no label.
- The listening logs (most of the 9 GB) are not used. They would probably help.
- The gain depends on my assumptions. No offer was ever sent, so nobody knows how many members it would really keep.
- SHAP values explain the model. They don't say why a person leaves.
- KKBox's data may not be passed on. So the repo holds neither the data nor the trained model.
