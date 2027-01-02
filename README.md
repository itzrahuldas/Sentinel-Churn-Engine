# Sentinel-Churn-Engine

[![CI](https://github.com/itzrahuldas/Sentinel-Churn-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/itzrahuldas/Sentinel-Churn-Engine/actions/workflows/ci.yml)

Which members of a music streaming service will leave next month, and who should get an offer to stay? Trained and tested on real payments of [KKBox](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge).

**The short answer:** XGBoost sorts the members by risk better than a simple rule, but that doesn't always earn more. In February XGBoost would have earned the most, in March the simple rule. So I would test both on a part of the members before choosing one, next to a group that gets no offer.

| | AUC, February | AUC, March | Gain, February | Gain, March |
|---|---:|---:|---:|---:|
| Simple rule | 0.787 | 0.798 | 1,716 NTD | 3,719 NTD |
| Logistic regression | 0.829 | 0.831 | 1,852 NTD | 2,866 NTD |
| XGBoost | 0.836 | 0.842 | 2,231 NTD | 3,273 NTD |

- **AUC** says how well the members are sorted by risk: 0.5 is a guess, 1 is perfect.
- **Gain** is what the offers would earn per 1,000 members, in New Taiwan dollars. It is an estimate [under my assumptions](#where-the-cut-off-comes-from).
- **The simple rule** sends an offer to everyone who cancelled or doesn't renew automatically. It only says yes or no.

**Why did the simple rule win in March?** XGBoost expected too few leavers, so it sent too few offers. It expected 3.6% to leave in March, and 7.2% left. In February the gap was smaller: 3.5% against 5.6%. One reason is that KKBox's list for the test counts more leavers than its published rule, and I had to train with that rule. By that rule, 4.9% left in March, so XGBoost was also too low on its own. [More about this](#all-results)

![The app. Above, a table with the results of all models. Below, one invented member with a risk of 9.7%, and bars for the reasons: no automatic renewal raises the risk the most](assets/app.png)

The app shows the results, and the reasons for single members. This member is invented, because KKBox's data may not be shown. You can open the app without any data: see [Run it](#run-it).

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

So an offer pays off from a risk of about 22% (40 / (0.2 × 149 × 6)). "Gain" means payments kept minus the cost of the offers. Music licences and other costs are not counted. The answer depends on them: if an offer keeps 3 of 10 leavers, the simple rule also earns the most in February (5,062 against 5,011 NTD). If it keeps only 1 of 10, offers are hardly worth sending (86 NTD at best). Other numbers need another cut-off. They are in the class `Money` in `churn/model.py`.

## Why does the model say that?

The app shows the reasons for single members as SHAP values. They say how much each fact moved the risk. The member in the picture above has a 30-day plan without automatic renewal and renewed 5 days late twice. The missing automatic renewal raises the risk the most. Payment method 38 raises it too. The data holds only the numbers of the payment methods, not their names, so I can't say why.

## All results

`python -m churn.run` prints the results and saves all numbers in [`reports/results.json`](reports/results.json). They come from a random 10% of KKBox's members.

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

What I take from this:

- **XGBoost sorts the members best.** Its lead over logistic regression is small, but unlikely to be chance: 0.003 to 0.011 in February and 0.008 to 0.014 in March (95% intervals).
- **With as many offers as the simple rule sends, all three find about the same number of leavers:**

| | Offers | Simple rule | Logistic regression | XGBoost |
|---|---:|---:|---:|---:|
| February | 11,014 | 3,314 | 3,357 | 3,347 |
| March | 11,023 | 4,269 | 4,270 | 4,224 |

- **So the strength of the models is at the top of the list.** They can send fewer offers and hit more often: in February 45% of XGBoost's offers went to leavers, and 30% of the simple rule's.
- **The winner depends on how leavers are counted.** The older months have no labels from KKBox, so I train with labels made by its published rule. KKBox's own list, which the test uses, counts more leavers: in March 7.2% instead of 4.9%. I don't know why they differ. Measured by the published rule, XGBoost earns the most in both months:

| Gain per 1,000 members, by the published rule | February | March |
|---|---:|---:|
| Simple rule | 22 NTD | 1,576 NTD |
| Logistic regression | 1,182 NTD | 1,711 NTD |
| XGBoost | 1,482 NTD | 2,081 NTD |

- **With the best cut-off, both models would have passed the simple rule in March, but only just:** 3,893 and 3,853 NTD against 3,719. Nobody can know that cut-off in advance.
- **What I would try next:** send offers to a fixed share of the members instead of everyone above a fixed risk. That needs a new test month, because I have already seen these two.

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

**Just look at it:** `streamlit run app.py` shows my results and the invented member. It needs no data.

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

The first command keeps the same 10% of the members in every file. The second trains, tests and writes `reports/results.json`. After that, the app also shows real members.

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
- The labels for training are not the same as the labels for the test. Of the members who left by KKBox's list, only 70% also left by its published rule in February, and 54% in March. The data ends on 31 March, so the rule can't see every late renewal of that month.
- KKBox's list holds members that I don't ask about: 11,153 in February and 10,818 in March. Most of them had already paid again shortly before the month began. They leave more often (12.9% and 23.1%), and the test doesn't show how the models do on them. In March, 2,438 members that I ask about have no label.
- The listening logs (most of the 9 GB) are not used. They would probably help.
- The gain depends on my assumptions. No offer was ever sent, so nobody knows how many members it would really keep.
- SHAP values explain the model. They don't say why a person leaves.
- KKBox's data may not be passed on. So the repo holds neither the data nor the trained model.
