# cancer-survival-prediction

Survival analysis for cancer outcomes built around the Cox proportional hazards
model and a small DeepSurv style network. The model learns a risk score per
subject from covariates, trains against the Cox partial likelihood, and is
evaluated with the concordance index.

## What is here

Survival data is different from ordinary regression because many subjects are
right censored. We do not observe when they failed, only that they were still
event free up to some point. The Cox model handles this by comparing each
subject who experienced the event against the set of subjects still at risk at
that moment, so censored subjects still contribute information about who
outlived whom.

The pieces:

* `src/data.py` generates synthetic right censored survival data. Event times
  come from an exponential distribution whose hazard depends on a linear
  combination of the covariates, so the data carries a known risk ordering that
  a good model should recover.
* `src/losses.py` implements the negative log Cox partial likelihood. It sorts
  subjects by descending time so each risk set becomes a prefix, then uses a
  stable cumulative log sum exp to compute the denominator for every event in
  one pass.
* `src/model.py` is `DeepSurv`, a feedforward network that maps covariates to a
  single scalar log risk. It is the neural generalization of the linear Cox
  predictor.
* `src/metrics.py` is the Harrell concordance index, the fraction of comparable
  subject pairs whose predicted risk ordering agrees with the observed survival
  ordering. A value of 0.5 is chance and 1.0 is a perfect ordering.
* `src/train.py` runs full batch gradient descent. The Cox loss couples every
  subject through shared risk sets, so full batch training keeps the objective
  well defined at each step.

## Install

```
pip install -r requirements.txt
```

## Run the tests

```
python -m pytest tests/ -q
```

The suite checks behavior, not just shapes. The concordance index returns 1.0 on
a perfectly ordered set and 0.0 on a reversed one. The Cox loss is compared
against a slow reference implementation, shown to be invariant to a constant
shift in risk, and shown to be lower for a correct ordering than a reversed one.
The training tests confirm the loss decreases over steps and that a trained model
reaches a concordance index well above chance on a held out split.

## What a run produced

On one local CPU run with 600 synthetic subjects and eight features, roughly
48 percent of subjects censored, the training loss fell from about 5.50 to about
4.27 over 300 steps. The trained network reached a concordance index near 0.77
on a held out test split. The oracle risk score built from the true generating
coefficients reached about 0.84 on the full set, which sets a ceiling for what
the learned model can recover. Your exact numbers will move a little with the
seed.

## Notes

The Cox partial likelihood is invariant to adding a constant to every risk
score, which is why the model needs no calibrated baseline hazard to be trained
or evaluated by concordance. If you want absolute survival curves rather than a
risk ranking you would add a Breslow estimator for the baseline hazard on top of
the learned risk scores.
