# How do we decide which loans to invest in?

The reader page is `site/lending-club.html`. This file is the same essay. Charts on the page come from the graph reference. Section 6 uses `site/embeds/case-1.html`. Section 7 uses `site/embeds/case-2.html`.

A model can estimate whether a borrower will default. An investor has a different question: is the potential return worth the risk? This project follows that question from exploring the data to building a model and testing investment rules.

The analysis uses Lending Club loans issued from June 2007 to December 2011. It treats a loan that was charged off as a default and a fully paid loan as a non-default. The cleaned modelling sample contains 37,869 loans. The results below describe this historical sample under the stated assumptions; they are not forecasts or investment advice.

Imagine a bouncer deciding who can enter a club. Instead of judging by one detail, they consider several clues before making a decision. In loan default prediction, logistic regression does something similar: it examines an applicant’s income, existing debt and repayment history, giving each factor a weight based on patterns in past data. It then combines them to estimate a probability of default. If that probability is above the lender’s chosen threshold, the application can be flagged for further review. Like a bouncer, the model makes a judgement. It cannot know for certain what will happen.

The picture above ICE the data is `site/seagull.webp`.

## ICE the data: Visualisation

Before building a model, I explored how charge-offs varied across borrower and loan characteristics. For categorical features such as grade, homeownership, and delinquency history, as well as numerical features such as income, DTI and loan amount.

Graph 1 is `site/embeds/categories.html`. Y-axis: share charged off, in percent. Switch between grade, home ownership, and delinquency.

Graph 2 is `site/embeds/deciles.html`. Y-axis: share of loans charged off. The horizontal axis is the group average, in dollars for income and loan amount, and in percent for DTI.

There are only ten dots because loans are grouped by the selected feature to reduce overlap and make the pattern easier to see. Each dot represents a group of loans: its x-position is the group’s average income, DTI or loan amount, and its y-position is the percentage of loans in that group that were charged off.

Debt-to-income ratio (DTI) compares monthly debt obligations with monthly income. The cleaned sample of 37,869 loans is split into ten roughly equal-sized groups for each feature. A decile is one such group. The graph plots the mean within each group on its original scale.

## Why logistic regression?

The outcome is binary: was the loan charged off or fully paid?

An investor needs a probability, and that probability must stay between 0 and 1.

I began with income as the only predictor and compared a linear probability model with logistic regression. A straight line can predict probabilities below zero or above one. In this fit, it falls below zero at a sufficiently high income, around $600,000. Logistic regression instead applies the logistic function to a weighted score, keeping the predicted probability between 0 and 1. The income-only logistic model is logistic1.

Graph 3 is `site/figures/10-linear-logistic.png`. Y-axis: probability of default. Horizontal axis: annual income, in thousands of dollars.

Logistic regression is estimated using maximum likelihood: it chooses coefficients that make the observed pattern of repayments and charge-offs most likely under the model. A coefficient’s standard error describes its estimated sampling uncertainty. A p-value assesses how unusual the data’s test statistic would be if the coefficient were zero; it does not measure the size or practical importance of an effect.

## How do we find the best model?

The goal is not just to fit the loans already observed. A useful model should rank unseen loans reasonably well and support an investment decision.

I first compare simple models, then test whether a more flexible model adds enough information to justify its complexity.

### How do we pick variables and avoid overfitting?

logistic2 keeps income and adds loan term, Lending Club grade, and loan amount.

I then added features available when a loan is offered and fitted LASSO-regularised logistic regression with splines. Splines allow numerical relationships to curve; LASSO penalises coefficients and can shrink some to zero. This is supervised learning: the model uses known loan outcomes during training. The penalty was selected by five-fold cross-validation on the training set.

The split is 60% training, 20% validation, and 20% test. The validation set has 7,574 loans. On that set, logistic2 has an AUC of 0.685 and the LASSO model has an AUC of 0.697. A bootstrap interval for the difference runs from +0.006 to +0.019. A gradient-boosting model using the same features reaches about 0.697.

Graph 5 on the page is the notebook ROC for logistic2, `site/figures/06-roc-logistic2.png`. Y-axis: true positive rate. The notebook prints the AUC as 0.68. The saved figure is logistic2 alone. The validation comparison in the text is 0.685 for logistic2 and 0.697 for the LASSO model.

Extra columns, including purpose, location, and employment, raise validation AUC from 0.697 to 0.707. Those inputs cannot score a loan when they are missing, and they did not improve the return of the top 700 loans. The model I kept uses the inputs that are available when a loan is offered.

## What does optimisation mean in loan investment?

For starters, AUC ≠ profit.

AUC ranks every loan. The investment rule has a payoff. Here that payoff is flat: +$15 if the funded loan is repaid, and −$75 if it is charged off. If the predicted probability is calibrated, expected profit on one funded loan is positive when that probability is below about 16.7%.

Total profit(t) = 15 × n_repaid(t) − 75 × n_default(t)

Profit per candidate = total profit / 7,574

The best cutoff on the validation set is 16.25%. That rule funds 5,121 of the 7,574 loans. Total profit is $32,355, which is $4.27 per candidate loan. At a 5% cutoff, profit is about $0.66 per candidate. At 25%, it is about $3.30.

Graph 6 is `site/embeds/case-1.html`. Upper y-axis: number of validation loans. Lower y-axis: modelled profit per candidate loan, in dollars.

The peak is retrospective. It is the cutoff that did best on these validation loans under the stated payoff, not a forecast for the next loan.

## More P&L tryouts

The flat payoff is then replaced by each loan’s own scheduled return. If the instalment, the term, and the original amount are known, the modelled return when the loan is repaid is

r = instalment × term / original amount − 1

163 × 36 / 5,000 − 1 = 17.36%

These are modelled totals, not annualised returns. They leave out the timing of payments, early repayment, fees, and taxes. On a $1 stake, the loan earns r if it is paid and loses $0.60 if it is charged off.

### What happens if we invest in every loan?

Put $1 into each of the 7,574 validation loans. Of those, 1,098 were charged off. The modelled return is 11.04%: about $836.06 on $7,574.

The return-distribution histogram named in the graph reference was not saved as a notebook image, so it is not on the page.

### How much would collection costs reduce that return?

Suppose the investor also pays a collection cost. On a defaulted loan of size L, a $1 stake pays C / L. Each extra $1,000 of collection cost per defaulted whole loan lowers the return by about 2.17 percentage points. The return is 11.04% at C = 0, 8.87% at $1,000, and zero at about $5,086.91.

Graph 8 is `site/embeds/case-3.html`. Y-axis: mean return. Horizontal axis: collection cost C.

### Can the model help us select a smaller, more profitable portfolio?

Rank the validation loans by expected return, using logistic2’s probability and the modelled payoff, then score each portfolio with the observed outcomes. Return per dollar and total profit answer different questions. A small portfolio can show a high return on very little capital. A larger one can earn more dollars and still return less per dollar.

Graph 7 is `site/embeds/case-2.html`. Upper y-axis: modelled total return, in percent. Lower y-axis: modelled total profit, in dollars. The slider starts at 25 loans and moves in steps of 25.

At 700 loans the modelled return is 21.54%, a profit of $150.81 on $700. At 175 loans the return is 28.25%, or $49.43 on $175. Funding all 7,574 loans returns 11.04%.

The one-loan result is higher still, and it is not a recommendation. That loan was fully repaid. Adding the second-ranked loan, which was charged off, drops the two-loan return sharply. The slider does not show that one-loan point. The peak is visible only after the outcomes are known.

### How sensitive is the portfolio to the assumed loss on default?

The one-loan portfolio was fully repaid, so changing the assumed loss does not change its historical return. If that same loan had been charged off, a 60% loss would have been −$0.60.

Hold the 700 logistic2 loans fixed, and change only the assumed loss on a default. A further 10 percentage points of assumed loss reduces the modelled return by about 2.3 percentage points.

Portfolio return(ℓ) = (sum of repaid r − ℓ × n_default) / 700

Selection and the observed outcomes stay fixed in that calculation. If the assumed loss changed before the loans were ranked, the ranking itself could change.

The loss slider from graph reference section 10 is not a separate file yet, so this section is the equation and the prose.

## Takeaway

A better default model does not automatically mean a better investment. AUC ranks all loans. The investor cares about the selected portfolio, the returns, the losses, and the capital required.

Weighting higher-return loans more heavily in training left validation AUC at 0.697, and the top 700 loans returned about 24.0%, against about 24.6% for the unweighted LASSO. The lesson is to test on unseen data, state the payoff assumptions, and check how sensitive the result is when those assumptions change.
