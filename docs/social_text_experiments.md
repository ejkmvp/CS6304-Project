# Intraday stock forecasting with social text

Signed premarket moves reported in tweets improved forecasts of the first regular-session candle's close. On July–December 2019, parsing the direction and percentage reduced MAE from 80.41 to 75.33 basis points, a 6.3% reduction over the quote-count control. The broader continuous intraday experiments found little evidence that pooled tweet content improves return or range forecasts once market history and tweet activity are available.

## Data and comparison

The export covers AAPL, AMZN, GOOG, MSFT, and TSLA with 31,166 training windows in 2018, 15,500 validation windows from January to June 2019, and 15,820 test windows from July to December 2019. Each window uses 24 completed market bars, aligned tweets, and the current session's preceding off-hours bin. Tweets enter a bin by availability time and each target is the next regular-session candle. The POC uses the local SQLite store and a checksummed dataset export. [Dataset manifest](../artifacts/dataset/manifest.json)

The original model uses Kronos-small with frozen tokenizer and backbone weights, LoRA on market attention queries and values, and a gated late fusion block. Its training objective is next-candle coarse and fine token cross-entropy. Decoded close-to-close return MAE, equal-weighted by stock, measures a separate forecasting outcome. [Training and evaluation](../README.md)

## Earlier experiments

Initial tuning varied the number of epochs, batch size, LoRA rank and alpha, and learning rate. At batch 32 and learning rate 0.0001, the market-only arm reached validation CE 2.9196 with rank 8 and alpha 16, and 2.9112 with rank 16 and alpha 32. With rank 16 and alpha 32, raising the learning rate to 0.0002 reached 2.8982. A batch-64 trial used alpha 16 with rank 16 and gave 2.9301, so batch and scaling effects were mixed in that comparison. [Training runs](../artifacts/runs/)

The table uses the best validation-CE checkpoint for each arm at seed 42. These runs used batch 32, rank 16, alpha 32, and learning rate 0.0002. The two capped pooling arms used a separately signed export with the same forecast windows.

| Arm | Pooled input | Validation CE | Validation return MAE (bp) | Test CE | Test return MAE (bp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Market | Market history | 2.89815 | 18.4248 | 2.93147 | 15.6136 |
| Activity | Tweet presence, count, bin type and timing | 2.87950 | 18.4671 | 2.91693 | 15.5897 |
| Mean FinBERT | Activity and mean frozen CLS vector | 2.88067 | 18.4529 | 2.91552 | 15.5767 |
| Capped uniform | Activity and up to eight recent tweets averaged uniformly | 2.88179 | 18.4338 | 2.91571 | 15.6072 |
| Capped learned | Activity and market-conditioned weights on the same tweets | 2.88081 | 18.4602 | 2.91555 | 15.6013 |
| FinBERT sentiment | Activity and five bin-level sentiment statistics | 2.87965 | 18.4540 | 2.91780 | 15.5868 |
| TF–IDF/SVD | Activity and 128 lexical components fitted on training tweets | 2.88634 | 18.4274 | — | — |
| Zero return | Last close carried forward | — | 17.3460 | — | 14.6327 |

The activity arm improved candle token loss relative to market-only. That comparison changes both the inputs and architecture. The activity control shares the fusion block with the mean FinBERT, sentiment, and TF–IDF arms, making it the relevant comparison for adding text. The TF–IDF checkpoint was selected at epoch 6 and stopped after epoch 8. Its 0.040 bp validation MAE reduction versus activity had a paired trading-week bootstrap interval of −0.083 to +0.005 bp. [TF–IDF validation metrics](../artifacts/runs/20261206T001034Z-tfidf-s42-de52b9/metrics-validation-0d3cad023181.json)

Linear probes trained directly on close-to-close MAE from frozen market-only and mean-FinBERT checkpoints reached 17.3510 and 17.3516 bp on validation. Both were close to the 17.3460 bp zero-return control. These probes consumed each checkpoint's final hidden state. [Return probes](../artifacts/runs/return-probes/)

The TF–IDF text swap matched 15,682 of 15,910 populated validation bins to donors from an earlier day for the same stock, local time, bin type and duration, and similar tweet count. Across 15,500 paired forecasts, one swap seed increased token CE by 0.00013 and return MAE by 0.00037 bp. This probes timing of the pooled vectors within the trained model. [Text-swap report](../artifacts/runs/20261206T001034Z-tfidf-s42-de52b9/text-swap-metrics-best-validation-0d3cad023181-s42.json)

## Criteria for the next experiments

The primary price target is the next bar's signed close-to-close return. A secondary target is the size of the next bar's high-low range, measured as `(high − low) / previous close` in basis points. A gain on the range target is evidence about the size of the next move. The signed-return and candle-token conclusions are assessed separately. Research on intraday Twitter activity and volatility motivates the range target, while prior work on company news motivates explicit event categories. [Intraday volatility study](https://www.sciencedirect.com/science/article/pii/S0378426618302115) · [Company news study](https://onlinelibrary.wiley.com/doi/10.1111/jbfa.12086)

Train all fitted transformations and models on 2018. Develop and select on January–June 2019, then score a fixed candidate on July–December 2019 as chronological confirmation. The earlier Kronos arms already have results on that period. Keep the forecast origins, market covariates, activity covariates, model family, and training split matched when adding text. A content effect needs a validation gain over market plus activity, a gain over matched earlier-day text, and confirmation in the later period. Resample entire trading weeks across all stocks for paired uncertainty. Report the result for each outcome and disclose any concentration in individual stocks or weeks.

Use these sequence-of-evidence tests:

1. Fit models directly to return and range using the stored FinBERT sentiment summaries. This checks whether the text statistics help when the training loss targets a specific outcome.
2. Replace generic sentiment summaries with frequencies of recognizable events, such as earnings, guidance changes, analyst actions, and other company news. Use recent windows and include category shares so the features describe what was discussed.
3. Try supervised lexical features if fixed summaries miss the signal. Fit the text-to-target relation on training windows, control for direct price and count inputs, and use timing swaps to test whether the extra accuracy depends on aligned words.

Keep the original Kronos arms available as reference points. A reproducible content effect in a direct forecaster can motivate a matched Kronos fusion test with the same features.

## Experiment 1 Direct forecasts with FinBERT sentiment

Both models used the same 2018 training windows, five-stock controls, time of day, and causal summaries of price ranges, candle bodies, trading volume, and tweet activity. The text arm added the existing FinBERT sentiment statistics from the current bin, recent hour, recent four hours, and off-hours bin. Small gradient-boosted trees were fitted directly to returns and to log-transformed ranges with absolute loss. The aligned and borrowed-text passes shared the fitted text model. The borrowed pass averages absolute errors over swap seeds 42, 43, and 44.

```powershell
python -m kronos_poc study-text --text-features sentiment --split validation
```

| Target | Activity MAE (bp) | Aligned text MAE (bp) | Borrowed text MAE (bp) | Aligned minus activity, 95% interval (bp) | Aligned minus borrowed, 95% interval (bp) |
| --- | ---: | ---: | ---: | --- | --- |
| Signed return | 17.3478 | 17.3468 | 17.3442 | −0.0010 [−0.0086, 0.0074] | +0.0026 [−0.0021, 0.0079] |
| High-low range | 9.8050 | 9.8206 | 9.8257 | +0.0155 [−0.0053, 0.0354] | −0.0051 [−0.0153, 0.0044] |

The matched activity forecast, the aligned sentiment forecast, and zero return all had about 17.35 bp signed-return error. Sentiment slightly worsened range MAE relative to activity. Both timing intervals include zero. Fitting the specific targets directly gave little evidence that generic sentiment adds forecast value in this setup. The next experiment uses the subject of a tweet as a feature. [Metrics and paired effects](../artifacts/runs/content-study/20261207T165701Z-sentiment-validation-fb75db/metrics.json)

## Experiment 2 Event mentions in the same forecast windows

Use 17 phrase categories to distinguish discussion of earnings, guidance, upgrades and downgrades, mergers, regulation, products, management, macroeconomic news, rumors, price moves, and options. The features represent the share of posts mentioning each category. One post can match multiple categories. The pipeline assigns posts by availability time, checks tweet counts against the export, and standardizes features using populated training bins. Treat matches as mentions, since the text can discuss a rumor, expectation, or prior event.

```powershell
python -m kronos_poc prepare-events
python -m kronos_poc study-text --text-features events --split validation
```

| Target | Activity MAE (bp) | Aligned text MAE (bp) | Borrowed text MAE (bp) | Aligned minus activity, 95% interval (bp) | Aligned minus borrowed, 95% interval (bp) |
| --- | ---: | ---: | ---: | --- | --- |
| Signed return | 17.3478 | 17.3603 | 17.3566 | +0.0125 [−0.0029, 0.0291] | +0.0038 [−0.0070, 0.0151] |
| High-low range | 9.8050 | 9.8205 | 9.8217 | +0.0155 [−0.0007, 0.0308] | −0.0011 [−0.0089, 0.0074] |

Event shares worsened point estimates for both targets. All five stocks had slightly higher range MAE with the event features, and swapping the timing made little difference. The fixed phrase categories and a joint tree model offered no validation advantage. Test a supervised estimate from a wider vocabulary while holding the activity forecast fixed. [Metrics and paired effects](../artifacts/runs/content-study/20261207T170212Z-events-validation-63869b/metrics.json)

## Experiment 3 Sparse lexical corrections to activity forecasts

Keep unigrams and bigrams from the latest in-session hour. Hash these into a fixed sparse representation, count each phrase at most once per post, and pool phrase frequency by tweet count. Exclude cashtags, cleaned user and URL placeholders, and standalone numbers. Train the market-and-activity model on expanding blocks within 2018 to obtain chronological training predictions. Fit a regularized linear correction to the resulting return and log-range residuals. At scoring time the same final activity prediction anchors both the aligned and borrowed-text correction.

```powershell
python -m kronos_poc prepare-lexical
python -m kronos_poc study-text --text-features lexical --split validation
```

| Target | Activity MAE (bp) | Aligned text MAE (bp) | Borrowed text MAE (bp) | Aligned minus activity, 95% interval (bp) | Aligned minus borrowed, 95% interval (bp) |
| --- | ---: | ---: | ---: | --- | --- |
| Signed return | 17.3478 | 17.4219 | 17.4159 | +0.0741 [0.0538, 0.0959] | +0.0060 [−0.0224, 0.0349] |
| High-low range | 9.8050 | 9.8739 | 9.8708 | +0.0689 [0.0522, 0.0845] | +0.0031 [−0.0095, 0.0161] |

The sparse correction worsened validation error on every stock for both targets. Its alignment effects were small and uncertain, despite matching 14,410 of the 14,587 populated bins in the recent-hour windows. This is evidence against a useful broad lexical correction at this horizon. A more targeted test can use facts that tweets explicitly report before the first regular-session candle. [Metrics and paired effects](../artifacts/runs/content-study/20261207T170625Z-lexical-validation-1b9a51/metrics.json)

## Experiment 4 Quoted premarket moves for the opening candle

The 2018 archive contains tweets that explicitly report company-specific percentage moves during premarket trading. Use the median signed percentage from matching tweets in the two hours strictly before the opening bell. Require a single company cashtag, a premarket reference, and a nearby signed price move. Predict the first regular-session candle's close relative to the previous regular-session close. This opening-price forecast includes the overnight gap and uses a different origin from the continuous intraday forecasts.

Compare market history plus raw tweet activity, the same inputs plus the number of matching quote posts, a forecast using the signed percentages, and a placebo that borrows percentages from comparable earlier days while preserving the current quote count. Score all openings equally by stock and also report the windows with a matching quote. Freeze the parser and calibrate the quote correction on 2018 only. Require lower validation error than both the quote-count control and the borrowed-quote placebo before checking the later period.

```powershell
python -m kronos_poc prepare-opening-quotes
python -m kronos_poc study-opening-quotes --split validation
```

Validation used 620 opening forecasts, with signed reports in 39 windows. The correction weight was 0.8384, fitted on walk-forward predictions from 2018. Aligned text scored **84.60 bp** MAE against **95.94 bp** for the quote-count control and **93.30 bp** for borrowed quotes. The paired text-minus-control intervals were **−11.34 bp [−17.60, −6.14]** and **−8.70 bp [−14.32, −4.05]**, respectively. Every stock improved over the quote-count control. The raw-activity and quote-count trees made the same predictions in this run. Flipping the reported sign while retaining each quote's magnitude, counts, and timestamp raised error to 111.25 bp. The earlier-day placebo could replace 23 of the 39 quoted windows and its degradation was concentrated in TSLA.

The validation result meets the stated gate. Use the same prepared features, 2018 calibration, models, and placebo seeds for one chronological confirmation on July–December 2019. [Validation report](../artifacts/runs/content-study/20261207T171131Z-opening-quotes-validation-64b872/metrics.json)

### Chronological confirmation

```powershell
python -m kronos_poc study-opening-quotes --split test
```

| Opening forecast | Jan–Jun 2019 MAE (bp) | Jul–Dec 2019 MAE (bp) |
| --- | ---: | ---: |
| Zero return | 96.90 | 80.57 |
| Market history and tweet activity | 95.94 | 80.41 |
| Market history, activity, and quote count | 95.94 | 80.41 |
| Borrowed signed percentage | 93.30 | 81.55 |
| Reversed sign, original magnitude | 111.25 | 86.82 |
| Correctly timed signed percentage | **84.60** | **75.33** |

The later period contains 640 forecasts. Aligned quotes reduced MAE by **5.08 bp** relative to the quote-count control (paired 95% trading-week interval **−9.17 to −2.01 bp**) and by **6.22 bp** relative to borrowed quotes (**−11.98 to −1.73 bp**). The sign-reversal comparison changed only the direction of the quoted move and made the forecast 11.49 bp worse. The result also beat zero return by 5.25 bp. The fitted correction weight stayed at 0.8384. [Test report](../artifacts/runs/content-study/20261207T171217Z-opening-quotes-test-895ee3/metrics.json)

Quotes were available in 22 of 640 test windows (3.4%), and donors could replace 13 of the 22 quoted windows. On those 22 forecasts, equal-stock MAE fell from 160.84 to 76.35 bp. Four stocks improved over quote count on the full test set. TSLA accounted for 76% of the equal-stock gain. The average reduction across the other four stocks was 1.50 bp. [Paired test predictions](../artifacts/runs/content-study/20261207T171217Z-opening-quotes-test-895ee3/predictions.csv)

## Interpretation and follow-up

The opening model extracts a specific market observation conveyed in the text. A statement that shares are down by a given percentage is materially different from one reporting the same percentage up. The direction-reversal and earlier-day controls support that interpretation while preserving the actual activity at the forecast time. The forecast is made at 9:30 New York time for the 9:45 close using tweets available before 9:30 and completed regular-session bars through the previous close. The return target includes the overnight move. On quoted test windows, the extracted percentage correlated 0.994 with the opening gap and 0.970 with the first candle's close relative to the prior close. The gains primarily reflect information about price discovery already underway before the bell.

### Opening price diagnostic

The 9:30–9:45 candle begins at the regular-session open. The scored return starts at the previous regular-session close, so it combines the overnight gap with the movement after the open. A tweet reporting a premarket move supplies a direct observation about the gap before the opening print becomes available.

Using the observed open as the forecast for the 9:45 close leaves only the post-open price change as error. With the same previous-close denominator and equal-stock weights, this diagnostic scored **41.86 bp** on all 640 test windows and **61.92 bp** on the 22 quoted windows. The corresponding quote-based pre-open forecasts scored 75.33 and 76.35 bp. The opening-price diagnostic uses the opening print, which becomes available after the pre-open text collection cutoff. It shows how much of the original forecast target can be explained by observing the realized opening gap. [Paired test predictions](../artifacts/runs/content-study/20261207T171217Z-opening-quotes-test-895ee3/predictions.csv)

The evidence supports extracting an already reported price observation from tweet text. To test forward prediction after the opening print, give both arms that price and predict the 9:45 close relative to it, with zero post-open return as a control. To test the pre-open forecast using the same information horizon, add the latest eligible premarket price to both arms.

## Experiment 5 Opening forecasts with an extended-hours price control

The archived bars include extended-hours observations. Give both forecasts the latest completed bar and summaries of the prices and trading activity in the two hours before the open. Treat the latest completed bar as available at its end time. Fit both forecasters on 2018 and evaluate the same 2019 openings used in Experiment 4.

The pre-open task forecasts the 9:45 close relative to the previous regular close. First carry forward the latest premarket close, then fit a market-and-activity correction to that price. Test whether the signed quote adds value to the corrected forecast. The post-open task gives each model the actual opening print and forecasts the 9:45 close relative to that print. For that task the tweet feature is the difference between the quoted move and the observed opening gap. Both tasks preserve quote count when swapping values with earlier matched days.

```powershell
python -m kronos_poc study-opening-controls --split validation
python -m kronos_poc study-opening-controls --split test
```

| Task and period | Carry latest price MAE (bp) | Market, activity and quote count MAE (bp) | With signed quote MAE (bp) |
| --- | ---: | ---: | ---: |
| Pre-open, validation | 49.156 | 48.901 | 48.901 |
| Pre-open, test | 42.139 | 42.402 | 42.402 |
| Post-open, validation | 48.798 | 48.891 | 48.905 |
| Post-open, test | 41.848 | 42.160 | 42.161 |

Premarket bars were available for 619 of 620 validation and 637 of 640 test openings. The pre-open calibration fitted a quote weight of zero once the market forecast had an extended-hours price anchor. In the post-open test, adding the signed quote discrepancy changed MAE by +0.00081 bp, with a paired weekly 95% interval of −0.0061 to +0.0076 bp. Zero post-open return was slightly better than both fitted arms. The quote extracted useful price information for a regular-hours-only benchmark in Experiment 4. Here the price feed supplied that information directly. [Validation report](../artifacts/runs/content-study/20261207T181218Z-opening-controls-validation-690d66/metrics.json) · [Test report](../artifacts/runs/content-study/20261207T181222Z-opening-controls-test-d2dff7/metrics.json)

## Experiment 6 Changes in discussion topics

Compare the wording in a bin with up to five distinct earlier bins for the same stock, same local end time, bin type and duration, and similar tweet counts. Only earlier days within 28 calendar days qualify. Use sparse word and phrase vectors to measure average and closest lexical similarity. Add changes in each of the 17 event mention rates relative to those earlier bins. Give both models the size of the reference set as an activity covariate. Test the aligned features against the market-and-activity forecast and earlier-day borrowed feature values on the same regular-session windows. [Research on news novelty](https://doi.org/10.1093/rfs/hhq141)

Score next-bar signed return and high-low range as before. Also score next-bar exchange trading volume using absolute error in log(1 + shares). Market trading volume is a separate OHLCVA outcome from social post counts, which both models already receive. [Research on media text and trading volume](https://doi.org/10.1111/j.1540-6261.2007.01232.x)

```powershell
python -m kronos_poc prepare-novelty
python -m kronos_poc study-text --text-features novelty --split validation
```

| Outcome | Activity MAE | Aligned novelty MAE | Borrowed novelty MAE |
| --- | ---: | ---: | ---: |
| Signed return (bp) | 17.3458 | 17.3586 | 17.3590 |
| High-low range (bp) | 9.8049 | 9.8252 | 9.8173 |
| Exchange volume (log shares) | 0.227802 | 0.228168 | 0.228289 |

All three point estimates worsened relative to activity. The range error increased by 0.0203 bp, with a paired 95% interval of +0.0021 to +0.0384 bp. The trading-volume change was +0.000366 in log units, and the intervals for both its activity and timing comparisons included zero. A broad measure of changes in wording and event mentions did not identify a promising candidate for the later period. [Validation report](../artifacts/runs/content-study/20261207T181533Z-novelty-validation-5258e1/metrics.json)

## Experiment 7 Explicit bullish and bearish statements

Use a narrow content filter for recognizable bullish and bearish trading statements. Require one unambiguous cashtag for the company, discard statements with conflicting or negated cues, and count each distinct cleaned statement once per bin. Add the number of recognized statements to both models. Then test the signed balance and disagreement among those statements on the same outcomes as Experiment 6. The timing control borrows stance features from earlier bins with recognized statements, keeping the current count of such statements fixed. This tests what investors say about a stock's direction once the model knows that they expressed an opinion.

```powershell
python -m kronos_poc prepare-stance
python -m kronos_poc study-text --text-features stance --split validation
```

| Outcome | Activity and opinion count MAE | Aligned stance MAE | Borrowed stance MAE |
| --- | ---: | ---: | ---: |
| Signed return (bp) | 17.34645 | 17.34754 | 17.34893 |
| High-low range (bp) | 9.81460 | 9.81347 | 9.81155 |
| Exchange volume (log shares) | 0.228032 | 0.228042 | 0.228062 |

Bullish and bearish cues appeared in 2,412 validation bins, and 1,980 could borrow an earlier stance. The paired intervals included zero for both comparisons on all three outcomes. Aligned stance was slightly worse than the activity control on return and exchange volume. The tiny range improvement also appeared with earlier-day stances. The explicit direction and disagreement features offered little reason for a later-period run. [Validation report](../artifacts/runs/content-study/20261207T181936Z-stance-validation-bdcb45/metrics.json)

## Experiment 8 Tweet presence and count magnitude

Train a presence-only Kronos arm with the same architecture, parameter count, inputs, and training settings as the earlier activity arm. It receives the true presence of tweets, the same bin mask, bin type, age, and duration. Set only the log-count input to zero throughout training and evaluation. Both arms use a zero text vector. The comparison isolates the value of how many tweets were posted conditional on knowing whether a bin had any posts at all. Evaluate next-candle token CE and decoded return MAE on the matched validation and test forecasts.

```powershell
python -m kronos_poc train --set "training.arms=[presence]"
```

Both arms used 1,974,785 trainable parameters, the same pretrained weights, rank 16, alpha 32, batch 32, and seed 42. Both selected epoch 10 by validation token CE. Compare their prediction files with `--presence-predictions` and `--activity-predictions`.

| Arm | Validation token CE | Test token CE | Validation return MAE (bp) | Test return MAE (bp) |
| --- | ---: | ---: | ---: | ---: |
| Market only | 2.898154 | 2.931467 | 18.4248 | 15.6136 |
| Presence only | 2.883098 | 2.917495 | 18.4332 | 15.5976 |
| Presence and count magnitude | 2.879503 | 2.916933 | 18.4671 | 15.5897 |
| Zero return | — | — | 17.3460 | 14.6327 |

Counts lowered validation CE by 0.00360 compared with presence, with a paired trading-week 95% interval of −0.00582 to −0.00133. The comparable test change was −0.00056, with a 95% interval of −0.00321 to +0.00204. Presence retained 96% of the observed test CE reduction from market-only to the full activity arm. The presence model still contains the fusion block and timing inputs. The matched comparison offers little evidence of an additional test benefit from count magnitude, and return MAE remained close across the learned models. [Matched results](../artifacts/runs/20261207T182109Z-presence-s42-2dce96/activity-vs-presence.json)

## Findings from additional experiments

Extended-hours prices accounted for the opening gain from quoted premarket moves. Topic changes and explicit bullish or bearish statements yielded no clear advantage over their matched activity controls. The presence-only Kronos comparison retained nearly all of the held-out token-loss improvement previously attributed to the activity arm. The distinction between post presence, count magnitude, and the added fusion architecture matters when reporting the result.

## Experiment 9 Longer training for sentiment fusion

Train fresh activity-only and FinBERT sentiment arms for 30 epochs with a 30-epoch learning-rate schedule and patience of 30. Both use the same dataset, pretrained initialization, training seed, and per-epoch budget as the original comparison. Each epoch is evaluated on all validation windows. Compare token CE and decoded return MAE at matched epochs and evaluate each arm's lowest-validation-CE checkpoint on the same validation and test windows. The evidence for learning from sentiment is the added arm's advantage over activity-only.

```powershell
python -m kronos_poc train --set "training.arms=[activity,sentiment]" --set training.epochs=30 --set training.patience=30 --set training.output_dir=artifacts/runs/sentiment-30-epochs
```

Both arms completed 30 full epochs. Activity-only selected epoch 26 and sentiment selected epoch 25. The comparison uses 15,500 matched validation forecasts and 15,820 matched test forecasts with the same decoding settings as the original runs.

| Training schedule and arm | Selected epoch | Validation token CE | Test token CE | Validation return MAE (bp) | Test return MAE (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 epochs, activity | 10 | 2.87950 | 2.91693 | 18.4671 | 15.5897 |
| 10 epochs, sentiment | 10 | 2.87965 | 2.91780 | 18.4540 | 15.5868 |
| 30 epochs, activity | 26 | 2.87374 | 2.90900 | 18.4810 | 15.6039 |
| 30 epochs, sentiment | 25 | 2.87292 | 2.90699 | 18.5096 | 15.5998 |

Both models improved test token CE with the longer schedule. Averaging the matched validation epochs, sentiment CE was 0.00039 higher over epochs 1–10, 0.00102 lower over epochs 11–20, and 0.00065 lower over epochs 21–30. The selected sentiment checkpoint had 0.00201 lower test CE than matched activity, with a paired trading-week 95% interval of −0.00555 to +0.00155. The change in that gap from the 10-epoch schedule was −0.00287, with a 95% interval of −0.00651 to +0.00070. The relative CE change is suggestive and remains uncertain in this single-seed historical comparison.

The long-schedule test return MAEs were within 0.0041 bp of each other. Both were around 15.60 bp, compared with 14.63 bp for zero return. The longer schedule improved candle-token prediction, while return error stayed close to the earlier runs. [Paired full-split metrics and per-epoch comparison](../artifacts/runs/sentiment-30-epochs/comparison.json)

### Earlier-day sentiment swap after longer training

For both selected sentiment checkpoints, swap only the five sentiment features with a matched earlier-day donor at seed 42. This replaced 15,682 of 15,910 populated validation bins and preserved tweet counts and timing. The 10-epoch model's CE increased by 0.00028 on the swapped forecasts, compared with 0.00049 for the 30-epoch model. Both paired 95% intervals included zero. The longer model's MAE changed by −0.00062 bp. This timing diagnostic provides little evidence that the longer schedule learned a stronger dependence on correctly aligned sentiment. [10-epoch swap](../artifacts/runs/20261205T233259Z-sentiment-s42-2fab01/text-swap-metrics-best-validation-0d3cad023181-s42.json) · [30-epoch swap](../artifacts/runs/sentiment-30-epochs/20261207T193618Z-sentiment-s42-b1275a/text-swap-metrics-best-validation-0d3cad023181-s42.json)

## Experiment 10 Wider tweet projection

Increase the hidden layer of the tweet projection from 512 to 768. Its output and the attention layer still use the 512-wide Kronos representation. This adds 328,448 trainable parameters to both the activity and sentiment arms. Train both with the same initialization procedure, seed 42, and 30-epoch schedule as Experiment 9. Select checkpoints by validation token CE.

Compare sentiment minus activity at each width on the same forecasts. The change in that difference estimates the extra benefit of giving sentiment a wider projection. Also evaluate what width changes in each arm and check the selected wide sentiment checkpoint with a matched earlier-day swap on validation.

```powershell
python -m kronos_poc train --set "training.arms=[activity,sentiment]" --set training.epochs=30 --set training.patience=30 --set training.fusion_hidden_width=768 --set training.output_dir=artifacts/runs/fusion-width-768
```

Both wider arms completed all 30 epochs. The 512-wide arms had 1,974,785 trainable parameters each, and the 768-wide arms had 2,303,233. The evaluation matched 15,500 validation forecasts and 15,820 test forecasts.

| Hidden width and arm | Selected epoch | Validation token CE | Test token CE | Validation return MAE (bp) | Test return MAE (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512, activity | 26 | 2.87374 | 2.90900 | 18.4810 | 15.6039 |
| 512, sentiment | 25 | 2.87292 | 2.90699 | 18.5096 | 15.5998 |
| 768, activity | 26 | 2.87376 | 2.90907 | 18.5015 | 15.6463 |
| 768, sentiment | 21 | 2.87466 | 2.90452 | 18.4802 | 15.5590 |

On test, the wider sentiment arm beat its width-matched activity control by 0.0874 bp MAE across all five stocks, versus 0.0040 bp at width 512. The change in sentiment-minus-activity MAE was −0.0833 bp, with a paired trading-week 95% interval of −0.1441 to −0.0199 bp. Widening sentiment itself reduced MAE by 0.0409 bp, with a paired interval of −0.0765 to −0.0045 bp. Its 15.5590 bp was still above zero return at 14.6327 bp. The validation gap shifted in the same direction for return MAE, with an interval that included zero.

The wider sentiment arm also improved test CE over its matched control by 0.00455. The width-related change in that CE gap was −0.00253, with an interval of −0.00696 to +0.00199. Its best validation CE was higher than the narrower model's. These estimates describe one training seed and the same historical test period used in the earlier experiments. [Matched width comparison](../artifacts/runs/fusion-width-768/comparison.json)

### Earlier-day sentiment swaps

On validation, the seed-42 swap covered 15,682 of 15,910 populated bins. At width 768, replacing sentiment increased CE by 0.00021 and return MAE by 0.01181 bp, with both paired intervals including zero.

After observing the test MAE improvement, we ran the same diagnostic on the test forecasts at both widths. It covered 16,158 of 16,387 populated bins. At width 768, swapping sentiment raised CE by 0.00134, with a paired 95% interval of +0.00030 to +0.00243. The increase was similar at width 512, and the paired interval for the difference in swap effects included zero. For the wide model, the return MAE change was −0.00441 bp, with a paired interval of −0.02254 to +0.01343 bp. The wide model's test candle-token scores were sensitive to the timing of sentiment in this diagnostic. Its return MAE advantage persisted after the swap, so the return result offers little evidence of stronger use of correctly timed sentiment. [512-wide test swap](../artifacts/runs/sentiment-30-epochs/20261207T193618Z-sentiment-s42-b1275a/text-swap-metrics-best-test-0d3cad023181-s42.json) · [768-wide test swap](../artifacts/runs/fusion-width-768/20261207T211554Z-sentiment-s42-66bcb4/text-swap-metrics-best-test-0d3cad023181-s42.json)

## Experiment 11 Second seed for the width comparison

Repeat the four arms at seed 43 using the same 30-epoch budget, data, and validation checkpoint rule. Compare how widening changes test sentiment-minus-activity MAE in each seed, and report the width effect within sentiment itself. A 1,024-wide follow-up is motivated if the second seed again improves the sentiment gap and lowers the sentiment arm's own MAE. Keep the test results for both seeds even when they disagree.

Both widths completed 30 epochs for both arms. The 512-wide models had 1,974,785 trainable parameters each. The 768-wide models had 2,303,233. Each comparison matched 15,500 validation forecasts and 15,820 test forecasts across five stocks.

| Seed-43 arm | Selected epoch | Validation token CE | Test token CE | Validation return MAE (bp) | Test return MAE (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512, activity | 19 | 2.87583 | 2.91073 | 18.5408 | 15.6569 |
| 512, sentiment | 24 | 2.87499 | 2.91060 | 18.5146 | 15.6285 |
| 768, activity | 15 | 2.87370 | 2.90826 | 18.4607 | 15.5956 |
| 768, sentiment | 15 | 2.87441 | 2.91013 | 18.4425 | 15.5986 |

| Seed | Sentiment minus activity at 512 (bp) | Sentiment minus activity at 768 (bp) | Change in the gap (bp) | Paired 95% interval |
| --- | ---: | ---: | ---: | --- |
| 42 | −0.0040 | −0.0874 | −0.0833 | −0.1441 to −0.0199 |
| 43 | −0.0284 | +0.0029 | +0.0314 | −0.0313 to +0.0924 |

Widening reduced seed-43 sentiment MAE by 0.0299 bp and activity MAE by 0.0613 bp. The paired 95% intervals for the changes were −0.0714 to +0.0180 bp and −0.1027 to −0.0162 bp, respectively. The seed-43 change in the sentiment-minus-activity token CE gap was +0.00199, with a paired interval of −0.00283 to +0.00666. The sentiment-specific advantage at 768 did not repeat. We skipped width 1,024 under the decision rule above.

The seed-43 test timing control replaced sentiment in 16,158 of 16,387 populated bins at both widths. Swapped-minus-aligned test CE was −0.00006 at 512 and −0.00023 at 768. Swapped-minus-aligned MAE was −0.0151 and −0.0070 bp, respectively. All four intervals included zero. Seed 43 did not reproduce the seed-42 test token CE penalty from swapping earlier-day sentiment. Zero return had test MAE of 14.6327 bp. Both seeds used the same historical forecasts, so this comparison checks sensitivity to initialization and training draws within one evaluation period. [Seed-43 matched width and timing results](../artifacts/runs/seed43-width-768/paired-comparison.json)

## Experiment 12 Market-dependent fusion gate

Keep the tweet projection at width 768. Add a linear map from the normalized market state at the forecast origin to the existing scalar gate before its `tanh` activation. This adds 512 trainable weights to each arm and lets the strength and sign of the social attention update depend on recent market history. Initialize the weight vector to zero so the gate starts with the same behavior as the scalar control.

Train both arms at seed 43 with the same 30-epoch schedule and checkpoint rule as Experiment 11. Compare the gated activity and sentiment models to the matched scalar-gate pair at width 768. Run the same earlier-day sentiment swap at test time to measure whether the gate improves the usefulness of correctly aligned sentiment.

```powershell
foreach ($arm in @('activity', 'sentiment')) {
    python -m kronos_poc train --set "training.arms=[$arm]" --set 'training.seeds=[43]' --set training.epochs=30 --set training.patience=30 --set training.fusion_hidden_width=768 --set training.fusion_context_gate=true --set training.output_dir=artifacts/runs/seed43-width-768-context-gate
}
```

Both new arms completed 30 epochs with 2,303,745 trainable parameters each. The scalar-gate comparators had 2,303,233. All arms used the same 15,500 validation and 15,820 test forecasts.

| Width-768 gate and arm | Selected epoch | Validation token CE | Test token CE | Validation return MAE (bp) | Test return MAE (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar, activity | 15 | 2.87370 | 2.90826 | 18.4607 | 15.5956 |
| Scalar, sentiment | 15 | 2.87441 | 2.91013 | 18.4425 | 15.5986 |
| Market-dependent, activity | 18 | 2.87750 | 2.90938 | 18.5075 | 15.6397 |
| Market-dependent, sentiment | 6 | 2.89143 | 2.92692 | 18.5959 | 15.7478 |

The market-dependent gate increased sentiment test MAE by 0.1492 bp, with a paired trading-week 95% interval of +0.0883 to +0.2083 bp. The activity increase was 0.0441 bp, with an interval of −0.0086 to +0.0945 bp. The change in the sentiment-minus-activity gap was +0.1051 bp, with an interval of +0.0448 to +0.1642 bp. Test token CE also worsened for sentiment by 0.01679, and the change in the CE gap was +0.01567, with an interval of +0.01070 to +0.02066.

The market-dependent sentiment model had already reached its minimum validation CE at epoch 6. By epoch 30, its training CE was 2.78753, compared with 2.84555 for scalar sentiment. Its validation CE had increased to 2.90882, compared with 2.87830 for scalar sentiment at the same epoch. The reduction in training loss accompanied worse validation and test results.

Replacing aligned sentiment with earlier-day sentiment changed gated test token CE by −0.00135 and return MAE by −0.0133 bp. Both paired intervals included zero. The swap also provided little evidence that the new gate made correctly timed sentiment more valuable. [Matched gate comparison and timing diagnostic](../artifacts/runs/seed43-width-768-context-gate/paired-comparison.json)

## Experiment 13 Return calibration

The decoded forecasts in Experiments 11 and 12 had higher return MAE than zero return. Use their saved predictions to test whether a smaller forecast amplitude improves MAE and whether sentiment offers a useful correction after that calibration. Fit each width-768 gate pair separately using seed 43.

Let `a` be the activity forecast and `s` the sentiment forecast. On January–June 2019 validation data, choose `alpha` in `[0, 1]` to minimize MAE for `alpha * a`. Hold `alpha` fixed and choose `beta` in `[0, 1]` for `alpha * a + beta * (s - a)`. Freeze both weights and score July–December 2019. Compare with zero return, calibrated activity, and the same calibrated forecast using earlier-day sentiment. A drop in MAE due to shrinking the activity forecast does not by itself support the text features.

| Width-768 gate | Fitted activity weight | Fitted sentiment correction weight | Decoded sentiment test MAE (bp) | Calibrated sentiment test MAE (bp) |
| --- | ---: | ---: | ---: | ---: |
| Scalar | 0 | 0 | 15.5986 | 14.6327 |
| Market-dependent | 0 | 0 | 15.7478 | 14.6327 |

Fitting on all 15,500 validation forecasts selected zero for both weights in both settings. Calibrated activity, calibrated sentiment, and calibrated earlier-day sentiment therefore made the same zero-return forecast on all 15,820 test windows. Their test MAE of 14.6327 bp comes entirely from setting the forecast to zero. The validation fit found no useful positive adjustment in the decoded activity forecast or in the difference made by the sentiment model. This diagnostic targets the saved point forecasts and their additive correction. [Calibration weights and test contrasts](../artifacts/runs/return-calibration-seed43/comparison.json)

## Findings from the scaling experiments

The wider sentiment model had slightly lower test return MAE in both seeds. Its advantage over the width-matched activity model appeared in seed 42 and disappeared in seed 43. The earlier-day swap increased test token CE in the seed-42 width-768 model, and that timing effect also failed to repeat in seed 43. The market-dependent gate fit training tokens more closely and increased validation and test loss, with larger increases in the sentiment arm. Return calibration selected the zero-return forecast. These results provide little evidence that increasing the fusion capacity improves the reproducible contribution of pooled FinBERT sentiment. The two seeds used the same five stocks and previously examined July–December 2019 test period. The paired intervals describe variation across trading weeks in that period.
