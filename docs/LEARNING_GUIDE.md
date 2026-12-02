# RetailMind learning guide: Days 1 to 21, from the beginning

This guide explains what the code does and **why**, in plain English. Read it with the code open next to it. Every "file" name below is in the `src/` folder.

---

## 0. The problem: which customers are about to leave?

A phone company has 7,043 customers. About **1 in 4 (26.5%)** left ("churned"). If the company could spot who is about to leave, it could call them with an offer. So we build a **model**: a program that looks at a customer's details and guesses "will leave" or "will stay".

How does a model learn? Like a student with past exam papers:

1. Show it many past customers **with the answer** (left / stayed). This is **training**.
2. Hide the answers for other customers and ask it to guess. This is **testing**.
3. Count how often it is right.

---

## 1. Day 1: the baseline

**Goal:** the simplest model that works end to end, so every later day has something to beat.

### Step 1: Load and clean the data (`data.py`)
- The data is a table: one row per customer, columns like `tenure` (months), `Contract`, `MonthlyCharges`, and the answer column `Churn` ("Yes"/"No").
- Models only understand numbers, so `Churn` becomes `1` for Yes and `0` for No.
- `TotalCharges` was stored as text and 11 brand-new customers had it blank. We turn it into a number and make blanks `0` (they have not paid anything yet).

### Step 2: Split into training and test (`get_train_test_data`)
- 80% of customers (5,634) are for **training**. 20% (1,409) are **locked away** for the final test.
- Why lock some away? A student who memorises the answers to the practice paper looks brilliant on that paper but fails a new one. The test customers are the "new paper".
- `stratify=y` keeps the same share of leavers in both parts.
- `random_state=42` makes the split the same every time, so results can be compared.

### Step 3: Prepare the columns (`pipeline.py`)
- **Number columns** (tenure, MonthlyCharges...) get **scaled** (`StandardScaler`) so a column like TotalCharges (up to 8,000) does not drown out SeniorCitizen (0 or 1).
- **Text columns** (Contract, PaymentMethod...) get **one-hot encoded**: "Contract" becomes three 0/1 columns, "Is it month-to-month? Is it one-year? Is it two-year?". A model cannot do maths on the word "Month-to-month".
- Both steps and the model are joined in one `Pipeline`. This is important: the **same** preparation is applied when you train and when you predict later.

### Step 4: Train the model (`train.py`)
- We use **Logistic Regression**: it gives each column a weight, adds them up, and turns the total into a probability between 0 and 1 ("62% likely to leave"). If the probability is 0.5 or more we say "will leave".

### Step 5: Score it (`evaluate.py`). This is the part most people get wrong
Our results on the 1,409 test customers:

|  | Predicted stay | Predicted churn |
| --- | ---: | ---: |
| Actually stayed | 926 | 109 |
| Actually churned | 165 | 209 |

- **Accuracy 0.8055** = (926 + 209) / 1,409. Sounds good, but a lazy model that always says "stay" would already score about 0.73! Accuracy hides the problem.
- **Recall 0.5588** = 209 / (209 + 165). "Of the customers who really left, how many did we catch?" We caught only 56%. For this business, **recall is the number that matters**, because every missed leaver is a lost customer.
- **Precision 0.6572** = 209 / (209 + 109). "When we say someone will leave, how often are we right?"
- **F1** = one number that balances precision and recall (it is low if either is low).
- **ROC-AUC 0.8421** = "pick one leaver and one stayer at random: how often does the model give the leaver the higher probability?" 0.5 is a coin flip, 1.0 is perfect.

**Day 1 lesson:** a model can look good on accuracy and still miss almost half of the people you care about.

---

## 2. Day 2: try three stronger models

**Goal:** catch more leavers.

The three new models, in plain words:
- **Decision Tree:** a flowchart of yes/no questions. "Is the contract month-to-month? Yes → Is tenure under 12 months? Yes → likely to leave."
- **Random Forest:** hundreds of different trees that each vote. The crowd is wiser than one tree.
- **SVM:** draws the best dividing line (or curve) between the leavers and the stayers.

**The key trick: `class_weight="balanced"`.** Only 1 in 4 customers leaves, so a model can get a good score by mostly saying "stay". `balanced` tells it: "a leaver counts about three times as much as a stayer". It then tries harder to catch leavers.

**Fair comparison:** all models use the same customers, the same preparation (`make_pipeline`) and the same random seed. If anything differs, you cannot tell why one won.

**Result:** Random Forest won with recall **0.79** (Day 1 was 0.56). The price: precision fell from 0.66 to 0.53, so more loyal customers get flagged by mistake. That is a fair trade when a retention offer costs less than losing a customer.

---

## 3. Day 3: tuning, and "is it learning or memorising?"

### Hyperparameters (the model's settings)
A Random Forest has settings you choose before training, like how many trees (`n_estimators`) and how deep each tree may grow (`max_depth`). These are **hyperparameters**.

### GridSearchCV (try every combination)
`GridSearchCV` is "try every combination of settings, and tell me which is best". To judge fairly it uses **cross-validation**:

1. Split the 5,634 training customers into 5 parts.
2. Train on 4 parts, score on the 5th (the "validation" part). Repeat so every part gets a turn.
3. Average the 5 scores.

This gives a steadier score than one lucky split. The test customers are still untouched.

### Bias and variance: the most important idea of the day
Compare two scores: the **train score** (on customers the model studied) and the **validation score** (on customers it has not seen).

| Train score | Validation score | What it means | Called |
| --- | --- | --- | --- |
| high | much lower | memorising the practice paper | **overfitting** (high variance) |
| low | low | too simple to learn the pattern | **underfitting** (high bias) |
| high | about the same | learning properly | balanced |

We tuned six models: Logistic Regression, K-Nearest Neighbours, Naive Bayes, SVM, Decision Tree and Random Forest. All six came out balanced (no big gaps), and Random Forest had the best validation score. Its train F1 was 0.677 and its validation F1 0.637, a small gap.

Notice what tuning could **not** do: the six models ended up with validation F1 scores between 0.596 and 0.637. When many different models land in the same narrow band, the limit usually comes from the **data** (the clues we gave), not the model, which is the hint that leads to Day 4.

### Learning curve (should we collect more data?)
We train on 900, 1,800, ... 4,500 customers and watch the validation score. Ours stayed flat at about 0.63. So **more data would not help**. The model needs better information, which leads straight to Day 4.

---

## 4. Day 4: better features, PCA, and ensembles

### Features
A **feature** is one column of clues. We made 6 new ones in `features.py`, using our own business sense:
- tenure bucket (new customers leave more),
- charge ratio (did the price go up?),
- month-to-month flag (free to leave any time),
- has internet, number of services, pays automatically (customers who are more "tied in" stay).

**Honest result:** for Logistic Regression the new features did not help (F1 0.6322 to 0.6268), and for Random Forest they helped only a tiny bit (0.6341 to 0.6349). Not every good idea works, and measuring is how you find out.

### PCA (squash many columns into fewer)
After one-hot encoding we have 54 columns, many saying similar things. PCA combines them into 20 "mixed" columns that keep 95% of the information. The score barely changed (0.6254 vs 0.6268). But the new columns are blends that nobody can explain ("what does column 7 mean?"), so for this project we only noted it and did not use it.

### Bagging vs boosting
- **Bagging** (Random Forest): many trees trained **separately** on random pieces of the data, then they vote. This reduces overfitting.
- **Boosting** (Gradient Boosting, like XGBoost): trees are added **one after another**, and each new tree focuses on the mistakes of the previous ones.

**A fairness problem, and how we fixed it.** The steps above tested different models in different ways (some tuned, some not; some with the new features, some without). That is not a fair race. So `train_all.py` runs **every model (12 of them) in every setup (3 of them), each one tuned**, and also scores each one with its default settings. The three setups are: original columns, original + new features, and new features + PCA.

What that fair race showed:
- **Tuning helped a lot** (31 of 36 cases). Default Decision Trees and Extra Trees overfit badly until they are tuned (+0.13 and +0.11 F1). Logistic Regression barely changed, because it has few settings that matter.
- **The new features did NOT help**: only 3 of 12 models improved, and on average the score dropped a tiny bit (-0.0016). The models already found the same clues in the original columns. This is a real lesson: a clever idea is only good if the measurement says so.
- **PCA almost never helped** (1 of 12; it helped Naive Bayes because it removes the overlap Naive Bayes cannot handle).
- **Winner: Bagging on the original columns** (validation F1 0.6387). But Random Forest (0.6370) and Hist Gradient Boosting (0.6356) are within 0.003, so honestly the top three are a tie.

The seven ensembles in the first (uneven) test were: Random Forest, Extra Trees and Bagging (the bagging family), and AdaBoost, Gradient Boosting, Hist Gradient Boosting and XGBoost (the boosting family). Here is what that first test showed: Random Forest, Extra Trees and Bagging (the bagging family), and AdaBoost, Gradient Boosting, Hist Gradient Boosting and XGBoost (the boosting family).

**Result:** Random Forest was the final model (best validation F1 0.6349, test recall 0.797). But look at the table in the README: Random Forest, Bagging, Hist Gradient Boosting and XGBoost are **practically tied** (their F1 scores are within about 0.01). With only 1,409 test customers, a difference that small is noise, not proof. Gradient Boosting (the plain version has no `class_weight` setting) caught only 53% of leavers at the 0.5 cut-off even though its ranking (ROC-AUC) was among the best. A later day can fix that by moving the cut-off.

### Locking the model
`churn_best_overall.joblib` (the winner of the fair comparison) stores the preparation **and** the model together, so a new customer is prepared exactly like the training customers. The service also calls `add_features`, which builds the new columns for any saved model that needs them; the winner happens not to use them.

---

## 4b. Day 5: a neural network (ANN), and does depth help?

**What a neural network is.** Remember Logistic Regression: it adds up weighted clues and turns the total into a probability. A neural network is many of those little "weighted sum" units (called **neurons**) arranged in **layers**, where each layer feeds the next:

```
45 clue columns -> [hidden layer: 64 neurons] -> [32 neurons] -> [16 neurons] -> 1 output neuron (churn probability)
```

- **Layer:** a row of neurons. The first layer takes our prepared columns. The last layer has one neuron that gives the churn probability.
- **Activation function:** what each neuron does to its total. We use **ReLU** in the middle (it keeps positive numbers and turns negative ones into 0, which lets the network learn curves, not just straight lines) and **sigmoid** at the end (it squeezes any number into a probability between 0 and 1).
- **Weights:** the numbers the network learns. The deeper network has 5,569 of them; Logistic Regression has about 45.
- **Training loop:** show the network the customers in small batches (32 at a time), measure how wrong it is (the **loss**), nudge every weight a little to be less wrong (the optimiser, here **Adam**), and repeat. One full pass over all the training customers is one **epoch**.

**The MNIST warm-up.** MNIST is a classic set of handwritten digits (28 by 28 pixel pictures of 0 to 9). We flatten each picture into 784 numbers, and a network with one hidden layer learns to read digits at about 90% accuracy after only 3 epochs. It is there so you can see a network learn something it is famously good at, before we point it at churn.

**Why neural networks need extra care on a table like ours.**
1. **They want similar-sized numbers.** Our preparation step (scaling + one-hot) gives them that.
2. **They can memorise.** With 5,569 weights and only about 5,600 training customers, a network can learn the training customers by heart. We guard against it in two ways:
   - **Early stopping:** keep 20% of the training customers aside as a validation slice, watch the validation loss, and stop when it has not improved for 10 epochs. Then go back to the best epoch. (The deeper network stopped after 17 epochs; its best was epoch 7. After that it was memorising.)
   - **Dropout:** during training, randomly switch off 30% of the neurons each step, so no single neuron can be relied on.
3. **Class imbalance.** Like Day 2, we count each churner 2.77 times, or the network would learn to say "stays" for everyone.

**The honest result.**

| Model | Recall | Precision | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Best classical model (Bagging) | 0.773 | 0.546 | 0.640 | 0.846 |
| Shallow ANN (1 hidden layer) | 0.783 | 0.506 | 0.615 | 0.840 |
| Deeper ANN (3 hidden layers) | 0.746 | 0.519 | 0.612 | 0.839 |

**Depth did not help.** The neural networks came out a little behind the classical champion, and the deeper network was not better than the shallow one. This is a useful lesson, not a failure. Neural networks shine when the data is raw and complicated (pictures, sound, free text), because they learn their own features. Our data is a tidy table of 19 clues that a tree model already uses well, so there is little for depth to discover. Tomorrow's data (product photos) is where networks earn their place.

**Which should we use for churn?** The classical model. It scores slightly higher, trains in seconds, is smaller to deploy (no TensorFlow needed), and is easier to explain. We keep the ANN as a proven benchmark. Both can be used: `python -m src.service` and `python -m src.ann_service`.

**One caution.** A neural network starts from random weights, so each training run gives slightly different results. We fix the random seed so you get the same numbers every time, but that means the numbers above are **one run**. A gap of a few hundredths between two models (like the two networks here) is within what a different seed could change, so do not read too much into it.

---

## 4c. Day 6: teaching a computer to see (CNN)

**The new problem.** So far every customer was one row in a table. Now the input is a **picture**, and the job is to put it into a catalog category (T-shirt, Trouser, Sneaker ...). Picture in, category out.

**What a picture is to a computer.** A grey 28 by 28 picture is just a grid of 784 numbers from 0 (black) to 255 (white). We divide by 255 so they run from 0 to 1, the same "similar-sized numbers" rule as before. A colour picture has 3 grids (red, green, blue), called **channels**.

**Why not just reuse Day 5's network?** A dense network could take those 784 numbers in one long row, and it does fairly well (88.2%). But flattening throws away something important: which pixels are **next to** each other. A shoe is a shape, not a list of numbers. A **CNN** (convolutional neural network) keeps the grid.

**The CNN's building blocks, in the order the picture passes through them:**
1. **Convolution layer.** Slide a small window (3 by 3 pixels, a **filter**) across the picture. Each filter learns to spot one tiny pattern, like an edge going up and to the right. The network learns the filters itself during training. 32 filters in the first layer means 32 different pattern-spotters.
2. **ReLU.** Same as Day 5: keep positive numbers, turn negatives into 0.
3. **Pooling layer.** Look at each 2 by 2 block and keep only the strongest signal. The picture gets half the size, so the next layer sees a wider area, and the network does not care if a pattern moves by a pixel.
4. **Repeat.** The second convolution (64 filters) combines the first layer's edges into bigger shapes: a sleeve, a heel, a strap.
5. **Flatten.** Now (and only now) turn the small feature grids into one row of numbers.
6. **Dropout.** Switch off 40% of the neurons randomly during training so the network cannot memorise the training pictures. Same idea as Day 5.
7. **Dense layers.** Combine the shapes into a decision. The last layer has 10 neurons with **softmax**, which turns them into 10 probabilities that add up to 1, one per category.

**Augmentation.** To show the network more variety than the pictures we have, we randomly flip, slightly turn and zoom each picture **while training only**. It is like showing the same shirt from slightly different angles. It helps most when real photos are messy (different angles, lighting, framing).

**Results (Fashion-MNIST, 10,000 test pictures the model never saw):**

| Model | Test accuracy |
| --- | ---: |
| Dense network (flattened pixels) | 0.882 |
| **CNN** | **0.916** |
| CNN with augmentation | 0.903 |

- **The CNN won**, by 3.4 points, with about the same number of weights. Keeping the picture's grid is what mattered. This is the opposite of Day 5: on a table of customers the neural network did not win; on pictures it does.
- **Augmentation did not help here.** Fashion-MNIST pictures are already neat (centred, same size, same lighting), so random flips and turns mostly add noise. We will keep augmentation for real product photos, where pictures are messier, but that is a prediction to test, not something we have shown yet.
- **Why we raised the training limit.** The first try stopped every network at 15 rounds, and both CNNs had their best score at round 15, the very last one. They were still improving, so the comparison was unfair, especially to the slower-learning augmented network. We raised the limit to 40 rounds and let early stopping decide. Lesson: if your best round is the last one, your limit is too low.

**The confusion matrix.** Accuracy says how often we are right, but not **where** we are wrong. A confusion matrix is a table: each row is the **real** category and each column is what the model **guessed**. The diagonal is correct answers. Everything off the diagonal is a mix-up.

For our CNN, Trouser, Bag, Sandal and Ankle boot are almost always right (96% to 99%). **Shirt is the weak spot at 73%**: it is called T-shirt/top 123 times, and Pullover or Coat 58 times each. At 28 by 28 pixels, a shirt, a T-shirt and a pullover really do look alike. A model that is 91.6% accurate overall can still be only 73% right on one category, which matters if the catalog depends on that category.

**What we have NOT done.** The real catalog photos (Kaggle "Fashion Product Images") need a Kaggle account to download, so we have not trained on them. The loading code is written and was tested on made-up pictures to prove it runs, but we have **no accuracy for real photos**. Fashion-MNIST was only the quick prototype to test the design.

**Try it:** `python -m src.train_day6`, then `python -m src.catalog_service` to see the model tag 8 pictures.

---

## 4d. Day 7: borrowing a trained network (transfer learning) and finding objects (detection)

**Transfer learning.** Training a CNN from scratch means the network must discover what edges and shapes are. **ResNet50** has already done that on over a million everyday photos (ImageNet). We keep its learned filters and add a small new "head" that picks our 10 categories.

1. **Frozen.** Switch off learning in ResNet50 and train only the new head (20,490 weights). This is **feature extraction**.
2. **Fine-tune.** Switch on the top 20 layers and train them gently (a small learning rate), so we adjust the borrowed filters a little without wrecking them.

**To make it fair:** all models used the same 10,000 training pictures and the same 10,000 test pictures. ResNet50 wants bigger, 3-colour pictures, so our grey 28 by 28 pictures were enlarged to 64 by 64 and the grey channel was copied three times.

| Model | Test accuracy |
| --- | ---: |
| Day 6 CNN, from scratch | **0.877** |
| ResNet50, frozen | 0.827 |
| ResNet50, fine-tuned | 0.866 |

**The borrowed network lost.** Likely reason (not tested): tiny grey pictures give ResNet50 little of the detail it learned on large colour photos, and our small CNN was built for exactly this picture size. Fine-tuning helped (+0.039) but did not catch up. Transfer learning usually pays off on **real, large photos**, which we have not run.

**Detection.** Classification says what a picture is. **Detection** says what is in it **and where**, drawing a box round each object. We use a pretrained **YOLO** model. It knows 80 everyday things (person, bus, bottle ...), **not fashion items**, so on catalog photos it would find "person" or "handbag", not "dress". It is useful for checking a photo has a product in it, or counting products on a shelf. Verified only on a public sample photo (4 people and a bus found).

**Try it:** `python -m src.train_day7` (about 6 minutes), and `pip install ultralytics` then `python -m src.detector photo.jpg`.

---

## 4e. Day 8: cutting out the product and explaining the decision

**Background removal (segmentation).** Make a **mask**: a picture where white means "product" and black means "background". Then paste only the product pixels onto a clean white background. Our pictures have a flat black background, so we call a pixel "product" if it differs from the edge colour by more than 8 shades of grey. For colour photos, OpenCV's **GrabCut** works out the product inside a box we give it.

**What went wrong first.** An automatic threshold (Otsu) lost dark coats, so accuracy dropped from 0.914 to 0.880. A smoothing step also filled the gap between trouser legs. Fixing both brought accuracy back to 0.911. Lesson: look at the pictures, not just the numbers.

**Classify first, composite last.** The CNN learned on black backgrounds. On a white background its accuracy falls to 0.340. So the white version is only for publishing.

**Grad-CAM.** A heatmap showing which parts of the picture pushed the CNN toward its answer: take the last convolution layer's feature maps, weight each by how much it raised the chosen category's score, add them up, and stretch to the picture size. Bright means important.

**What we found.** The heat on the product (0.468) is about the same as the product's share of the picture (0.483). So the heatmap does **not** prove the model looks at the product. For trousers it lights up the space beside the legs: the model uses shape and outline. Read a Grad-CAM as "where the evidence is", never as proof the answer is right.

**One module.** `src/vision.py` wraps it all: classify, mask, clean picture, heatmap in one call.

**Try it:** `python -m src.run_day8`.

---

## 4f. Day 9: forecasting with an LSTM

**The new problem.** A shop wants to know how much it will sell tomorrow, so it orders the right amount of stock. The input is a **time series**: one sales number per day, in order. Order matters, because "Saturday is busy" only makes sense if you know which day came before.

**Windows.** A model learns from many short examples cut out of the long history. Each example is a **window**: the last 28 days (the question) and the next day (the answer). Slide the window one day at a time and you get thousands of examples.

**Split by time, never at random.** Train on the oldest days, validate on the next 8 weeks, test on the **latest** 8 weeks. A random split would let the model see the future when learning the past, which makes scores look better than they are.

**Scaling.** Each window is shifted and stretched by its own average and spread, so a small shop and a big shop look alike to the model. The forecast is then turned back into real sales.

**LSTM.** A layer that reads the days **in order** and keeps a memory of what it has seen. It can learn "Sundays are closed", "Saturdays are busy" and "sales rise during a promotion" without us telling it.

**Baselines first.** Before trusting a model, compare it with something with no learning in it: "same as yesterday", "same weekday last week", "same weekday two weeks ago". If the model cannot beat these, it is not worth using.

| Next-day forecast | MAE |
| --- | ---: |
| Same as yesterday | 1991.1 |
| Same weekday last week | 665.2 |
| Same weekday 2 weeks ago | 278.2 |
| LSTM, one run | 248.3 |
| **LSTM, average of 5 random starts** | **271.3** |

- **MAE** is how many sales units the forecast is off on average. **RMSE** is similar but big misses count extra.
- **One run flattered the LSTM.** The first run scored 248.3, about 11% better than the best baseline. A neural network starts from random numbers (a **seed**), so we repeated the training from 5 different seeds: the scores were 238, 249, 256, 293 and 320 (average 271.3). That is only about 2.5% better than the baseline's 278.2, and the LSTM beat the baseline in just 3 of 5 runs. The honest summary is **roughly a tie**. Lesson: judge a neural network from several runs, never one.
- **Always compare with the strongest simple baseline.** The easy baselines (yesterday, last week) made the LSTM look much better at first. A baseline has no randomness, so it scores the same every time.
- **The data is made up.** The real Kaggle Rossmann file needs a Kaggle account. These scores prove the code works, not that it forecasts real demand.

**Try it:** `python -m src.train_day9`, then `python -m src.demand_service`.

---

## 4g. Day 10: forecasting a month ahead (Seq2Seq and attention)

**The new problem.** Tomorrow's forecast is not enough to order stock for a month. We need the next 28 days.

**Two ways to forecast many days.**
- **Roll forward.** Use the Day 9 model to predict tomorrow, add that guess to the history, predict the next day, and repeat 28 times. Small mistakes get fed back in and can pile up.
- **Seq2Seq (sequence to sequence).** An **encoder** reads 8 weeks of history and summarises it. A **decoder** then writes all 28 forecast days from that summary in one go.

**Attention.** The summary is one short note for 56 days, so detail gets lost. Attention lets each forecast day look back across **all** 56 past days and decide how much to listen to each one. The weights are numbers between 0 and 1 that add up to 1 for each forecast day. They can be shown as a heatmap.

**Teacher forcing (not used here).** Some decoders are trained by feeding them the true previous value, and at forecast time their own earlier guesses. The two differ, which can make errors grow. Our decoder is never fed values, so there is no such mismatch.

**Fair comparison.** Same windows, same time-based split, same scaling. We compare five forecasts of the next 28 days (the table shows four of them; "same weekday last week" is the fifth), with the error shown for week 1, 2, 3 and 4 separately in the README, because the error grows with distance.

| Forecast of the next 28 days | MAE |
| --- | ---: |
| Same weekday 2 weeks ago | 284.6 |
| Day 9 LSTM rolled forward | 287.0 |
| Seq2Seq **without** attention | **272.2** |
| Seq2Seq **with** attention | 286.0 |

- **One run is not enough for a neural network.** The table above is one **seed** (one random starting point). A network starts from random numbers, so repeating the same training gives different scores. We repeated it from 5 random starts: without attention the score ranged from 287 to 646 (average 401); with attention from 276 to 398 (average 315). The very first run happened to favour the no-attention model, which made attention look useless. That conclusion was wrong. Lesson: **never judge a neural-network idea from a single run.**
- **Attention was better on average and more stable** (3 of 5 runs, spread 44 against 132). With only 5 runs that is suggestive, not proof.
- **Neither version reliably beat a trivial rule.** "Same weekday 2 weeks ago" scores 284.6, better than the average of both models. Only some individual runs beat it. The easy baselines are strong on this clean made-up data.
- **Reading the attention heatmap.** Bright means "this past day was used a lot". Here the bright band slides diagonally, so later forecast days look at more recent days. It did not pick out "the same weekday" (7, 14, 21 days back). Be careful: attention looks at the encoder's notes, and each note mixes in earlier days, so a bright cell does not prove that one day's sales mattered.
- **The demand module now forecasts weeks:** `forecast_weeks()` returns 28 daily numbers and 4 weekly totals, which is what procurement needs.

**Try it:** `python -m src.train_day10` (run Day 9 first), then `python -m src.demand_service`.

---

## 4h. Day 11: a VAE that draws extra pictures for a thin category

**The new problem.** Some product categories have very few training pictures. A classifier trained on them is weakest exactly there, which is unfair to those products. Idea: teach a network to **draw new pictures** of the thin category and add them to the training set.

**VAE (variational autoencoder).** It has two halves.
- The **encoder** squeezes a picture into a short code: 8 numbers (a mean and a spread for each).
- The **decoder** draws a picture back from a code.
- Training makes the drawing look like the original (**reconstruction loss**) and keeps the codes close to a standard bell curve (**KL loss**). The second part is the trick: because every code lives near the bell curve, we can pick a **random** code later and the decoder draws a **new** picture, not one it has seen.

**What we did.** The weakest category on Day 6 is Shirt (recall 0.731). We pretended we only had 100 shirt pictures (1,000 for every other category), trained a VAE on those 100, drew 900 new shirts, and retrained the Day 6 CNN. Each result is the average of **5 random starts**, as on Days 9 and 10.

**A fair control.** To know if the VAE adds anything, we also tried the cheapest idea: just **repeat** the 100 real pictures until there are 1,000. If the VAE cannot beat that, it is not worth the effort.

| Training set | Shirt recall | Accuracy |
| --- | ---: | ---: |
| Thin data only | 0.082 | 0.841 |
| + 100 real shirts repeated | **0.273** | **0.860** |
| + 900 VAE pictures | 0.185 | 0.851 |

- **The VAE helped, but plain repetition helped more.** Shirt recall went from 0.08 to 0.19 with VAE pictures, and to 0.27 with repeated real pictures (better in all 5 pairs of matching runs). This is a real result, not a mistake: a generator is only useful if its pictures add something new.
- **Why the VAE's pictures are weak.** Look at `reports/day11_samples.png`: the drawings are blurry and all look like an "average long-sleeve shirt". A tiny VAE trained on 100 pictures cannot learn much variety (the numbers agree: 6.8 between drawings against 9.5 between real shirts). That is a likely reason, not a tested one.
- **Mode collapse** means a generator draws only a few kinds of picture and ignores the rest. Our VAE shows a mild form of it.
- **Checking drawn pictures.** We compared each drawing with its nearest real picture, but all 900 passed, so the check did nothing: blurry average pictures are close to real ones in raw pixel distance. A stronger check would train a small classifier to tell real from drawn.
- **Fairness.** The other categories did not get worse (0.925 recall either way), so the lift for Shirt did not come at their cost. But even the best setup (0.27) is far from what 60 times more real shirts give (0.73).

**Try it:** `python -m src.train_day11` (run Day 6 first).

---

## 4i. Day 12: reading product reviews (a classical baseline)

**The new problem.** Now the input is **text**: a product review. The job is to decide if it is positive or negative. A model cannot read words, so first we turn each review into numbers.

**Cleaning.** Reviews contain clutter that is not language: HTML tags like `<br />`, web addresses, and double spaces. We strip those out first.

**TF-IDF.** The word "the" appears everywhere, so it tells us nothing; the word "disappointing" appears rarely and tells us a lot. **TF-IDF** (term frequency, inverse document frequency) counts how often each word appears in a review (**TF**) and scales it down by how many reviews contain that word (**IDF**), so rare, telling words weigh more. We also count **word pairs** like "waste money".

**Logistic regression.** Remember it from Day 1: it learns one weight for each feature. Here a feature is a word, so a **positive weight** means "this word pushes toward positive". That makes it easy to explain: the biggest negative weights were *not, poor, money, boring, bad, disappointed, worst, waste*, and the biggest positive ones *great, love, best, perfect, wonderful*.

**Pipeline.** The same idea as Day 1: the TF-IDF step and the model are chained, so exactly the same steps run when a new review comes in.

| Result | Value |
| --- | ---: |
| Accuracy on 1,000 reviews it never saw | **0.870** |
| Accuracy on its own training reviews | 0.996 |

- **87% on 1,000 reviews has a margin of about plus or minus 1 point**, so a gap of a point or two against another model is not meaningful.
- **The gap between 0.996 and 0.870 is overfitting.** With 37,000 features and only 4,000 reviews the model partly memorises. We set its strength by hand and did not tune it.
- **Weak spots:** negation ("not bad") and sarcasm, because it counts words and does not understand sentences.
- **Why it matters:** this is the baseline. Day 13 uses BERT, a much bigger model, and its job is to beat this number by enough to be worth the extra cost.

**Try it:** `pip install huggingface_hub pyarrow`, then `python -m src.train_day12`.

---

## 4j. Day 13: BERT, a language model that has already read a lot

**The new idea.** On Day 12 the model only counted words. **BERT** is a large neural network that was first trained on a huge amount of text just to predict missing words. Along the way it learned a lot about how language works. We can borrow that: this is **transfer learning**, like ResNet50 on Day 7, but for text. We use **DistilBERT**, a smaller BERT (66 million weights, 270 MB).

**Two ways to use it.**
1. **Frozen (feature extractor).** BERT's weights stay as they are. It reads a review and gives back 768 numbers (the average of its output for every word). We train the same simple logistic regression on those numbers.
2. **Fine-tuned.** We let all of BERT's weights change a little (a small learning rate, 5e-5) while it learns our sentiment task, for one pass over the 4,000 reviews. This is slower, but BERT adapts to the task.

**A fair comparison.** Same 4,000 training and 1,000 test reviews as Day 12.

| Sentiment, 1,000 test reviews | Accuracy |
| --- | ---: |
| TF-IDF + logistic regression (Day 12) | 0.870 |
| DistilBERT frozen + logistic regression | 0.867 |
| **DistilBERT fine-tuned** | **0.902** |

**Is a difference real? The bootstrap.** With 1,000 test reviews a gap of a point or two can be luck. We re-sample the test reviews 2,000 times and look at how much the gap changes. For the fine-tuned model the gap was +3.2 points with a 95% range of +1.1 to +5.4: it stays above zero, so the lift is likely real. For frozen BERT the range (-2.6 to +2.0) includes zero: **a tie**.

**What it costs.** TF-IDF scores about 34,600 reviews per second and is 1.2 MB. DistilBERT scores about 113 per second and is 268 MB: roughly 300 times slower and 220 times bigger. So whether +3.2 points is worth it depends on the job.

**Ticket routing.** We made support tickets out of reviews by trigger words (shipping, quality, refund, how-to) and **removed those words** so a model has to use context. Both models got only 0.45 to 0.49 on four categories (guessing gives 0.25), and BERT did not help (range -0.09 to +0.02). The labels are noisy because they come from my own keyword rules, so this says little about real tickets. For example, the router sends "The box never showed up" to *quality*, not shipping. Lesson: BERT cannot fix labels that are poor.

**What to remember**
- Frozen BERT is not automatically better than a simple word-count model; fine-tuning is what gave the lift.
- Always ask "is it better than the baseline, by how much, with what range, and at what cost?"
- One fine-tuning run is not enough to know its exact score (Days 9 and 10 showed how much runs can differ), so treat 0.902 as "about 0.90".
- Negation ("not bad") is hard for all three models.

**Try it:** `pip install torch transformers`, then `python -m src.train_day13` (about 30 minutes), then `python -m src.sentiment_service`.

---

## 4k. Day 14: an LLM reads the reviews and answers questions

**The new problem.** Days 12 and 13 gave one label per review. But someone running the store wants to know *what people keep talking about*, and wants to ask a chatbot "why did this product get returned?" without reading 1,000 reviews. Day 14 uses a **large language model (LLM)** for both jobs.

**Summaries: many reviews, one theme.** A model cannot read 1,000 reviews at once; it has a word limit. So we **chunk** the reviews into groups of at most 180 words, ask the model to shorten each chunk, sort the short versions into two piles by keyword rules ("What customers like" and "Common complaints"), and ask the model to shorten each pile again. Every theme keeps its **review count**, so you can check the story against the evidence. Real output from the 30 bundled reviews: the headphones got six positive comments about sound, battery and pairing, and four complaints about Bluetooth drops, touch controls and peeling ear pads.

**Chatbot: answer only from what we know.** An LLM can write fluent nonsense. In customer support a confident lie is worse than "I don't know". So the system prompt carries the rule *answer only from the approved product and policy information*, and tells the model to hand off to a specialist when the answer is missing. We also pass only the catalog lines that match the product and the words in the question (**retrieval**), plus the last ten turns of the conversation, so the prompt stays small and "and the returns policy?" still makes sense.

**Keys and cost.** The `LLMClient` reads `GOOGLE_API_KEY` or `GEMINI_API_KEY` from the environment (copy `.env.example`); no key is written in code or logs. A key is only needed for live Gemini answers. The summaries and offline tests use fake objects, so you can learn the pattern without spending money.

**Try it:** `python -m src.assistant summaries`, then `python -m src.assistant ask "What do owners complain about?" --product RM-AUDIO-01`. Open `notebooks/11_day14_llm_assistant.ipynb` for the saved outputs. Full write-up: `docs/DAY14_INCREMENT.md`.

---

## 4l. Day 15: diffusion draws the marketing pictures

**The new problem.** The catalog already describes every product, but a campaign needs pictures. Booking a photographer for each product and each channel is slow and expensive. Day 15 turns those descriptions into **on-brand images** with Stable Diffusion.

**Session 1 — what diffusion actually does.** Imagine a picture made entirely of TV static. The model was trained to take slightly noisy pictures and make them a little less noisy, over and over, until a clear image appears. We give it text instead of a starting picture, and it uses that text as the target while it denoises. `num_inference_steps=30` means thirty small clean-up passes. More steps can look better but cost more time.

**Session 2 — how we control it.** The **positive prompt** says what we want: the product name, its features, a category setting (a desk for headphones, a kitchen counter for the coffee maker) and the RetailMind brand voice. The **negative prompt** says what we do not want: blur, text, logos, distorted details, clutter. **Guidance scale 7.5** tells the model how tightly to follow the prompt; too low and it ignores the brief, too high and the image looks forced.

**Session 3 — why seeds matter.** The model's first noise pattern comes from a random **seed**. Same prompt plus same seed gives the same image, so an approved look can be reproduced next month. We saved nine briefs — three products times three styles (`catalog`, `lifestyle`, `social`) — in `data/prompt_library.json`, with fixed seeds like 101 and 202. Change the seed only when you deliberately want a new variation.

**Try it:** `python -m src.creative prompts` prints the library without downloading anything. On a GPU machine, `python -m src.creative generate --product RM-AUDIO-01 --style catalog` writes a PNG to `reports/marketing/` and a traceable manifest to `reports/marketing_assets.json`. The 28 offline tests use a fake pipeline, so they work on any laptop. Full write-up: `docs/DAY15_INCREMENT.md`; saved walkthrough: `notebooks/12_day15_diffusion_marketing.ipynb`.

---

## 4m. Day 16: variations from a photo, and a short promo clip

**The new problem.** Day 15 made images from words alone. A campaign often starts with an approved product photo instead, and wants a family of variations plus a short clip. Day 16 reuses the catalog prompts but begins with a real picture.

**Session 1 — img2img and strength.** In text-to-image the model starts from pure noise. In **img2img** it starts from our catalog photo. The `strength` setting says how far we let it wander: `0.35` keeps the original mostly intact, `0.75` reinterprets it. The prompt still steers the result, so the variations stay on brand.

**Session 2 — a controlled sweep.** We try three strengths (`0.35`, `0.55`, `0.75`) and three guidance scales (`5`, `7.5`, `10`), always with the same seed. Because only those two numbers change, we can actually see what each one does. A contact sheet puts the nine results side by side so a person — not the model — picks the winner.

**Session 3 — clip and curation.** We take three approved stills, blend the pixels between them one step at a time, and save the sequence as an animated GIF. That is a real short promo clip without adding a video package. The chosen filenames are written in `data/campaign_selections.json`, so `python -m src.creative curate` rebuilds the campaign set from the manifest later.

**Try it:** `python -m src.creative variations --dry-run` shows which init images would be used without loading a model. On a GPU machine, `variations`, then `clip --select ...`, then `curate` produces the asset family. The Kaggle fashion images are not bundled, so the code uses labeled placeholder cards until you drop the real files into `data/fashion_product_images/images/`. Full write-up: `docs/DAY16_INCREMENT.md`; saved walkthrough: `notebooks/13_day16_variations_video.ipynb`.

---

## 4n. Day 17: voice replies and search by text or picture

**The new problem.** Day 14 wrote grounded support answers, and Days 15–16 generated images and clips. Customers still have to read those answers, and shoppers still have to find products by typing the right words. Day 17 adds a voice channel and lets a picture act as a search query.

**Session 1 — TTS.** Text-to-speech turns the assistant's written answer into audio. We use Hugging Face SpeechT5 through `transformers`, trim long replies so they sound natural, and write a standard mono WAV file. `python -m src.assistant speak "How long does the battery last?" --product RM-AUDIO-01` speaks one grounded answer; `--dry-run` prints the reply without loading a model.

**Session 2 — CLIP embeddings.** CLIP learns to put a description and a picture of the same thing near each other in a shared numeric space. We embed each product's catalog text and its catalog image, normalize both vectors, and save them in `reports/clip_index.json`. Normalizing means ranking can use a simple dot product, called cosine similarity.

**Session 3 — multimodal search.** A text query is compared with product text; an image query is compared with product photos; using both blends the two query vectors 50/50. The same search is available as a catalog UX (`python -m src.multimodal search ...`) and inside the assistant (`python -m src.assistant search ...`). Together with Days 12–16, this completes the generation track: text, image, video, voice and multimodal search.

**Try it:** `python -m src.multimodal build` creates the index, then try `python -m src.multimodal search "wireless headphones"` and `python -m src.assistant speak "How long is the warranty?" --dry-run`. The 15 Day 17 offline tests use fake TTS and CLIP components, so they need no model download. Full write-up: `docs/DAY17_INCREMENT.md`; saved walkthrough: `notebooks/14_day17_voice_clip_search.ipynb`.

---

## 4o. Day 18: a searchable knowledge base for grounded answers

**The new problem.** The assistant can answer from a small catalog, but real support also needs policies, FAQs, and lots of product metadata. If we stuff everything into a prompt, it gets noisy and expensive. Day 18 builds the retrieval layer first: store knowledge as vectors, then fetch only the most relevant chunks.

**Session 1 — Corpus collection.** We gather product catalog entries, store policies, brand voice, and optional Kaggle `styles.csv` rows into one corpus. Every document keeps metadata like source file, product id, or policy id so a retrieved chunk can be traced back to where it came from.

**Session 2 — Chunking and embeddings.** Long text is split into overlapping chunks with LangChain's text splitter. Overlap prevents important facts from being cut at a boundary. Each chunk is embedded with a sentence-transformer model, turning text meaning into a numeric vector.

**Session 3 — Vector DB and semantic search.** We store vectors in FAISS and run top-k similarity search. A query like "How do I return an unused item?" should pull return-policy chunks even if the words are not an exact match. The index is saved to disk so Day 19 can retrieve from it before generating an answer.

**Try it:** `python -m src.rag build` creates the local FAISS index, then `python -m src.rag search "How do I return an unused item?"` inspects top results. The 9 Day 18 tests use fake embeddings, so they run offline. Full write-up: `docs/DAY18_INCREMENT.md`.

---

## 4p. Day 19: grounded RAG answers with sources

**The new problem.** Day 18 can find relevant chunks, but staff and customers still need a clear answer. If we let the LLM answer freely, it may sound confident and still be wrong. Day 19 wires retrieval into generation and forces the answer to stay inside the retrieved evidence.

**Session 1 — RAG chain.** A question retrieves top-k chunks from the Day 18 FAISS store. Those chunks are formatted into a context block with source labels and passed into a LangChain prompt.

**Session 2 — Grounded prompt and citations.** The prompt tells the LLM: answer only from context, cite source labels, and never invent facts. The response includes the supporting passages so a human can verify it.

**Session 3 — Hallucination checks and replacement.** We test normal questions and missing-context questions like "Do you sell spaceships?" The assistant should refuse to guess when evidence is missing. This grounded RAG chatbot replaces the Day 14 ungrounded assistant path in the main CLI/service.

**Try it:** `python -m src.assistant ask "How do I return an unused item?" --show-sources`. The 5 Day 19 tests use fake embeddings and a recording LLM, so they run offline. Full write-up: `docs/DAY19_INCREMENT.md`.

---

## 4q. Day 20: hybrid search, re-ranking and RAG evaluation

**The new problem.** Vector search finds passages with similar meaning, but it can miss an exact product code or policy phrase. It can also return a useful passage below less useful ones. Day 20 combines keyword and vector retrieval, then asks a cross-encoder to sort the best candidates for the question.

**Session 1 — Hybrid retrieval.** TF-IDF finds chunks that share important words with the query. FAISS finds chunks with similar embeddings. Reciprocal-rank fusion combines their ranks, so the two search scores do not have to use the same scale.

**Session 2 — Re-ranking.** A sentence-transformers CrossEncoder scores each `(question, passage)` pair in the candidate pool. This pairwise model is slower than vector search, so it only reorders a short list (up to 20 candidates) and passes the best four chunks to the existing grounded prompt.

**Session 3 — Measure the change.** `data/rag_evaluation.json` contains six product and policy questions, reference answers, and the IDs of the documents expected to answer them. Recall@k measures whether an expected document appears in the retrieved list; MRR@k rewards finding it near the top. The full evaluator also scores faithfulness and answer relevancy with RAGAS for both the Day 19 baseline and the Day 20 configuration.

**Try it:** `python -m src.rag search "How much does express delivery cost?" --mode hybrid --rerank`, then run `python -m src.rag evaluate`. The full run needs the configured Gemini API key and sends its benchmark prompts, answers, and retrieved product/policy passages to the model for RAGAS judging. `python -m src.rag evaluate --retrieval-only` skips answer generation and RAGAS; it still needs the local embedding and cross-encoder weights. The full results are saved to `reports/day20_evaluation.json`, and the assistant uses the winning configuration from that report. Full write-up: `docs/DAY20_INCREMENT.md`.

---

## 4r. Day 21: an agent that can use tools

**The new problem.** A support chatbot can explain a return policy, but it cannot look up a real order or check a product code. Day 21 gives the assistant a few small tools that it can call when the question needs an action.

**Session 1 — Tools.** A tool is an ordinary Python function with a clear name and description. `check_order_status` looks up an invoice number. `check_inventory` looks up a stock code. The tools read the Online Retail CSV and return a short answer. If nothing matches, they say so instead of making up a result.

**Session 2 — The agent.** An agent is a program that decides which tool to use. LangChain sends the user's question to Gemini. Gemini chooses a tool and fills in its argument, such as `536365` for an invoice or `85123A` for a stock code. The program runs the function and sends the result back to Gemini for a final answer.

**Session 3 — Tools plus RAG.** The agent also has a `search_knowledge_base` tool. It uses the Day 18–20 RAG system for product and policy questions. This means one assistant can both answer a policy question and take an order or inventory action.

**Try it:**

```bash
python -m src.assistant ask "What is the status of invoice 536365?"
python -m src.assistant ask "How many units moved for stock code 85123A?"
python -m src.assistant ask "Check invoice 536365 and tell me the return policy?"
```

The bundled CSV is only a small teaching sample. Replace it with the full Online Retail II file when you want more transactions. Live agent answers need `GOOGLE_API_KEY`; the tool functions and all tests can run without a live API. Full write-up: `docs/DAY21_INCREMENT.md`.

---

## 5. The model zoo: what each model is, in one or two lines

First, two families of problem:
- **Classification:** the answer is a group. "Will this customer leave: yes or no?" This is our project.
- **Regression:** the answer is a number. "What will this customer's monthly bill be?" See `src/regression_demo.py`.

| Model | Type | How it thinks | Good at | Watch out for |
| --- | --- | --- | --- | --- |
| **Linear Regression** | regression | draws the best straight line through the data and predicts a number from it | predicting numbers (a bill, a price) when the pattern is roughly a straight line | not for yes/no answers |
| **Logistic Regression** | classification | adds up weighted clues and turns the total into a probability | a fast, explainable baseline | cannot learn curved patterns on its own |
| **K-Nearest Neighbours** | classification | "find the 31 most similar customers; copy what most of them did" | simple, no training | slow on big data; needs scaled columns; no `class_weight` |
| **Naive Bayes** | classification | uses probability rules, assuming every clue is independent of the others | very fast, works with little data | the "independent clues" assumption is often wrong (here it flags many false alarms) |
| **SVM** | classification | finds the widest possible gap between the two groups | medium-size data with clear separation | slow to tune; hard to explain |
| **Decision Tree** | classification | a flowchart of yes/no questions | easy to read | one tree overfits easily |
| **Random Forest** | bagging | hundreds of different trees vote | strong all-rounder, hard to break | less readable than one tree |
| **Extra Trees** | bagging | like a Random Forest but splits are chosen more randomly | fast, sometimes less overfitting | slightly less accurate here |
| **Bagging** | bagging | many copies of one model, each trained on a random sample, then vote | calms down a jumpy model | needs a decent base model |
| **AdaBoost** | boosting | after each tree, give the customers it got wrong more weight | simple boosting | sensitive to noisy data |
| **Gradient Boosting** | boosting | each new tree predicts the **errors** of the trees before it | often very accurate | slower; easy to overfit if run too long |
| **Hist Gradient Boosting** | boosting | the same, but groups numbers into bins so it is much faster | bigger data | same care as Gradient Boosting |
| **Neural network (ANN)** | deep learning | layers of small weighted-sum neurons, trained by repeatedly nudging the weights to reduce the error | images, sound, text, very large data | needs more care on tables (scaling, early stopping, dropout); here it did not beat the tree models (see section 4b) |
| **CNN (convolutional neural network)** | deep learning | slides small learned filters over a picture to find edges, then shapes, keeping which pixels are neighbours | images | needs many pictures; real photos need augmentation; see section 4c |
| **XGBoost** | boosting | a fast, polished, popular version of Gradient Boosting | winning data competitions; handles missing values | extra install; many settings |

**Which one should you use?** There is no best model for every problem. You try several on the **same** data with the **same** fair test, and let the numbers decide, which is exactly what Days 2 to 4 did. On this data the tree-based models won by a small margin, and the simple Logistic Regression was surprisingly close.

---

## 6. The whole story in one table

| Day | Model | Recall | Precision | F1 |
| --- | --- | ---: | ---: | ---: |
| 1 | Logistic Regression | 0.559 | 0.657 | 0.604 |
| 2 | Random Forest | 0.791 | 0.526 | 0.632 |
| 3 | Random Forest, tuned | 0.797 | 0.517 | 0.627 |
| 4 | Bagging, tuned (winner of the fair comparison) | 0.773 | 0.546 | 0.640 |

Notice: the **big** gain came from understanding the problem (use `balanced` so we catch leavers). The later days gave small steady gains. In real projects that is normal.

---

## 7. Words to remember

| Word | Meaning |
| --- | --- |
| Feature | one column of clues about a customer |
| Target | the answer column we predict (`Churn`) |
| Train / test split | study part vs locked-away exam part |
| Pipeline | preparation steps + model joined into one object |
| One-hot encoding | turning a text column into 0/1 columns |
| Scaling | putting number columns on a similar size |
| Recall | of the real leavers, how many we caught |
| Precision | of the people we flagged, how many really left |
| F1 | one number balancing precision and recall |
| ROC-AUC | how well the model ranks leavers above stayers |
| Hyperparameter | a setting chosen before training |
| Cross-validation | scoring on 5 different splits and averaging |
| Overfitting | great on training data, worse on new data |
| Underfitting | too simple to learn the pattern |
| PCA | squashing many columns into fewer |
| Chunking | splitting long text into pieces that fit a model's word limit |
| Grounding | forcing an LLM to answer only from supplied facts, not from memory |
| Retrieval | picking the few relevant documents to put in a prompt |
| Prompt | the instructions and facts sent to an LLM before the user's question |
| Diffusion | making an image by repeatedly removing noise from random static |
| Negative prompt | a list of unwanted features that steers generation away from mistakes |
| Guidance scale | how strongly the model follows the prompt |
| Seed | the number that fixes the starting noise, making an image reproducible |
| Img2img | generation that starts from an existing picture instead of pure noise |
| Strength | how much an img2img run may change the starting picture |
| Interpolation | making in-between frames by blending two images a little at a time |
| Curation | a human choosing the approved assets and recording those choices |
| TTS | text-to-speech, turning written words into audio |
| CLIP | a model that maps text and images into the same vector space |
| Embedding | a list of numbers that represents meaning in a comparable form |
| Cosine similarity | a similarity score based on the angle between two vectors |
| Multimodal search | searching with more than one kind of input, such as text plus an image |
| RAG | retrieval-augmented generation: fetch relevant facts before generating an answer |
| Chunk | a small piece of a document stored for retrieval |
| Vector database | a store built to find vectors that are close in meaning |
| FAISS | a fast library for similarity search over vectors |
| Grounding | forcing an answer to use retrieved evidence instead of guessing |
| Citation/source | the retrieved passage or document label that supports an answer |
| Hallucination | when a model gives a confident but unsupported or false answer |
| Bagging / boosting | trees that vote together / trees that fix each other's mistakes |
| Tool | an ordinary function an agent is allowed to call |
| Agent | a program that chooses a tool and uses its result to answer |
| Function calling | the model fills in a function's arguments, then the program runs it |
| Cross-encoder | a model that reads a question and passage together to score their match |
| RAGAS | checks for whether a RAG answer uses its evidence and answers the question |

---

## 8. Try it yourself (best way to learn)

1. Run `python -m src.train` and open `models/metrics.json`. Find the four numbers of the confusion matrix and check recall by hand.
2. In `train_day2.py` remove `class_weight="balanced"` from the Random Forest and rerun. What happens to recall?
3. In `train_day3.py` add `20` to the `n_estimators` list and rerun. Did the best settings change?
4. In `features.py` add a new column of your own idea and look at `train_day4.py` Step 1 to see if it helps.
5. Change `THRESHOLD` in `config.py` from 0.5 to 0.4 and rerun `python -m src.train`. Recall goes up, precision goes down. Why? (Hint: a lower cut-off flags more customers as "will leave".)
6. Open `notebooks/11_day14_llm_assistant.ipynb` and change the fake LLM reply. Does the prompt still contain the product facts? Why does that matter?
7. Run `python -m src.assistant ask "Does it come in blue?" --product RM-AUDIO-01`. The catalog does not say, so the chatbot should hand off instead of guessing.
8. Run `python -m src.creative prompts --style social` and compare the three prompts. What changed, and what stayed on brand?
9. On a GPU machine, generate the same brief twice and then once with `--seed 999`. Which two images match, and why?
10. Run `python -m src.creative variations --dry-run`. What is the init source for each product, and how would you switch it to real Kaggle photos?
11. After a variation sweep, compare strength `0.35` with `0.75`. Which stays closer to the catalog photo, and which is more creative?
12. Run `python -m src.assistant speak "How long is the warranty?" --dry-run`. Why does dry run need no TTS model?
13. Build the CLIP index, then search with text only and with the same text plus a product image. Which mode feels more useful for "something like this"?
