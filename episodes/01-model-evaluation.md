---
title: ''
teaching: 10
exercises: 2
---

:::::::::::::::::::::::::::::::::::::: questions

- What are fundamental types of machine learning models?
- What makes a model good and useful?
- Do humans overfit?

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: objectives

- Recapitulate machine learning fundamentals
- Quantify the performance of a machine learning model
- Critically engage with different metrics of quality

::::::::::::::::::::::::::::::::::::::::::::::::

## Introduction

Models are representations of the world. They are used to think about the world in an abstract sense.
Machine learning models are built not from a human understanding of the world but by inferring structure and relationships from observed data.
Machine learning is typically understood either as unsupervised learning, which searches for structure in a data set $X$, and supervised learning which tries to model a relationship $f: X \rightarrow Y$.

## Building and Evaluating Simple Models

In each example we compare a scikit-learn model with a naive model a human could build by looking at a plot. All examples use the Palmer penguins data set.

### The Palmer penguins data set

The *Palmer penguins* data set contains measurements of 344 penguins from three islands of the Palmer Archipelago in Antarctica. The data were collected between 2007 and 2009 by Dr. Kristen Gorman and the Palmer Station Long Term Ecological Research program and are published under a CC0 license in the [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) package.

Each row describes one penguin: its species (Adélie, Chinstrap or Gentoo), the island it was observed on, its bill length and bill depth in millimetres, its flipper length in millimetres, its body mass in grams, and its sex.

![The three penguin species in the data set. Artwork by @allison_horst](fig/01-model-evaluation/lter_penguins.png){alt='Drawing of a Chinstrap, a Gentoo and an Adélie penguin' width='400'}

### Regression: linear regression and loss

```python
import util

x_name, y_name = util.REGRESSION_COLUMNS
data = util.load_data(util.REGRESSION_COLUMNS)

X0, X1 = data[x_name], data[y_name]
util.plot_data(X0, X1)
```

![Body mass against flipper length for every penguin](fig/01-model-evaluation/regression-data.png){alt='Scatter plot of body mass against flipper length'}

Each point is one penguin based on its flipper length and body mass.
Penguins with longer flippers tend to be heavier.

With this data different models can be constructed. For example: Can a model predict the body mass of a penguin from its flipper length?

```python
from sklearn.metrics import root_mean_squared_error

X1_naive = 40*X0 - 3800  # slope and intercept guessed from the scatter plot
util.plot_regression_errors(X0, X1, X1_naive)
```

![Errors of the line drawn by hand](fig/01-model-evaluation/regression-naive.png){alt='Scatter plot with the hand-drawn line and a red error line for every penguin'}

The mean squared error takes the average of the square of the length of each error line. So, if one error line has length 1, another has length 10, the mean squared error is the average of 1 and 100, so 50.5. Taking the square means punishing one big error more harshly than two small ones. But it is also important for gradient-based optimization.

```python
from sklearn.metrics import mean_squared_error, root_mean_squared_error

print(mean_squared_error(X1, X1_naive))
```

```output
174255.99415204677
```

What do you observe looking at this number?

The number in this small example with two error lines is not very intuitive either - One error line has length 1, the other length 10, why does the model have an error of 50.5? The *root mean squared error* is more intuitive here; it removes the quadratic scaling introduced before by taking the root of the mean square error, about 7.1. This is somewhere between 1 and 10, but it is higher than just the average: The big error of 10 is judged more harshly. We can observe the same thing in our own dataset. Look at how the result gets easier to interpret using root mean squared error:

```python
print(root_mean_squared_error(X1, X1_naive))
```

```output
417.439809016877
```

Now, instead of guessing the line by ourselves, we can make scikit-learn estimate it.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit(data[[x_name]], X1)
X1_linear = model.predict(data[[x_name]])
```

How large is the error of our model?

```python
print(root_mean_squared_error(X1, X1_linear))
```

```output
393.1236269264685
```

Let's see the errors on the graph again:

```python
util.plot_regression_errors(X0, X1, X1_linear)
```

![Errors of the linear regression model](fig/01-model-evaluation/regression-linear.png){alt='Scatter plot with the linear regression line and a red error line for every penguin'}

So, the model does not draw this line by eye as we do. Instead, `LinearRegression` calculates the slope and intercept of the line that minimizes the MSE. The metric the model optimizes during training is the MSE, but we use the RMSE when reporting the results, since its unit is grams instead of squared grams and it is easier to read.

### Classification: logistic regression and accuracy


```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Have a look at the data
plt.scatter(X[:, 0], X[:, 2], c=y)
plt.show()

naive = np.where(X[:, 2] < 5, 1, 2)  # if sepal + petal length > 9.5 then class 1 else class 2
model = LogisticRegression().fit(X, y)

accuracy_score(y, model.predict(X))
accuracy_score(y, naive)
```

::::::::::::::::::::::::::::::::::::: callout

## Dimensionality reduction: PCA and reconstruction error

```python
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

X = load_iris().data  # all four features

pca = PCA(n_components=2).fit(X)
X_pca = pca.inverse_transform(pca.transform(X))

X_naive = X.copy()
X_naive[:, 2:] = 0  # keep only the first two dimensions

print("PCA error:  ", ((X - X_pca) ** 2).mean())
print("naive error:", ((X - X_naive) ** 2).mean())
```

::::::::::::::::::::::::::::::::::::::::::::::::


::::::::::::::::::::::::::::::::::::: challenge

## Thought Experiment: Finding the best Method

A research group studies a real life classification task. They create a big data set based on past observations, create a sophisticated scoring system to measure success and try out hundreds of different classification algorithms, each with numerous different configurations. Finally, they select the algorithm and configuration that scores highest. Can they be sure that this is the best method?

There can be multiple problems with this approach, to name a few:
- The type of data or balance of the data may change in future observations, changing the problem over time: Data becomes *stale*.
- The method will optimise towards the scoring system and may decouple from the real life expectations: *Reward Hacking* or more generally *Goodhart's law*
- Indiscriminately testing a large amount of methods against the same benchmark may lead to a type of "overfitting" where the best method is not the best method for the problem but the best method for the data set.

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: challenge

## Challenge 1: Try a different metric

Squaring makes all errors positive, but it also gives more weight to larger errors.

1. How can we prevent positive and negative errors from cancelling each other without squaring them? Using your idea, calculate the mean error for the hand-drawn line (`X1_naive`), as well as for the line drawn by our linear regression model (`X1_linear`).

:::::::::::::::::::::::: hint

scikit-learn already has a function for this. Have a look at the
[regression metrics](https://scikit-learn.org/stable/api/sklearn.metrics.html#regression-metrics)
and find the one that fits.

:::::::::::::::::::::::::::::::::

2. Let's say we have two food delivery apps that predict the delivery time.
The table below shows the errors for five orders in minutes (+ is late, - is early).

| Order | App A | App B |
|-------|-------|-------|
| 1     | +8    | +2    |
| 2     | -12   | -2    |
| 3     | +10   | +3    |
| 4     | -9    | -3    |
| 5     | +11   | +35   |

The MAE and RMSE values of these errors are:

|      | App A | App B |
|------|-------|-------|
| MAE  | 10.0  | 9.0   |
| RMSE | 10.1  | 15.8  |

Which app would you choose? What might be the reason that the RMSE of App B is much greater than its MAE, while the two metrics are almost equal in App A?


:::::::::::::::::::::::: solution

1. We take the absolute value of the errors instead of squaring them. Then we take the
average of these values. Since all values are positive now, they cannot cancel each other out. This is called the mean absolute error (MAE).

```python
from sklearn.metrics import mean_absolute_error

print("hand-drawn line:", mean_absolute_error(X1, X1_naive))
print("linear regression:", mean_absolute_error(X1, X1_linear))
```

```output
hand-drawn line: 337.5438596491228
linear regression: 313.0018359916963
```

    We can say that the model is off by about 313 g on average. So the MAE is useful, since it is easy to interpret.

2. The answer depends on the chosen metric: Based on the MAE, App B is better (9.0 < 10.0), based on the RMSE, App A (10.1 < 15.8) is better. App B's timing is mostly spot on, but one order was 35 minutes late. When we square the errors, this single error grows a lot and pulls the RMSE up. App A's errors are similar to each other, which makes its MAE and RMSE very close to each other.

    So there is no single right answer; it depends on what the large error is. If the 35 minutes were an exceptional problem on the driver's way, we do not want it to decide the whole evaluation, we look at the MAE and choose App B. If it is an error the app makes regularly, or if a long delay is not acceptable for the customers, we look at the RMSE and choose App A.

    In general, the larger the gap between the RMSE and the MAE, the more unevenly the errors
are distributed.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: challenge

## Challenge 2: Read a confusion matrix

A classifier is tested on 1000 samples. This is its confusion matrix:

```
[[945   5]
 [ 35  15]]
```

Note that scikit-learn's confusion matrix follows this schema:

```
[[TN  FP]
 [FN  TP]]
```

So the rows are the actual classes, the columns the predicted classes, each in the order negative, positive.

The four metrics are calculated from these values:

$$\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{precision} = \frac{TP}{TP + FP}$$

$$\text{recall} = \frac{TP}{TP + FN}$$

$$\text{F1 score} = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$

1. Calculate accuracy, precision, recall and the F1 score by hand.
2. Check your results with the functions from `sklearn.metrics`. These two arrays reproduce the confusion matrix above:

```python
import numpy as np

actual = np.array([0] * 950 + [1] * 50)
predicted = np.array([0] * 945 + [1] * 5 + [0] * 35 + [1] * 15)
```

3. What do these four values tell you about the model? Which kind of error does it make more often?

:::::::::::::::::::::::: solution

1. By hand:

- accuracy: (945 + 15) / 1000 = 0.96
- precision: 15 / (15 + 5) = 0.75
- recall: 15 / (15 + 35) = 0.30
- F1 score: 2 * 0.75 * 0.30 / (0.75 + 0.30) = 0.43

2. With scikit-learn:

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("accuracy:", accuracy_score(actual, predicted))
print("precision:", precision_score(actual, predicted))
print("recall:", recall_score(actual, predicted))
print("f1-score:", f1_score(actual, predicted))
```

```output
accuracy: 0.96
precision: 0.75
recall: 0.3
f1-score: 0.42857142857142855
```

3. Our accuracy is very high (0.96), but the reason for that is that only 50 samples out of 1000 are positive: a model that always says "not positive" would also get an accuracy of 0.95.

   Our precision shows that the model is right 3/4 of the time when it predicts positive.

   The recall is very low (0.30): only 15 out of 50 positives are found, while 35 are missed. So the misclassifications of this model mostly consist of false negatives. The model rarely predicts positive.

   The F1 score (0.43), on the other hand, reflects the imbalance between precision and recall.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: challenge

## Challenge 3: Evaluate models on another dataset

Repeat the steps we have learned so far, using the iris dataset.
This dataset consists of 150 flowers of 3 different species: setosa, versicolor and virginica. For each flower, four things are measured: sepal length, sepal width, petal length and petal width, in centimeters.

The code below loads the data, plots it and creates a model that predicts the petal width from the petal length.

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression

iris = load_iris(as_frame=True)

X0 = iris.data["petal length (cm)"]
X1 = iris.data["petal width (cm)"]
util.plot_data(X0, X1)

model = LinearRegression().fit(iris.data[["petal length (cm)"]], X1)
X1_linear = model.predict(iris.data[["petal length (cm)"]])
```

1. Is this a regression or a classification task?

2. How would you evaluate this model? Choose a metric, calculate it and interpret the result.

:::::::::::::::::::::::: hint

Think about what the model predicts: a number or a class? Then recall which metrics we used for this kind of task.

:::::::::::::::::::::::::::::::::

:::::::::::::::::::::::: solution

1. This is a regression task. The model predicts a number (the petal width in cm), not a class.

2. For a regression task, we need a metric that measures how far the predictions are from the actual values, for example the RMSE or the MAE. Both are fine here.

```python
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

print("RMSE:", root_mean_squared_error(X1, X1_linear))
print("MAE:", mean_absolute_error(X1, X1_linear))
```

```output
RMSE: 0.20510316719883478
MAE: 0.15647051371014092
```

    When we take MAE into consideration, the model is off by about 0.16 cm. The RMSE (0.21 cm) gives more weight to large errors, so we choose it if large errors are especially bad for us. The two values are close to each other, so there are no very large errors. The petal widths are between 0.1 and 2.5 cm, so this is a small error.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: challenge

## Challenge 4: Evaluate another model

We stay with the iris dataset. The code below plots two other measurements of the flowers and creates a model that predicts whether a flower is a versicolor.

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris(as_frame=True)
species = iris.target_names[iris.target]

F0 = iris.data["sepal length (cm)"]
F1 = iris.data["sepal width (cm)"]
util.plot_classes(F0, F1, species)

features = iris.data[["sepal length (cm)", "sepal width (cm)"]]
actual = species == "versicolor"

model = LogisticRegression().fit(features, actual)
predicted = model.predict(features)
```

1. Is this a regression or a classification task?

2. How would you evaluate this model? Choose your metrics, calculate them and interpret the results.

:::::::::::::::::::::::: hint

How many of the 150 flowers are versicolor? What would the accuracy of a model be that never says "versicolor"?

:::::::::::::::::::::::::::::::::

:::::::::::::::::::::::: solution

1. This is a classification task: the model predicts a class (versicolor or not), not a number. Do not let the name confuse you: `LogisticRegression` is a classification model.

2. We look at the confusion matrix and calculate the accuracy, precision, recall and F1 score.

```python
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

print(confusion_matrix(actual, predicted))
print("accuracy:", accuracy_score(actual, predicted))
print("precision:", precision_score(actual, predicted))
print("recall:", recall_score(actual, predicted))
print("f1-score:", f1_score(actual, predicted))
```

```output
[[90 10]
 [33 17]]
accuracy: 0.7133333333333334
precision: 0.6296296296296297
recall: 0.34
f1-score: 0.44155844155844154
```

    The accuracy is 0.71, which does not look bad. But only 17 of the 50 versicolor flowers are found and 33 are missed, so the recall is 0.34. When the model says "versicolor", it is right in 17 of 27 cases, so the precision is 0.63. The F1 score (0.44) reflects this, while the accuracy does not. A model that never says "versicolor" would also get an accuracy of 100 / 150 = 0.67. So the accuracy alone hides how weak the model is.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

## Figures


::::::::::::::::::::::::::::::::::::: keypoints

-

::::::::::::::::::::::::::::::::::::::::::::::::


::::::::::::::::::::::::::::::::::::: Additional Resources

- The standard library sklearn has a very useful [user guide](https://scikit-learn.org/stable/model_selection.html)

::::::::::::::::::::::::::::::::::::::::::::::::