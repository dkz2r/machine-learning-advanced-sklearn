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
- plot first
- naive model
- more than one type of error
- sklearn model
- mention that the model optimises for MSE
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


### Dimensionality reduction: PCA and reconstruction error
-> Make it callout :::callout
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



::::::::::::::::::::::::::::::::::::: challenge

## Thought Experiment: Finding the best Method

A research group studies a real life classification task. They create a big data set based on past observations, create a sophisticated scoring system to measure success and try out hundreds of different classification algorithms, each with numerous different configurations. Finally, they select the algorithm and configuration that scores highest. Can they be sure that this is the best method?

There can be multiple problems with this approach, to name a few:
- The type of data or balance of the data may change in future observations, changing the problem over time: Data becomes *stale*.
- The method will optimise towards the scoring system and may decouple from the real life expectations: *Reward Hacking* or more generally *Goodhart's law*
- Indiscriminately testing a large amount of methods against the same benchmark may lead to a type of "overfitting" where the best method is not the best method for the problem but the best method for the data set.

## Challenge 1: Can you do it?

- Do gradient descent by hand on a different data set (?)
- Use another data set?
- Try different metrics

:::::::::::::::::::::::: solution


:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: challenge

## Challenge 2: Try a different metric

The mean absolute error is the average length of the error lines, without squaring them.
Calculate it for the line drawn by hand and for the linear regression model with `mean_absolute_error` from `sklearn.metrics`. Compare the results with the root mean squared error. Why is the root mean squared error larger?

:::::::::::::::::::::::: solution

```python
from sklearn.metrics import mean_absolute_error

print(mean_absolute_error(X1, X1_naive))
print(mean_absolute_error(X1, X1_linear))
```

The mean absolute error is about 338 grams for the line drawn by hand and about 313 grams for the linear regression model. The root mean squared errors are 417 and 393 grams. Squaring gives large errors more weight, so a few penguins that are far from the line raise the root mean squared error more than the mean absolute error.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: challenge

## Challenge 3: Read a confusion matrix

A classifier is tested on 1000 samples. This is its confusion matrix:

```
[[940  10]
 [ 20  30]]
```
The rows are the actual classes, the columns the predicted classes, each in the order negative, positive.

1. Calculate accuracy, precision, recall and the F1 score by hand.
2. Check your results with the functions from `sklearn.metrics`. These two arrays reproduce the confusion matrix above:

```python
import numpy as np

actual = np.array([0] * 950 + [1] * 50)
predicted = np.array([0] * 940 + [1] * 10 + [0] * 20 + [1] * 30)
```

3. Which of the four numbers would you report, and why?

:::::::::::::::::::::::: solution

By hand:

- accuracy: (940 + 30) / 1000 = 0.97
- precision: 30 / (30 + 10) = 0.75
- recall: 30 / (30 + 20) = 0.60
- F1 score: 2 * 0.75 * 0.60 / (0.75 + 0.60) = 0.67

With scikit-learn:

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print(accuracy_score(actual, predicted))
print(precision_score(actual, predicted))
print(recall_score(actual, predicted))
print(f1_score(actual, predicted))
```

Only 50 of the 1000 samples are positive, so the accuracy is high even though the classifier misses 20 of the 50 positives. Precision, recall and the F1 score describe how well the positive class is found.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

## Figures


::::::::::::::::::::::::::::::::::::: keypoints

-

::::::::::::::::::::::::::::::::::::::::::::::::


::::::::::::::::::::::::::::::::::::: Additional Resources

- The standard library sklearn has a very useful [user guide](https://scikit-learn.org/stable/model_selection.html)

::::::::::::::::::::::::::::::::::::::::::::::::