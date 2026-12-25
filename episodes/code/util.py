import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from matplotlib.colors import ListedColormap
from pathlib import Path
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

MODEL_PATH = "JiaqiLee/imdb-finetuned-bert-base-uncased"
MOVIE_REVIEW = (
    "The movie depicted well the psychological battles that Harry Vardon "
    "fought within himself, from his childhood trauma of being evicted to "
    "his own inability to break that glass ceiling that prevents him from "
    "being accepted as an equal in English golf society."
)

# Dataset used in the episodes
DATA_FILE = Path(__file__).parent.parent / "data" / "penguins.csv"
REGRESSION_COLUMNS = ["flipper_length_mm", "body_mass_g"]  # x, y
CLASSIFICATION_COLUMNS = ["bill_length_mm", "bill_depth_mm"]
CLASS_COLUMN = "species"

THRESHOLDS = np.linspace(0.01, 0.99, 99)


def load_iris_2d():
    iris = load_iris()
    X, y = iris.data[:, [0, 2]], iris.target  # sepal length and petal length in cm
    return X, y


def load_data(columns):
    data = pd.read_csv(DATA_FILE)
    return data[columns].dropna()


def plot_iris_2d(X, y):
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.grid()
    plt.axis("equal")
    plt.xlabel("Sepal length (cm)")
    plt.ylabel("Petal length (cm)")
    plt.xlim([-1, 10.0])
    plt.ylim([-1, 10.0])
    plt.show()


def plot_data(x, y):
    plt.scatter(x, y)
    plt.grid()
    plt.xlabel(x.name)
    plt.ylabel(y.name)
    plt.show()


def plot_regression_errors(x, y, y_pred):
    mse = mean_squared_error(y, y_pred)
    plt.scatter(x, y, label="true value")
    plt.scatter(x, y_pred, label="predicted value")
    plt.vlines(x, y, y_pred, colors="red", label="error", linewidth=1, linestyle="dotted")
    plt.grid()
    plt.xlabel(x.name)
    plt.ylabel(y.name)
    plt.title(f"MSE = {mse:.3f}, RMSE = {mse ** 0.5:.3f}")
    plt.legend()
    plt.show()


def plot_classification_errors(x, y, actual, predicted, slope=None, intercept=None):
    outcome = np.select(
        [actual & predicted, ~actual & predicted, actual & ~predicted],
        ["true positive", "false positive", "false negative"],
        default="true negative",
    )
    colors = {
        "true positive": "tab:green",
        "false positive": "tab:red",
        "false negative": "tab:orange",
        "true negative": "lightgray",
    }
    for name, color in colors.items():
        mask = outcome == name
        plt.scatter(
            x[mask],
            y[mask],
            color=color,
            edgecolors="black",
            linewidths=0.3,
            label=f"{name} ({mask.sum()})",
        )
    if slope is not None:
        ylim = plt.ylim()
        line_x = np.array([x.min(), x.max()])
        plt.plot(line_x, slope * line_x + intercept, color="black")
        plt.ylim(ylim)
    plt.grid()
    plt.xlabel(x.name)
    plt.ylabel(y.name)
    plt.legend()
    plt.show()


def plot_decision_regions(
    model,
    features,
    actual,
    threshold=0.5,
    labels=("negative", "positive"),
    training_features=None,
):
    """Shade the regions predicted by `model` and plot the points colored by their
    actual class.

    If `training_features` is given, these points are drawn small and gray, so that
    only the points in `features` (the test data) stand out.
    """
    labels = list(labels)
    x_name, y_name = features.columns

    colors = ["sandybrown", "mediumpurple"]
    all_features = features
    if training_features is not None:
        all_features = pd.concat([features, training_features])

    display = DecisionBoundaryDisplay.from_estimator(
        model,
        all_features,
        response_method="predict_proba",
        plot_method="contourf",
        levels=[0, threshold, 1],
        colors=colors,
        alpha=0.3,
    )

    handles = []
    if training_features is not None:
        training_points = display.ax_.scatter(
            training_features[x_name], training_features[y_name], color="darkgray", s=12
        )
        handles = [training_points]
        labels = labels + ["training data"]

    points = display.ax_.scatter(
        features[x_name], features[y_name], c=actual, cmap=ListedColormap(colors), edgecolor="black"
    )

    display.ax_.legend(points.legend_elements()[0] + handles, labels)
    plt.show()


def plot_error_sketch(x, y, y_pred, n=15, seed=0):  # TODO: seed: None / Int
    """Plot a few of the data points with the predicted line and mark two errors,
    one above and one below the line: their length (top) and their square (bottom)."""
    y_pred = pd.Series(y_pred, index=y.index)
    sample = x.sample(n, random_state=seed).sort_values().index
    x, y, y_pred = x[sample], y[sample], y_pred[sample]

    errors = y - y_pred
    alone = ~x.duplicated(keep=False)  # no other point directly above or below

    rising = y_pred.iloc[-1] > y_pred.iloc[0]  # whether the line goes up or not
    marked = [errors[alone].idxmax(), errors[alone].idxmin()]  # one above, one below the line

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)

    for ax, title in zip((top, bottom), ("error", "squared error")):

        ax.plot(x, y_pred, color="black")
        ax.scatter(x, y, zorder=3)

        for i in marked:
            error = abs(errors[i])
            text = f"{error:.0f}" if ax is top else f"{error:.0f}² = {error ** 2:.0f}"
            left = (errors[i] > 0) == rising  # the side where there is no line

            ax.plot([x[i], x[i]], [y[i], y_pred[i]], color="red", linestyle="--")
            ax.annotate(
                text,
                (
                    x[i],
                    (y[i] + y_pred[i]) / 2,
                ),  # text should be written in the middle of the red line
                xytext=(-6 if left else 6, 0),
                textcoords="offset points",
                ha="right" if left else "left",
                va="center",
                color="red",
                fontsize=9,
            )
        ax.margins(y=0.15)  # room for the text
        ax.set_title(title)
        ax.set_ylabel(y.name)
        ax.grid()
    bottom.set_xlabel(x.name)

    fig.tight_layout()
    plt.show()


def best_f1_threshold(actual, probability):
    """Return the threshold with the highest F1 score."""
    f1 = [f1_score(actual, probability >= threshold) for threshold in THRESHOLDS]
    return THRESHOLDS[np.argmax(f1)]


def plot_threshold_scores(actual, probability, best_threshold=None):
    """Plot accuracy and F1 score for every threshold; optionally mark one threshold."""
    accuracy = [accuracy_score(actual, probability >= threshold) for threshold in THRESHOLDS]
    f1 = [f1_score(actual, probability >= threshold) for threshold in THRESHOLDS]

    plt.plot(THRESHOLDS, accuracy, label="accuracy")
    plt.plot(THRESHOLDS, f1, label="F1 score")
    plt.axvline(0.5, color="gray", linestyle="dotted", label="default threshold (0.50)")
    if best_threshold is not None:
        plt.axvline(
            best_threshold,
            color="black",
            linestyle="dashed",
            label=f"highest F1 (threshold {best_threshold:.2f})",
        )
    plt.grid()
    plt.xlabel("threshold")
    plt.ylabel("score")
    plt.legend()
    plt.show()


def plot_classes(x, y, labels):
    sns.scatterplot(x=x, y=y, hue=labels)
    plt.grid()
    plt.show()


def plot_decision_boundaries(X, y, model, pmodel, poly=None, h=0.02):
    """Plot the classes predicted by `model` and `pmodel` over the plane of the first two features.

    `model` is applied to the raw 2D grid points, `pmodel` to the grid points
    expanded with `poly` (default: PolynomialFeatures(), i.e. 6 features).
    """
    poly = PolynomialFeatures() if poly is None else poly
    X = np.asarray(X)[:, :2]
    xx, yy = np.meshgrid(
        np.arange(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, h),
        np.arange(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, h),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    classes = np.unique(y)
    cmap = ListedColormap(plt.cm.tab10.colors[: len(classes)])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    predictions = [
        ("model", model.predict(grid)),
        ("pmodel (polynomial features)", pmodel.predict(poly.fit_transform(grid))),
    ]
    for ax, (name, Z) in zip(axes, predictions):
        ax.pcolormesh(
            xx,
            yy,
            np.searchsorted(classes, Z).reshape(xx.shape),
            cmap=cmap,
            alpha=0.3,
            vmin=0,
            vmax=len(classes) - 1,
            shading="auto",
        )
        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=np.searchsorted(classes, y),
            cmap=cmap,
            vmin=0,
            vmax=len(classes) - 1,
            edgecolors="k",
        )
        ax.set_title(name)
        ax.set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    plt.tight_layout()
    plt.show()


def plot_scaling_comparison(X, X_scaled):
    """Compare unscaled and scaled two-feature data near the origin."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title in zip(axes, (X, X_scaled), ("Unscaled", "Scaled")):
        ax.scatter(data[:, 0], data[:, 1], alpha=0.6)
        ax.set(xlim=(-7, 7), ylim=(-7, 7), title=title, xlabel="Feature 1", ylabel="Feature 2")
        ax.set_aspect("equal")
        ax.grid()
    plt.tight_layout()
    plt.show()


def show_mnist_image(image, label=None):
    """Display one flattened or 28-by-28 MNIST image in grayscale."""
    fig, ax = plt.subplots()
    ax.imshow(np.asarray(image).reshape(28, 28), cmap="gray")
    if label is not None:
        ax.set_title(f"Digit: {label}")
    ax.axis("off")
    plt.show()
