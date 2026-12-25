import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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


# colors that stay distinguishable for color-blind readers (Okabe-Ito palette)
GROUP_COLORS = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9"]


def plot_demand(demand, kind="bar", ylabel="mean demand", color=None, groups=None):
    """Plot the demand as bars or as a line.

    `demand` is a pandas Series (for example the mean demand per hour) or a DataFrame
    with one column per group (for example working week and weekend).

    `color` sets one color for everything. For bars, `groups` can name the group of
    every bar instead (for example the season of every month): each group gets its own color.
    """
    few = len(demand) <= 50  # few enough values to show every single one

    if kind == "bar":
        if groups is not None:
            group_colors = dict(zip(dict.fromkeys(groups), GROUP_COLORS))

            color = [group_colors[group] for group in groups]

        ax = demand.plot(kind="bar", figsize=(10, 4), rot=0, color=color)
        ax.grid(axis="y")

        if groups is not None:
            handles = [Patch(color=c, label=name) for name, c in group_colors.items()]
            ax.legend(handles=handles)
    else:
        ax = demand.plot(kind="line", figsize=(10, 4), marker="o" if few else None, color=color)
        if few:
            ax.set_xticks(demand.index)
        ax.grid()

    ax.set_ylabel(ylabel)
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
        "true positive": "tab:blue",
        "false positive": "tab:red",
        "false negative": "gold",
        "true negative": "whitesmoke",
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
    mark_errors=True,
):
    """Shade the regions predicted by `model` and plot the points colored by their
    actual class.

    If `training_features` is given, these points are drawn small and gray, so that
    only the points in `features` (the test data) stand out.

    With `mark_errors`, a red circle is drawn around every misclassified point.
    Circles that would overlap are merged into one outline.
    """
    # the labels show how many points belong to each class
    counts = [(~np.asarray(actual)).sum(), np.asarray(actual).sum()]
    labels = [f"{label} ({count})" for label, count in zip(labels, counts)]
    x_name, y_name = features.columns

    colors = ["burlywood", "mediumpurple"]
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

    handles = points.legend_elements()[0] + handles

    if mark_errors:
        predicted = model.predict_proba(features)[:, 1] >= threshold
        wrong = predicted != np.asarray(actual)

        # the distance (in pixels) from every place in the plot to the closest misclassified point
        ax = display.ax_
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        grid_x, grid_y = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 400))

        grid = ax.transData.transform(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
        wrong_points = ax.transData.transform(features[wrong].to_numpy())

        distance = np.min(
            np.hypot(
                grid[:, None, 0] - wrong_points[None, :, 0],
                grid[:, None, 1] - wrong_points[None, :, 1],
            ),
            axis=1,
        ).reshape(grid_x.shape)

        radius = 6.5 * ax.figure.dpi / 72  # from points to pixels

        ax.contour(grid_x, grid_y, distance, levels=[radius], colors="red", linewidths=1)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        circle = plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="red",
        )
        handles = handles + [circle]
        labels = labels + [f"misclassified ({wrong.sum()})"]

    display.ax_.legend(handles, labels)
    plt.show()


# where a text can go next to a point: (direction, horizontal and vertical alignment)
TEXT_SIDES = {
    "right": ((1, 0), "left", "center"),
    "left": ((-1, 0), "right", "center"),
    "above": ((0, 1), "center", "bottom"),
    "below": ((0, -1), "center", "top"),
}


def find_free_side(ax, position, text, obstacles, gap=8, fontsize=9):
    """Return the side of the position where the text is furthest away from the obstacles."""
    scale = ax.figure.dpi / 72  # from points to pixels
    width = 0.6 * fontsize * len(text) * scale
    height = fontsize * scale

    x, y = ax.transData.transform(position)
    obstacles = ax.transData.transform(obstacles)

    best_side, best_distance = "right", -1
    for side, ((dx, dy), _, _) in TEXT_SIDES.items():
        # the centre of the text if it is written on this side
        centre_x = x + dx * (gap * scale + width / 2)
        centre_y = y + dy * (gap * scale + height / 2)

        inside = (
            ax.bbox.x0 < centre_x - width / 2
            and centre_x + width / 2 < ax.bbox.x1
            and ax.bbox.y0 < centre_y - height / 2
            and centre_y + height / 2 < ax.bbox.y1
        )
        if not inside:
            continue

        # how far the closest obstacle is from the text (0 if the text covers it)
        far_x = np.maximum(np.abs(obstacles[:, 0] - centre_x) - width / 2, 0)
        far_y = np.maximum(np.abs(obstacles[:, 1] - centre_y) - height / 2, 0)
        distance = np.hypot(far_x, far_y).min()

        if distance > best_distance:
            best_side, best_distance = side, distance

    return best_side


def plot_error_sketch(x, y, y_pred, n=15, seed=None):
    """Plot a few of the data points with the predicted line and mark the largest
    and the smallest error: their length (top) and their square (bottom).

    With seed=None every call shows other data points. Pass a number to always get the same plot.
    """
    y_pred = pd.Series(y_pred, index=y.index)
    sample = x.sample(n, random_state=seed).sort_values().index
    x, y, y_pred = x[sample], y[sample], y_pred[sample]

    errors = y - y_pred
    # no other point with the same x on the same side of the line
    above = errors > 0
    alone = ~pd.DataFrame({"x": x, "above": above}).duplicated(keep=False)

    marked = [
        errors[alone].abs().idxmax(),  # the largest error
        errors[alone].abs().idxmin(),  # the smallest error
    ]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)

    for ax, title in zip((top, bottom), ("error", "squared error")):
        ax.plot(x, y_pred, color="black")
        ax.scatter(x, y, zorder=3)
        ax.margins(y=0.15)  # room for the text
        ax.set_title(title)
        ax.set_ylabel(y.name)
        ax.grid()
    bottom.set_xlabel(x.name)
    fig.tight_layout()

    # the texts should not cover the points, the line or the red lines
    line_x = np.linspace(x.min(), x.max(), 200)
    line = np.column_stack([line_x, np.interp(line_x, x, y_pred)])
    points = np.column_stack([x, y])
    red_lines = [
        np.column_stack([np.full(20, x[i]), np.linspace(y[i], y_pred[i], 20)]) for i in marked
    ]
    obstacles = np.vstack([points, line, *red_lines])

    for i in marked:
        error = round(abs(errors[i]))
        texts = (f"{error}", f"{error}² = {error ** 2}")

        middle = (x[i], (y[i] + y_pred[i]) / 2)  # the middle of the red line

        # the same side in both plots: decide with the longer text
        side = find_free_side(top, middle, texts[1], obstacles)
        (dx, dy), ha, va = TEXT_SIDES[side]

        for ax, text in zip((top, bottom), texts):
            ax.plot([x[i], x[i]], [y[i], y_pred[i]], color="red", linestyle="--")
            ax.annotate(
                text,
                middle,
                xytext=(8 * dx, 8 * dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                color="red",
                fontsize=9,
            )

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
