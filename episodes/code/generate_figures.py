import warnings
from pathlib import Path
import matplotlib

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import util

matplotlib.use("Agg")  # draw into files instead of opening windows

warnings.filterwarnings("ignore", message=".*non-GUI backend.*")
FIG_DIR = Path(__file__).parent.parent / "fig" / "01-model-evaluation"


def save(name):
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()


# Regression
x_name, y_name = util.REGRESSION_COLUMNS
data = util.load_data(util.REGRESSION_COLUMNS)
X0, X1 = data[x_name], data[y_name]

util.plot_data(X0, X1)
save("regression-data.png")

X1_naive = 40 * X0 - 3800
util.plot_regression_errors(X0, X1, X1_naive)
save("regression-naive.png")

model = LinearRegression().fit(data[[x_name]], X1)
X1_linear = model.predict(data[[x_name]])
util.plot_regression_errors(X0, X1, X1_linear)
save("regression-linear.png")
