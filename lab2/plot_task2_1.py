import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot

from task2_1_nonlinear import newton, simple_iteration
from utils import load_json, compile_expression, sample_abs_extremes, bisection_root

POINTS = 400


def plot_function(data, function, output_path):
    plot_left, plot_right = data["plot_range"]
    left, right = data["interval"]
    arguments = [plot_left + (plot_right - plot_left) * i / POINTS for i in range(POINTS + 1)]
    figure, axis = pyplot.subplots(figsize=(8, 5))
    axis.plot(arguments, [function(argument) for argument in arguments], label=f"f(x) = {data['function']}")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axvspan(left, right, color="orange", alpha=0.25, label=f"отрезок [{left}, {right}]")
    axis.set_xlabel("x")
    axis.set_ylabel("f(x)")
    axis.set_title("График функции: корень лежит в точке пересечения с осью Ox")
    axis.grid(True)
    axis.legend()
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    pyplot.close(figure)


def plot_errors(data, function, output_path):
    derivative = compile_expression(data["derivative"])
    second_derivative = compile_expression(data["second_derivative"])
    iteration_function = compile_expression(data["iteration_function"])
    iteration_derivative = compile_expression(data["iteration_function_derivative"])
    left, right = data["interval"]
    start = data["initial_approximation"]
    _, contraction = sample_abs_extremes(iteration_derivative, left, right)
    min_derivative, _ = sample_abs_extremes(derivative, left, right)
    _, max_second_derivative = sample_abs_extremes(second_derivative, left, right)
    reference_root = bisection_root(function, left, right)
    strict_epsilon = 1e-11
    histories = {
        "простая итерация": simple_iteration(iteration_function, start, strict_epsilon, contraction),
        "метод Ньютона": newton(function, derivative, start, strict_epsilon, min_derivative, max_second_derivative),
    }
    figure, axis = pyplot.subplots(figsize=(8, 5))

    for label, history in histories.items():
        iterations = [item[0] for item in history]
        errors = [max(abs(item[1] - reference_root), 1e-17) for item in history]
        axis.semilogy(iterations, errors, marker="o", label=label)

    axis.set_xlabel("номер итерации k")
    axis.set_ylabel("|x_k - x*| (логарифмическая шкала)")
    axis.set_title("Зависимость погрешности от числа итераций")
    axis.grid(True, which="both")
    axis.legend()
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    pyplot.close(figure)


def main():
    base_directory = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_directory, "data", "task2_1.json")
    data = load_json(path)
    function = compile_expression(data["function"])
    plots_directory = os.path.join(base_directory, "plots")
    os.makedirs(plots_directory, exist_ok=True)
    plot_function(data, function, os.path.join(plots_directory, "task2_1_function.png"))
    plot_errors(data, function, os.path.join(plots_directory, "task2_1_errors.png"))
    print("Графики сохранены в", plots_directory)


if __name__ == "__main__":
    main()
