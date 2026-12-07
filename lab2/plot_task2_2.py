import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot

from task2_2_systems import newton, simple_iteration, subtract
from utils import (load_json, compile_vector_expressions, compile_matrix_expressions, vector_inf_norm,
                   matrix_inf_norm, box_points)

GRID_SIZE = 300


def plot_curves(data, equations, output_path):
    (x1_low, x1_high), (x2_low, x2_high) = data["plot_range"]
    x1_values = [x1_low + (x1_high - x1_low) * i / GRID_SIZE for i in range(GRID_SIZE + 1)]
    x2_values = [x2_low + (x2_high - x2_low) * i / GRID_SIZE for i in range(GRID_SIZE + 1)]
    first_values = []
    second_values = []

    for x2_value in x2_values:
        row = [equations([x1_value, x2_value]) for x1_value in x1_values]
        first_values.append([item[0] for item in row])
        second_values.append([item[1] for item in row])

    figure, axis = pyplot.subplots(figsize=(7, 6))
    axis.contour(x1_values, x2_values, first_values, levels=[0], colors="tab:blue")
    axis.contour(x1_values, x2_values, second_values, levels=[0], colors="tab:red")
    axis.plot([], [], color="tab:blue", label=f"f1 = {data['equations'][0]} = 0")
    axis.plot([], [], color="tab:red", label=f"f2 = {data['equations'][1]} = 0")
    start = data["initial_approximation"]
    axis.plot([start[0]], [start[1]], "ko", label=f"начальное приближение {start}")
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
    axis.set_title("Система: решение — точка пересечения кривых")
    axis.grid(True)
    axis.legend(loc="upper left")
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    pyplot.close(figure)


def plot_errors(data, equations, output_path):
    names, parameters = data["variables"], data["parameters"]
    jacobian = compile_matrix_expressions(data["jacobian"], names, parameters)
    iteration_functions = compile_vector_expressions(data["iteration_functions"], names, parameters)
    iteration_jacobian = compile_matrix_expressions(data["iteration_jacobian"], names, parameters)
    start = data["initial_approximation"]
    contraction = max(matrix_inf_norm(iteration_jacobian(list(point))) for point in box_points(data["region"]))
    reference = newton(equations, jacobian, start, 1e-15)[-1][1]
    strict_epsilon = 1e-11
    histories = {
        "простая итерация": simple_iteration(iteration_functions, start, strict_epsilon, contraction),
        "метод Ньютона": newton(equations, jacobian, start, strict_epsilon),
    }
    figure, axis = pyplot.subplots(figsize=(8, 5))

    for label, history in histories.items():
        iterations = [item[0] for item in history]
        errors = [max(vector_inf_norm(subtract(item[1], reference)), 1e-17) for item in history]
        axis.semilogy(iterations, errors, marker="o", label=label)

    axis.set_xlabel("номер итерации k")
    axis.set_ylabel("||x^(k) - x*|| (логарифмическая шкала)")
    axis.set_title("Зависимость погрешности от числа итераций")
    axis.grid(True, which="both")
    axis.legend()
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    pyplot.close(figure)


def main():
    base_directory = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_directory, "data", "task2_2.json")
    data = load_json(path)
    equations = compile_vector_expressions(data["equations"], data["variables"], data["parameters"])
    plots_directory = os.path.join(base_directory, "plots")
    os.makedirs(plots_directory, exist_ok=True)
    plot_curves(data, equations, os.path.join(plots_directory, "task2_2_curves.png"))
    plot_errors(data, equations, os.path.join(plots_directory, "task2_2_errors.png"))
    print("Графики сохранены в", plots_directory)


if __name__ == "__main__":
    main()
