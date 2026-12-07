import os
import sys

from utils import (load_json, compile_vector_expressions, compile_matrix_expressions, vector_inf_norm,
                   matrix_inf_norm, box_points, solve_linear_system)

MAX_ITERATIONS = 1000


def subtract(first, second):
    return [x - y for x, y in zip(first, second)]


def simple_iteration(iteration_functions, start, epsilon, contraction):
    current = start[:]
    history = [(0, current, None)]

    for iteration in range(1, MAX_ITERATIONS + 1):
        previous = current
        current = iteration_functions(previous)
        error_estimate = contraction / (1 - contraction) * vector_inf_norm(subtract(current, previous))
        history.append((iteration, current, error_estimate))

        if error_estimate < epsilon:
            return history

    raise RuntimeError("Метод простой итерации не сошёлся за допустимое число итераций")


def newton(equations, jacobian, start, epsilon):
    current = start[:]
    history = [(0, current, None)]

    for iteration in range(1, MAX_ITERATIONS + 1):
        previous = current
        delta = solve_linear_system(jacobian(previous), [-value for value in equations(previous)])
        current = [value + step for value, step in zip(previous, delta)]
        error_estimate = vector_inf_norm(delta)
        history.append((iteration, current, error_estimate))

        if error_estimate < epsilon:
            return history

    raise RuntimeError("Метод Ньютона не сошёлся за допустимое число итераций")


def format_point(point, precision=8):
    return "[" + ", ".join(f"{value:.{precision}f}" for value in point) + "]"


def print_history(title, history, equations, reference):
    print(f"\n{title}")
    print(f"  {'k':>3} {'x^(k)':>26} {'||F(x^(k))||':>14} {'оценка погрешности':>20} {'||x^(k) - x*||':>16}")

    for iteration, point, estimate in history:
        estimate_text = f"{estimate:>20.3e}" if estimate is not None else f"{'—':>20}"
        error = vector_inf_norm(subtract(point, reference))
        print(f"  {iteration:>3} {format_point(point):>26} {vector_inf_norm(equations(point)):>14.3e} {estimate_text} {error:>16.3e}")


def print_convergence_order(history, reference, power, label):
    print(f"\n  Порядок сходимости: e_k / e_(k-1)^{power}  ({label})")
    errors = [vector_inf_norm(subtract(point, reference)) for _, point, _ in history]

    for iteration in range(1, min(len(errors), 13)):
        if errors[iteration] > 1e-12:
            print(f"    k={iteration:<3} {errors[iteration] / errors[iteration - 1] ** power:.6f}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "data", "task2_2.json")
    data = load_json(path)
    names, parameters = data["variables"], data["parameters"]
    equations = compile_vector_expressions(data["equations"], names, parameters)
    jacobian = compile_matrix_expressions(data["jacobian"], names, parameters)
    iteration_functions = compile_vector_expressions(data["iteration_functions"], names, parameters)
    iteration_jacobian = compile_matrix_expressions(data["iteration_jacobian"], names, parameters)
    region, start, epsilon = data["region"], data["initial_approximation"], data["epsilon"]

    print("Система уравнений F(x) = 0, параметры:", parameters)

    for index, expression in enumerate(data["equations"]):
        print(f"  f{index + 1}({', '.join(names)}) = {expression}")

    print(f"Область (определена по графику): {region}")
    print(f"Начальное приближение x^(0) = {format_point(start, 4)}")
    print(f"Заданная точность ε = {epsilon}")

    points = list(box_points(region))
    contraction = max(matrix_inf_norm(iteration_jacobian(list(point))) for point in points)
    images = [iteration_functions(list(point)) for point in points]
    maps_into_region = all(low <= value <= high for image in images for value, (low, high) in zip(image, region))
    print("\nПростая итерация: x_i = phi_i(x), phi_i =", data["iteration_functions"])
    print(f"  q = max||phi'(x)||_inf по области = {contraction:.6f}  (нужно q < 1)")
    print(f"  phi переводит область в себя: {maps_into_region}")

    if contraction >= 1:
        raise ValueError("q >= 1: метод простой итерации не гарантированно сходится, выберите другие phi_i(x)")

    jacobian_at_start = jacobian(start)
    determinant_hint = max(abs(value) for row in jacobian_at_start for value in row)
    print(f"Ньютон: наибольший элемент матрицы Якоби в x^(0) = {determinant_hint:.4f} (матрица должна быть невырожденной)")

    reference = newton(equations, jacobian, start, 1e-15)[-1][1]
    simple_history = simple_iteration(iteration_functions, start, epsilon, contraction)
    newton_history = newton(equations, jacobian, start, epsilon)
    print(f"\nЭталонное решение (метод Ньютона, точность 1e-15): x* = {format_point(reference, 12)}")
    print_history("Метод простой итерации:", simple_history, equations, reference)
    print_history("Метод Ньютона:", newton_history, equations, reference)

    print("\nРезультат при ε = " + str(epsilon) + ":")
    print(f"  Простая итерация: x = {format_point(simple_history[-1][1])}, итераций: {simple_history[-1][0]}")
    print(f"  Ньютон:           x = {format_point(newton_history[-1][1])}, итераций: {newton_history[-1][0]}")

    print("\nАнализ зависимости погрешности от числа итераций:")
    strict_simple = simple_iteration(iteration_functions, start, 1e-11, contraction)
    strict_newton = newton(equations, jacobian, start, 1e-11)
    print_convergence_order(strict_simple, reference, 1, "простая итерация, линейная сходимость")
    print_convergence_order(strict_newton, reference, 2, "Ньютон, квадратичная сходимость")

    print("\nЗависимость числа итераций от заданной точности:")
    print(f"  {'ε':>8} {'простая итерация':>18} {'Ньютон':>8}")

    for study_epsilon in data["epsilon_study"]:
        simple_count = simple_iteration(iteration_functions, start, study_epsilon, contraction)[-1][0]
        newton_count = newton(equations, jacobian, start, study_epsilon)[-1][0]
        print(f"  {study_epsilon:>8.0e} {simple_count:>18} {newton_count:>8}")


if __name__ == "__main__":
    main()
