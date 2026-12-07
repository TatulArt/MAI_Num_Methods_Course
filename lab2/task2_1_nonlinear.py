import os
import sys

from utils import load_json, compile_expression, sample_abs_extremes, bisection_root

MAX_ITERATIONS = 1000


def simple_iteration(iteration_function, start, epsilon, contraction):
    current = start
    history = [(0, current, None)]

    for iteration in range(1, MAX_ITERATIONS + 1):
        previous = current
        current = iteration_function(previous)
        error_estimate = contraction / (1 - contraction) * abs(current - previous)
        history.append((iteration, current, error_estimate))

        if error_estimate < epsilon:
            return history

    raise RuntimeError("Метод простой итерации не сошёлся за допустимое число итераций")


def newton(function, derivative, start, epsilon, min_derivative, max_second_derivative):
    current = start
    history = [(0, current, None)]

    for iteration in range(1, MAX_ITERATIONS + 1):
        previous = current
        slope = derivative(previous)

        if abs(slope) < 1e-14:
            raise ZeroDivisionError("Производная равна нулю: метод Ньютона неприменим")

        current = previous - function(previous) / slope
        error_estimate = max_second_derivative / (2 * min_derivative) * (current - previous) ** 2
        history.append((iteration, current, error_estimate))

        if error_estimate < epsilon:
            return history

    raise RuntimeError("Метод Ньютона не сошёлся за допустимое число итераций")


def print_history(title, history, function, reference_root):
    print(f"\n{title}")
    print(f"  {'k':>3} {'x_k':>16} {'f(x_k)':>14} {'оценка погрешности':>20} {'|x_k - x*|':>14}")

    for iteration, value, estimate in history:
        estimate_text = f"{estimate:>20.3e}" if estimate is not None else f"{'—':>20}"
        print(f"  {iteration:>3} {value:>16.10f} {function(value):>14.3e} {estimate_text} {abs(value - reference_root):>14.3e}")


def print_convergence_order(history, reference_root, power, label):
    print(f"\n  Порядок сходимости: e_k / e_(k-1)^{power}  ({label})")
    errors = [abs(value - reference_root) for _, value, _ in history]

    for iteration in range(1, min(len(errors), 13)):
        if errors[iteration] > 1e-12:
            print(f"    k={iteration:<3} {errors[iteration] / errors[iteration - 1] ** power:.6f}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "data", "task2_1.json")
    data = load_json(path)
    function = compile_expression(data["function"])
    derivative = compile_expression(data["derivative"])
    second_derivative = compile_expression(data["second_derivative"])
    iteration_function = compile_expression(data["iteration_function"])
    iteration_derivative = compile_expression(data["iteration_function_derivative"])
    left, right = data["interval"]
    start = data["initial_approximation"]
    epsilon = data["epsilon"]

    print(f"Уравнение: f(x) = {data['function']} = 0")
    print(f"Отрезок, найденный по графику: [{left}, {right}], начальное приближение x0 = {start}")
    print(f"Заданная точность ε = {epsilon}")
    print(f"f({left}) = {function(left):.6f}, f({right}) = {function(right):.6f}", end="")
    print("  -> корень на отрезке есть" if function(left) * function(right) < 0 else "  -> ВНИМАНИЕ: нет смены знака")

    _, contraction = sample_abs_extremes(iteration_derivative, left, right)
    min_derivative, _ = sample_abs_extremes(derivative, left, right)
    _, max_second_derivative = sample_abs_extremes(second_derivative, left, right)
    mapped = [iteration_function(left + (right - left) * i / 200) for i in range(201)]
    print(f"\nПростая итерация: phi(x) = {data['iteration_function']}")
    print(f"  q = max|phi'(x)| на отрезке = {contraction:.6f}  (нужно q < 1)")
    print(f"  phi переводит отрезок в себя: {left <= min(mapped) and max(mapped) <= right}")
    print(f"Ньютон: m1 = min|f'(x)| = {min_derivative:.6f}, M2 = max|f''(x)| = {max_second_derivative:.6f}")
    print(f"  f(x0)·f''(x0) = {function(start) * second_derivative(start):.6f}  (нужно > 0 для сходимости с x0)")

    if contraction >= 1:
        raise ValueError("q >= 1: метод простой итерации не гарантированно сходится, выберите другую phi(x)")

    reference_root = bisection_root(function, left, right)
    simple_history = simple_iteration(iteration_function, start, epsilon, contraction)
    newton_history = newton(function, derivative, start, epsilon, min_derivative, max_second_derivative)
    print(f"\nЭталонный корень (метод половинного деления, точность 1e-15): x* = {reference_root:.12f}")
    print_history("Метод простой итерации:", simple_history, function, reference_root)
    print_history("Метод Ньютона:", newton_history, function, reference_root)

    print("\nРезультат при ε = " + str(epsilon) + ":")
    print(f"  Простая итерация: x = {simple_history[-1][1]:.8f}, итераций: {simple_history[-1][0]}")
    print(f"  Ньютон:           x = {newton_history[-1][1]:.8f}, итераций: {newton_history[-1][0]}")

    print("\nАнализ зависимости погрешности от числа итераций:")
    strict_simple = simple_iteration(iteration_function, start, 1e-11, contraction)
    strict_newton = newton(function, derivative, start, 1e-11, min_derivative, max_second_derivative)
    print_convergence_order(strict_simple, reference_root, 1, "простая итерация, линейная сходимость")
    print_convergence_order(strict_newton, reference_root, 2, "Ньютон, квадратичная сходимость")

    print("\nЗависимость числа итераций от заданной точности:")
    print(f"  {'ε':>8} {'простая итерация':>18} {'Ньютон':>8}")

    for study_epsilon in data["epsilon_study"]:
        simple_count = simple_iteration(iteration_function, start, study_epsilon, contraction)[-1][0]
        newton_count = newton(function, derivative, start, study_epsilon, min_derivative, max_second_derivative)[-1][0]
        print(f"  {study_epsilon:>8.0e} {simple_count:>18} {newton_count:>8}")


if __name__ == "__main__":
    main()
