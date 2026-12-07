import itertools
import json
import math

MATH_NAMES = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def compile_expression(expression):
    code = compile(expression, "<expression>", "eval")

    def function(argument):
        return eval(code, {"__builtins__": {}}, {**MATH_NAMES, "x": argument})

    return function


def sample_abs_extremes(function, left, right, points=2001):
    values = [abs(function(left + (right - left) * i / (points - 1))) for i in range(points)]

    return min(values), max(values)


def bisection_root(function, left, right, tolerance=1e-15):
    left_value = function(left)

    if left_value * function(right) > 0:
        raise ValueError("На концах отрезка функция должна иметь разные знаки")

    while right - left > tolerance:
        middle = (left + right) / 2

        if left_value * function(middle) <= 0:
            right = middle
        else:
            left = middle
            left_value = function(middle)

    return (left + right) / 2


def compile_vector_expressions(expressions, variable_names, parameters):
    codes = [compile(expression, "<expression>", "eval") for expression in expressions]

    def function(point):
        namespace = {**MATH_NAMES, **parameters, **dict(zip(variable_names, point))}

        return [eval(code, {"__builtins__": {}}, namespace) for code in codes]

    return function


def compile_matrix_expressions(rows_of_expressions, variable_names, parameters):
    row_functions = [compile_vector_expressions(row, variable_names, parameters) for row in rows_of_expressions]

    return lambda point: [row_function(point) for row_function in row_functions]


def vector_inf_norm(vector):
    return max(abs(value) for value in vector)


def matrix_inf_norm(matrix):
    return max(sum(abs(value) for value in row) for row in matrix)


def box_points(box, points_per_axis=21):
    axes = [[low + (high - low) * i / (points_per_axis - 1) for i in range(points_per_axis)] for low, high in box]

    return itertools.product(*axes)


def solve_linear_system(matrix, rhs):
    size = len(matrix)
    augmented = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(size)]

    for k in range(size):
        pivot_row = max(range(k, size), key=lambda i: abs(augmented[i][k]))

        if abs(augmented[pivot_row][k]) < 1e-14:
            raise ZeroDivisionError("Матрица Якоби вырождена: метод Ньютона неприменим")

        augmented[k], augmented[pivot_row] = augmented[pivot_row], augmented[k]

        for i in range(k + 1, size):
            factor = augmented[i][k] / augmented[k][k]

            for j in range(k, size + 1):
                augmented[i][j] -= factor * augmented[k][j]

    solution = [0.0] * size

    for i in range(size - 1, -1, -1):
        solution[i] = (augmented[i][size] - sum(augmented[i][j] * solution[j] for j in range(i + 1, size))) / augmented[i][i]

    return solution
