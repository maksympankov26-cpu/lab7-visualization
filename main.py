"""Лабораторна робота №7.

Обробка, спектральний аналіз та візуалізація даних при вирішенні
інженерних задач.
Панков Максим
Студент групи №2
Номер варіанта: 9
"""

import time

import matplotlib.pyplot as plt
import numpy as np


# Глобальні налаштування стилю звіту.
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Обчислює пряме дискретне перетворення Фур'є без циклів."""
    sample_count = x.size
    sample_indices = np.arange(sample_count)
    frequency_indices = sample_indices.reshape((sample_count, 1))
    transform_matrix = np.exp(
        -2j * np.pi * frequency_indices * sample_indices / sample_count
    )

    return transform_matrix @ x


def idft_approx(spectrum: np.ndarray, harmonics_count: int) -> np.ndarray:
    """Відновлює дійсний сигнал за заданою кількістю гармонік."""
    # Створюємо спектр із нулів і копіюємо в нього потрібні гармоніки.
    truncated_spectrum = np.zeros_like(
        spectrum,
        dtype=np.complex128,
    )
    truncated_spectrum[0] = spectrum[0]
    truncated_spectrum[1:harmonics_count + 1] = (
        spectrum[1:harmonics_count + 1]
    )
    truncated_spectrum[-harmonics_count:] = (
        spectrum[-harmonics_count:]
    )

    # Формуємо матрицю оберненого перетворення та відновлюємо сигнал.
    sample_count = spectrum.size
    sample_indices = np.arange(sample_count)
    frequency_indices = sample_indices.reshape((sample_count, 1))
    inverse_matrix = (
        np.exp(
            2j * np.pi * frequency_indices * sample_indices / sample_count
        )
        / sample_count
    )

    return np.real(inverse_matrix @ truncated_spectrum)


def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Обчислює ШПФ алгоритмом Кулі — Тьюкі для N = 2^p."""
    sample_count = x.size

    # Для масиву з одного елемента перетворення вже завершене.
    if sample_count <= 1:
        return x.astype(np.complex128)

    # Розділяємо сигнал на парні та непарні відліки й обробляємо рекурсивно.
    even_spectrum = fft_recursive(x[::2])
    odd_spectrum = fft_recursive(x[1::2])
    factor = (
        np.exp(
            -2j * np.pi * np.arange(sample_count // 2) / sample_count
        )
        * odd_spectrum
    )

    # Об'єднуємо результати для парної та непарної частин.
    return np.concatenate(
        [even_spectrum + factor, even_spectrum - factor]
    )


def measure_transform_times(x: np.ndarray) -> tuple[float, float, float]:
    """Вимірює час ДПФ і ШПФ та повертає часи й прискорення у мілісекундах."""
    # Вимірюємо час прямого перетворення за допомогою високоточного таймера.
    start_time = time.perf_counter()
    dft_matrix(x)
    dft_time = (time.perf_counter() - start_time) * 1000

    # Аналогічно вимірюємо час рекурсивного швидкого перетворення.
    start_time = time.perf_counter()
    fft_recursive(x)
    fft_time = (time.perf_counter() - start_time) * 1000

    # Обчислюємо, у скільки разів ШПФ швидше за ДПФ.
    acceleration = dft_time / fft_time
    return dft_time, fft_time, acceleration


def find_optimal_harmonics(
    signal: np.ndarray,
    spectrum: np.ndarray,
    rmse_threshold: float,
) -> tuple[int | None, np.ndarray, np.ndarray]:
    """Знаходить мінімальну кількість гармонік для заданого порога RMSE."""
    harmonics_values = np.arange(1, signal.size // 2 + 1)
    rmse_values = []
    optimal_harmonics = None
    recovered_signal = np.zeros_like(signal)

    # Послідовно перевіряємо відновлення сигналу для різної кількості гармонік.
    for harmonics_count in harmonics_values:
        recovered_signal = idft_approx(spectrum, harmonics_count)

        # Обчислюємо середньоквадратичну похибку відновленого сигналу.
        rmse = np.sqrt(np.mean((signal - recovered_signal) ** 2))
        rmse_values.append(rmse)

        # Зберігаємо перше, тобто найменше, значення M, що задовольняє поріг.
        if optimal_harmonics is None and rmse <= rmse_threshold:
            optimal_harmonics = int(harmonics_count)

    return optimal_harmonics, np.asarray(rmse_values), recovered_signal


def main() -> None:
    """Генерує сигнал, перевіряє перетворення та виконує аналіз."""
    duration = 1
    sample_count = 256
    sigma = 0.12
    rmse_max = 0.15
    rng = np.random.default_rng(seed=9)

    random_noise = rng.normal(0, sigma, size=sample_count)
    time_values = np.linspace(
        0,
        duration,
        sample_count,
        endpoint=False,
    )

    # Створюємо сигнал і додаємо до нього випадковий шум.
    signal = 3.5 * (
        1 - 4 * np.abs(
            2 * time_values - np.floor(2 * time_values + 0.5)
        )
    )
    signal += random_noise

    # Зберігаємо дані у файл, а потім зчитуємо їх для подальшої обробки.
    np.savez("signal_data.npz", t=time_values, x=signal)
    with np.load("signal_data.npz") as data:
        loaded_signal = data["x"]

    dft_spectrum = dft_matrix(loaded_signal)
    fft_spectrum = fft_recursive(loaded_signal)
    reference_spectrum = np.fft.fft(signal)

    # Перевіряємо результати власних реалізацій на відповідність NumPy.
    accuracy_dft = np.allclose(dft_spectrum, reference_spectrum)
    accuracy_fft = np.allclose(fft_spectrum, reference_spectrum)
    print(
        f"Точність dft: {accuracy_dft}; "
        f"точність fft: {accuracy_fft}\n"
    )

    # Передаємо окремій функції дані для вимірювання швидкодії.
    test_signal = np.random.random(1024)
    dft_time, fft_time, acceleration = measure_transform_times(test_signal)
    print(
        f"Час виконання dft: {dft_time:.4f} мс | "
        f"Час виконання fft: {fft_time:.4f} мс | "
        f"Прискорення: {acceleration:.4f}x\n"
    )

    # Знаходимо найменшу кількість гармонік, що забезпечує потрібну точність.
    optimal_harmonics, rmse_values, recovered_signal = (
        find_optimal_harmonics(signal, dft_spectrum, rmse_max)
    )
    print(
        "Значення відновленого сигналу співпадає "
        f"з базовим сигналом? {np.allclose(signal, recovered_signal)}\n"
    )

    if optimal_harmonics is None:
        print(
            f"Не знайдено кількість гармонік, що забезпечує "
            f"RMSE <= {rmse_max}.\n"
        )
    else:
        optimal_rmse = rmse_values[optimal_harmonics - 1]
        print(f"Оптимальна кількість гармонік M_opt = {optimal_harmonics}\n")
        print(f"Похибка при M_opt: {optimal_rmse:.4f}\n")


if __name__ == "__main__":
    main()
