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
    if harmonics_count < spectrum.size // 2:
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

    # Послідовно перевіряємо відновлення для різної кількості гармонік.
    for harmonics_count in harmonics_values:
        recovered_signal = idft_approx(spectrum, int(harmonics_count))

        # Обчислюємо середньоквадратичну похибку відновленого сигналу.
        rmse = np.sqrt(np.mean((signal - recovered_signal) ** 2))
        rmse_values.append(rmse)

        # Зберігаємо перше значення M, що задовольняє поріг похибки.
        if optimal_harmonics is None and rmse <= rmse_threshold:
            optimal_harmonics = int(harmonics_count)

    return optimal_harmonics, np.asarray(rmse_values), recovered_signal


def one_sided_amplitude_spectrum(
    spectrum: np.ndarray,
    sample_count: int,
) -> np.ndarray:
    """Повертає фізичні амплітуди гармонік однобічного спектра."""
    amplitudes = np.abs(spectrum[:sample_count // 2 + 1]) / sample_count

    # Для однобічного спектра подвоюємо амплітуди, крім DC і Найквіста.
    if sample_count % 2 == 0:
        amplitudes[1:-1] *= 2
    else:
        amplitudes[1:] *= 2

    return amplitudes


def create_analysis_report(
    time_values: np.ndarray,
    signal: np.ndarray,
    spectrum: np.ndarray,
    rmse_values: np.ndarray,
    optimal_harmonics: int,
    rmse_threshold: float,
    first_harmonics: int,
    second_harmonics: int,
    sample_frequency: float,
    dft_accuracy: bool,
    fft_accuracy: bool,
    dft_time: float,
    fft_time: float,
    acceleration: float,
    noise_sigma: float,
) -> None:
    """Створює та зберігає графічний звіт спектрального аналізу."""
    sample_count = signal.size
    frequency_values = np.fft.rfftfreq(
        sample_count,
        d=1 / sample_frequency,
    )
    amplitude_values = one_sided_amplitude_spectrum(
        spectrum,
        sample_count,
    )

    # Відновлюємо сигнал для двох фіксованих значень M та для M_opt.
    first_reconstruction = idft_approx(spectrum, first_harmonics)
    second_reconstruction = idft_approx(spectrum, second_harmonics)
    optimal_reconstruction = idft_approx(spectrum, optimal_harmonics)
    residuals = signal - optimal_reconstruction

    # Знаходимо найбільшу ненульову спектральну складову для анотації.
    if amplitude_values.size > 1:
        dominant_index = int(np.argmax(amplitude_values[1:]) + 1)
    else:
        dominant_index = 0
    dominant_frequency = frequency_values[dominant_index]
    dominant_amplitude = amplitude_values[dominant_index]

    figure, axes = plt.subplot_mosaic(
        [["signal", "spectrum"], ["rmse", "residuals"]],
        layout="constrained",
        figsize=(14, 9),
    )

    # Осцилограма: різні стилі ліній залишаються читабельними в ч/б друці.
    signal_axis = axes["signal"]
    signal_axis.scatter(
        time_values,
        signal,
        s=12,
        color="black",
        alpha=0.55,
        label="Вихідний зашумлений сигнал",
    )
    signal_axis.plot(
        time_values,
        first_reconstruction,
        color="tab:blue",
        linestyle="--",
        linewidth=1.5,
        label=f"Відновлення, M={first_harmonics}",
    )
    signal_axis.plot(
        time_values,
        second_reconstruction,
        color="tab:orange",
        linestyle="-.",
        linewidth=1.5,
        label=f"Відновлення, M={second_harmonics}",
    )
    signal_axis.plot(
        time_values,
        optimal_reconstruction,
        color="tab:green",
        linestyle=":",
        linewidth=2,
        label=f"Відновлення, M_opt={optimal_harmonics}",
    )
    signal_axis.set_title("Осцилограма сигналу та його відновлення")
    signal_axis.set_xlabel("Час, с")
    signal_axis.set_ylabel("Амплітуда")
    signal_axis.legend(fontsize="small")

    # Однобічний амплітудний спектр у фізичних одиницях амплітуди.
    spectrum_axis = axes["spectrum"]
    bar_width = sample_frequency / sample_count * 0.8
    spectrum_axis.bar(
        frequency_values,
        amplitude_values,
        width=bar_width,
        color="0.55",
        edgecolor="black",
        linewidth=0.5,
    )
    spectrum_axis.annotate(
        f"Основна частота: {dominant_frequency:.2f} Гц\n"
        f"Амплітуда: {dominant_amplitude:.3f}",
        xy=(dominant_frequency, dominant_amplitude),
        xytext=(10, 15),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    spectrum_axis.set_title("Однобічний амплітудний спектр")
    spectrum_axis.set_xlabel("Частота, Гц")
    spectrum_axis.set_ylabel("Фізична амплітуда")
    spectrum_axis.set_xlim(0, sample_frequency / 2)

    # Текстовий блок із перевіркою точності та результатами бенчмарку.
    verification_text = (
        f"Перевірка з np.fft.fft:\n"
        f"ДПФ: {'успішно' if dft_accuracy else 'помилка'}\n"
        f"ШПФ: {'успішно' if fft_accuracy else 'помилка'}\n\n"
        f"Час ДПФ: {dft_time:.4f} мс\n"
        f"Час ШПФ: {fft_time:.4f} мс\n"
        f"Прискорення: {acceleration:.2f}x"
    )
    spectrum_axis.text(
        0.98,
        0.96,
        verification_text,
        transform=spectrum_axis.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
        fontsize="small",
    )

    # Графік похибки в логарифмічному масштабі з позначенням M_opt.
    rmse_axis = axes["rmse"]
    harmonics_values = np.arange(1, rmse_values.size + 1)
    positive_rmse = np.maximum(rmse_values, np.finfo(float).tiny)
    rmse_axis.plot(
        harmonics_values,
        positive_rmse,
        color="black",
        linestyle="-",
        marker=".",
        markersize=4,
        label="RMSE(M)",
    )
    rmse_axis.set_yscale("log")
    rmse_axis.axhline(
        rmse_threshold,
        color="tab:red",
        linestyle="--",
        label=f"Порог RMSE={rmse_threshold:g}",
    )
    optimal_rmse = rmse_values[optimal_harmonics - 1]
    rmse_axis.scatter(
        [optimal_harmonics],
        [max(optimal_rmse, np.finfo(float).tiny)],
        color="tab:red",
        zorder=3,
        label=f"M_opt={optimal_harmonics}",
    )
    rmse_axis.annotate(
        f"M_opt={optimal_harmonics}\nRMSE={optimal_rmse:.4g}",
        xy=(optimal_harmonics, max(optimal_rmse, np.finfo(float).tiny)),
        xytext=(10, 12),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    rmse_axis.set_title("Залежність похибки від кількості гармонік")
    rmse_axis.set_xlabel("Кількість гармонік, M")
    rmse_axis.set_ylabel("RMSE (логарифмічна шкала)")
    rmse_axis.legend(fontsize="small")

    # Гістограма залишків та теоретична нормальна щільність розподілу.
    residual_axis = axes["residuals"]
    residual_axis.hist(
        residuals,
        bins=18,
        density=True,
        color="0.75",
        edgecolor="black",
        alpha=0.8,
        label="Залишки апроксимації",
    )
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals))
    x_min = float(np.min(residuals))
    x_max = float(np.max(residuals))
    curve_x = np.linspace(x_min, x_max, 300)

    # Для виродженого залишку уникаємо ділення на нуль у нормальній кривій.
    if residual_std > 0:
        normal_pdf = np.exp(
            -0.5 * ((curve_x - residual_mean) / residual_std) ** 2
        ) / (residual_std * np.sqrt(2 * np.pi))
        residual_axis.plot(
            curve_x,
            normal_pdf,
            color="tab:red",
            linestyle="--",
            linewidth=2,
            label=(
                f"Нормальний розподіл\n"
                f"μ={residual_mean:.3g}, σ={residual_std:.3g}"
            ),
        )

    residual_axis.axvline(
        noise_sigma,
        color="tab:blue",
        linestyle=":",
        label=f"Задане σ шуму={noise_sigma:g}",
    )
    residual_axis.axvline(
        -noise_sigma,
        color="tab:blue",
        linestyle=":",
    )
    residual_axis.set_title("Розподіл залишків апроксимації")
    residual_axis.set_xlabel("Залишок e = x − x̂(M_opt)")
    residual_axis.set_ylabel("Щільність")
    residual_axis.legend(fontsize="small")

    figure.suptitle("Звіт спектрального аналізу сигналу", fontsize=14)
    figure.savefig(
        "fourier_analysis_report.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


def main() -> None:
    """Генерує сигнал, перевіряє перетворення та виконує аналіз."""
    duration = 1.0
    sample_count = 256
    noise_sigma = 0.12
    rmse_max = 0.15
    first_harmonics = 2
    second_harmonics = 6
    rng = np.random.default_rng(seed=9)

    random_noise = rng.normal(0, noise_sigma, size=sample_count)
    time_values = np.linspace(
        0,
        duration,
        sample_count,
        endpoint=False,
    )
    sample_frequency = sample_count / duration

    # Створюємо сигнал і додаємо до нього випадковий шум.
    signal = 3.5 * (
        1 - 4 * np.abs(
            2 * time_values - np.floor(2 * time_values + 0.5)
        )
    )
    signal += random_noise

    # Зберігаємо дані у файл, а потім зчитуємо їх для обробки.
    np.savez("signal_data.npz", t=time_values, x=signal)
    with np.load("signal_data.npz") as data:
        loaded_signal = data["x"]

    dft_spectrum = dft_matrix(loaded_signal)
    fft_spectrum = fft_recursive(loaded_signal)
    reference_spectrum = np.fft.fft(signal)
    dft_accuracy = np.allclose(dft_spectrum, reference_spectrum)
    fft_accuracy = np.allclose(fft_spectrum, reference_spectrum)
    print(
        f"Точність dft: {dft_accuracy}; "
        f"точність fft: {fft_accuracy}\n"
    )

    # Вимірюємо час виконання перетворень на тестовому масиві з 1024 точок.
    test_signal = rng.random(1024)
    dft_time, fft_time, acceleration = measure_transform_times(test_signal)
    print(
        f"Час виконання dft: {dft_time:.4f} мс | "
        f"Час виконання fft: {fft_time:.4f} мс | "
        f"Прискорення: {acceleration:.4f}x\n"
    )

    # Знаходимо мінімальну кількість гармонік для заданого порога RMSE.
    optimal_harmonics, rmse_values, _ = find_optimal_harmonics(
        signal,
        dft_spectrum,
        rmse_max,
    )
    if optimal_harmonics is None:
        print(
            "Поріг RMSE не досягнуто; "
            "для звіту використовується повний набір гармонік.\n"
        )
        optimal_harmonics = sample_count // 2

    optimal_reconstruction = idft_approx(dft_spectrum, optimal_harmonics)
    print(
        "Значення відновленого сигналу співпадає "
        f"з базовим сигналом? "
        f"{np.allclose(signal, optimal_reconstruction)}\n"
    )
    print(f"Оптимальна кількість гармонік M_opt = {optimal_harmonics}\n")
    print(f"Похибка при M_opt: {rmse_values[optimal_harmonics - 1]:.4f}\n")

    # Створюємо підсумковий рисунок і зберігаємо його перед показом.
    create_analysis_report(
        time_values=time_values,
        signal=signal,
        spectrum=dft_spectrum,
        rmse_values=rmse_values,
        optimal_harmonics=optimal_harmonics,
        rmse_threshold=rmse_max,
        first_harmonics=first_harmonics,
        second_harmonics=second_harmonics,
        sample_frequency=sample_frequency,
        dft_accuracy=dft_accuracy,
        fft_accuracy=fft_accuracy,
        dft_time=dft_time,
        fft_time=fft_time,
        acceleration=acceleration,
        noise_sigma=noise_sigma,
    )


if __name__ == "__main__":
    main()
