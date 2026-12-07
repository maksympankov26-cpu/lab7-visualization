'''
Лабораторна робота №7
Обробка, спектральний аналіз та візуалізація даних при вирішенні інженерних задач.
Панков Максим
Студент групи №2
Номер варіанта: 9
'''
import numpy as np
import matplotlib.pyplot as plt
import time

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    # Створення нульового комплексного масиву X_trunc такої ж форми, як X
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    # Перенесення постійної складової X[0] та симетричні гармоніки [1:M+1] і [-M:]
    X_trunc[0]=X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]
    # Виконання оберненого перетворення і повернення дійсної частини (np.real)
    N = X.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W_inv=np.exp(2j*np.pi*n*k/N)/N
    x_recovered = np.real(W_inv @ X_trunc)
    return x_recovered

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    N = x.size
    if N <=1:
        return x.astype(np.complex128)
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])

def main():
    "Вхід у програму"
    T = 1
    N = 256
    sigma = 0.12
    rmse_max=0.15
    M1=2
    M2=6
    rng = np.random.default_rng(seed=9)
    random=  rng.normal(0,sigma,size=N)
    t = np.linspace(0,T,N, endpoint = False)
    # створення масиву даних "X", та їхнє наповнення
    x = 3.5*(1-4*np.abs(2*t-np.floor(2*t+0.5)))
    x += random
    # процедура завантаження даних у окремий файл, та їхнє пізніше вивантаження
    np.savez("signal_data.npz",t=t,x=x) 
    data = np.load("signal_data.npz")
    x_loaded = data["x"]
    X_dft = dft_matrix(x_loaded)
    X_fft = fft_recursive(x_loaded)
    X_ref = np.fft.fft(x)
    # Перевірка на точність сигналу:

    accuracy_dft = np.allclose(X_dft,X_ref)
    accuracy_fft = np.allclose(X_fft,X_ref)
    print(f'Точність dft: {accuracy_dft}; точність fft: {accuracy_fft}\n')
    # Перевірка часу на виконання методів dft та fft
    x_1024=np.random.random(1024)
    t0=time.perf_counter()
    dft_matrix(x_1024)
    t_dft=(time.perf_counter()-t0) * 1000
    t0=time.perf_counter()
    fft_recursive(x_1024)
    t_fft=(time.perf_counter()-t0) * 1000
    acceleration = t_dft/t_fft
    print(f"Час виконання dft: {t_dft:.4f} мс | Час виконання fft: {t_fft:.4f} мс | Прискорення: {acceleration:.4}x\n")
    # Пошук оптимвльної кількості гармонік M_opt

    M_values = np.arange(1, N // 2 + 1)  # Масив [1, 2, ..., 128]
    rmse_list = []
    M_opt = None
    for M in M_values:
        # 1. Відновлюємо сигнал за першими M гармоніками
        x_rec = idft_approx(X_dft, M)
        
        # 2. Рахуємо значення середньоквадратичної похибки
        rmse = np.sqrt(np.mean((x - x_rec) ** 2))
        rmse_list.append(rmse)
        
        # 3. Запам'ятовуємо перше значення M, яке вклалося в поріг
        if M_opt is None and rmse <= rmse_max:
            M_opt = M
        
    rmse_array = np.array(rmse_list)
    print(f"Значення відновленого сигналу співпадає з базовим сигналом? {np.allclose(x, x_rec)}\n")
    print(f"Оптимальна кількість гармонік M_opt = {M_opt}\n")
    print(f"Похибка при M_opt: {rmse_array[M_opt - 1]:.4f}\n")
main()