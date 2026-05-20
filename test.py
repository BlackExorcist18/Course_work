import numpy as np
import soundfile as sf

# Генерируем 2 секунды синусоиды 440 Гц
sample_rate = 44100
duration = 2.0
t = np.linspace(0, duration, int(sample_rate * duration))
signal = 0.5 * np.sin(2 * np.pi * 440 * t)

# Сохраняем
sf.write('test_sine.wav', signal, sample_rate)
print("✅ test_sine.wav создан!")