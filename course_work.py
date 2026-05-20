import json
import pickle
import sys
import numpy as np
import soundfile as sf
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox,
    QGroupBox, QProgressBar, QTextEdit, QSplitter, QFrame
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QPalette, QColor, QLinearGradient
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class AudioProcessor(QThread):
    """Поток для обработки аудио (чтобы интерфейс не зависал)"""
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    finished = pyqtSignal(object, object)  # encoded_data, original_size
    error = pyqtSignal(str)
    
    def __init__(self, audio_data, sample_rate, algorithm, action, bit_depth=16):
        super().__init__()
        self.audio_data = audio_data
        self.sample_rate = sample_rate
        self.algorithm = algorithm
        self.action = action
        self.bit_depth = bit_depth
        
    def run(self):
        try:
            if self.action == "encode":
                result = self.encode()
            else:
                result = self.decode()
            self.finished.emit(result, len(self.audio_data))
        except Exception as e:
            self.error.emit(str(e))
    
    def encode(self):
        if self.algorithm == "DPCM":
            return self.encode_dpcm()
        elif self.algorithm == "LZSS":
            return self.encode_lzss()
        return self.audio_data
    
    def decode(self):
        if self.algorithm == "DPCM":
            return self.decode_dpcm()
        elif self.algorithm == "LZSS":
            return self.decode_lzss()
        return self.audio_data
    
    def encode_dpcm(self):
        """DPCM кодирование с квантованием разности до 4 бит"""
        self.log.emit("🔧 Начало DPCM кодирования...")
        samples = self.audio_data.copy()
        
        # Нормализация и квантование до 16-bit
        if np.max(np.abs(samples)) > 1.0:
            samples = samples / np.max(np.abs(samples))
        
        quantized = np.round(samples * 32767).astype(np.int16)
        
        # DPCM
        prev = 0
        deltas = []
        total_samples = len(quantized)
        
        for i, sample in enumerate(quantized):
            delta = sample - prev
            
            # Квантование дельты до 4 бит (диапазон -8..7)
            delta_q = np.clip(delta, -8, 7)
            delta_q = int(round(delta_q))
            deltas.append(delta_q)
            
            # Восстановление для следующего шага
            prev = prev + delta_q
            
            if i % (total_samples // 100 + 1) == 0:
                self.progress.emit(int(i / total_samples * 50))
        
        self.log.emit(f"✅ DPCM кодирование завершено. Размер: {len(deltas)} семплов (4 бита/семпл)")
        self.progress.emit(50)
        return np.array(deltas, dtype=np.int8)
    
    def decode_dpcm(self):
        """DPCM декодирование"""
        self.log.emit("🔧 Начало DPCM декодирования...")
        deltas = self.audio_data
        
        prev = 0
        reconstructed = []
        
        for i, delta in enumerate(deltas):
            prev = prev + delta
            reconstructed.append(prev)
            
            if i % (len(deltas) // 100 + 1) == 0:
                self.progress.emit(int(i / len(deltas) * 50))
        
        # Обратно в float32 (-1..1)
        reconstructed = np.array(reconstructed, dtype=np.float32) / 32767.0
        
        self.log.emit("✅ DPCM декодирование завершено")
        self.progress.emit(100)
        return reconstructed
    
    def encode_lzss(self, window_size=256, lookahead=16):
        """
        LZSS кодирование для аудиоданных
        Ищет повторяющиеся паттерны в массиве разностей
        """
        self.log.emit("🔧 Начало LZSS кодирования...")
    
        # Подготовка данных: преобразуем float в байты
        if isinstance(self.audio_data, np.ndarray):
            if self.audio_data.dtype == np.float32 or self.audio_data.dtype == np.float64:
                # Нормализация и преобразование в int16
                data = np.clip(self.audio_data * 32767, -32768, 32767).astype(np.int16)
            else:
                data = self.audio_data.astype(np.int16)
        else:
            data = np.array(self.audio_data, dtype=np.int16)
    
        # Преобразуем в список байтов
        data_bytes = data.tobytes()
        data_len = len(data_bytes)
    
        encoded = []
        pos = 0
    
        while pos < data_len:
            # Ищем самое длинное совпадение в окне
            match_len = 0
            match_pos = 0
        
            # Окно поиска (то, что уже закодировано)
            window_start = max(0, pos - window_size)
            window_end = pos
            search_window = data_bytes[window_start:window_end]
        
            # Оставшиеся байты для поиска совпадений
            remaining = min(lookahead, data_len - pos)
            lookahead_bytes = data_bytes[pos:pos + remaining]
        
            # Поиск совпадений (только если есть что искать)
            if len(search_window) >= 3 and len(lookahead_bytes) >= 3:
                for offset in range(min(len(search_window), window_size)):
                    match = 0
                    max_possible_match = min(len(lookahead_bytes), len(search_window) - offset)
                
                    while (match < max_possible_match and 
                        lookahead_bytes[match] == search_window[offset + match]):
                        match += 1
                
                    if match > match_len and match >= 3:  # минимальная длина совпадения 3
                        match_len = match
                        match_pos = window_start + offset
        
            if match_len >= 3:
                # Кодируем как ссылку (offset, length)
                offset = pos - match_pos
                encoded.append((1, offset, match_len))
                pos += match_len
            else:
                # Кодируем как литерал (байт)
                encoded.append((0, data_bytes[pos]))
                pos += 1
        
            # Обновляем прогресс
            if pos % max(1, data_len // 100) == 0:
                progress = min(99, int(pos / data_len * 100))
                self.progress.emit(progress // 2)
    
        self.log.emit(f"✅ LZSS кодирование завершено. Исходно: {data_len} байт → {len(encoded)} токенов")
        self.progress.emit(50)
        return encoded

    def decode_lzss(self):
        """LZSS декодирование"""
        self.log.emit("🔧 Начало LZSS декодирования...")
        tokens = self.audio_data
    
        decoded = bytearray()
    
        for i, token in enumerate(tokens):
            try:
                if token[0] == 0:  # литерал
                    decoded.append(token[1])
                else:  # ссылка
                    offset, length = token[1], token[2]
                    start = len(decoded) - offset
                    # Защита от выхода за границы
                    if start >= 0 and start < len(decoded):
                        for j in range(length):
                            decoded.append(decoded[start + j])
                    else:
                        # Если ссылка некорректная, просто копируем нули
                        self.log.emit(f"⚠️ Предупреждение: некорректная ссылка offset={offset}, length={length}, pos={len(decoded)}")
                        for j in range(length):
                            decoded.append(0)
            except Exception as e:
                self.log.emit(f"⚠️ Ошибка декодирования токена {i}: {str(e)}")
                continue
        
            if i % max(1, len(tokens) // 100) == 0:
                progress = 50 + min(49, int(i / len(tokens) * 50))
                self.progress.emit(progress)
    
        # Преобразуем обратно в int16 массив
        # Убеждаемся, что длина четная (для int16)
        if len(decoded) % 2 != 0:
            decoded.append(0)
    
        result = np.frombuffer(decoded, dtype=np.int16).astype(np.float32) / 32767.0
    
        self.log.emit(f"✅ LZSS декодирование завершено. Получено {len(result)} семплов")
        self.progress.emit(100)
        return result


class WaveformPlot(FigureCanvas):
    """Класс для отображения波形图"""
    def __init__(self, parent=None, title="Аудиосигнал"):
        self.figure = Figure(figsize=(5, 3), dpi=100)
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setParent(parent)
        self.title = title
        self.axes.set_title(title)
        self.axes.set_xlabel("Отсчеты")
        self.axes.set_ylabel("Амплитуда")
        self.axes.grid(True, alpha=0.3)
        self.figure.tight_layout()
        
    def plot(self, data, max_points=1000):
        self.axes.clear()
        self.axes.set_title(self.title)
        self.axes.set_xlabel("Отсчеты")
        self.axes.set_ylabel("Амплитуда")
        self.axes.grid(True, alpha=0.3)
        
        # Децимируем для производительности
        if len(data) > max_points:
            step = len(data) // max_points
            data = data[::step]
        
        self.axes.plot(data, color='#4A90D9', linewidth=0.8)
        self.axes.fill_between(range(len(data)), data, alpha=0.3, color='#4A90D9')
        self.draw()


class AudioCodecGUI(QMainWindow):
    """Главное окно приложения"""
    
    def __init__(self):
        super().__init__()
        self.audio_data = None
        self.sample_rate = None
        self.current_file = None
        self.processed_data = None
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle("Audio Codec Studio - DPCM & LZSS")
        self.setMinimumSize(1200, 800)
        
        # Стилизация
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1a1a2e;
            }
            QLabel {
                color: #eee;
                font-size: 12px;
            }
            QPushButton {
                background-color: #4A90D9;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #5a9ee9;
            }
            QPushButton:pressed {
                background-color: #3a7bc9;
            }
            QPushButton#danger {
                background-color: #e74c3c;
            }
            QPushButton#danger:hover {
                background-color: #c0392b;
            }
            QPushButton#success {
                background-color: #27ae60;
            }
            QPushButton#success:hover {
                background-color: #2ecc71;
            }
            QComboBox {
                background-color: #2d2d44;
                color: white;
                border: 1px solid #4A90D9;
                border-radius: 4px;
                padding: 5px;
                min-width: 120px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #2d2d44;
                color: white;
                selection-background-color: #4A90D9;
            }
            QGroupBox {
                color: #eee;
                border: 1px solid #4A90D9;
                border-radius: 8px;
                margin-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QTextEdit {
                background-color: #0d0d1a;
                color: #0f0;
                font-family: 'Courier New', monospace;
                border: 1px solid #4A90D9;
                border-radius: 4px;
            }
            QProgressBar {
                border: 1px solid #4A90D9;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #4A90D9;
                border-radius: 3px;
            }
        """)
        
        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Верхняя панель с информацией
        info_frame = QFrame()
        info_frame.setStyleSheet("""
            QFrame {
                background-color: #0d0d1a;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        info_layout = QHBoxLayout(info_frame)
        
        self.file_label = QLabel("📁 Файл: не выбран")
        self.file_label.setStyleSheet("font-size: 11px; color: #aaa;")
        info_layout.addWidget(self.file_label)
        info_layout.addStretch()
        
        self.status_label = QLabel("⚡ Готов к работе")
        self.status_label.setStyleSheet("font-size: 11px; color: #4A90D9;")
        info_layout.addWidget(self.status_label)
        
        main_layout.addWidget(info_frame)
        
        # Основной сплиттер
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)
        
        # Левая панель - управление
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Группа загрузки
        load_group = QGroupBox("📂 Загрузка аудио")
        load_layout = QVBoxLayout(load_group)
        
        self.btn_load = QPushButton("🎵 Загрузить WAV файл")
        self.btn_load.clicked.connect(self.load_audio)
        load_layout.addWidget(self.btn_load)
        
        self.info_text = QTextEdit()
        self.info_text.setMaximumHeight(120)
        self.info_text.setReadOnly(True)
        self.info_text.setPlaceholderText("Информация о файле...")
        load_layout.addWidget(self.info_text)
        
        left_layout.addWidget(load_group)
        
        # Группа параметров
        params_group = QGroupBox("⚙️ Параметры кодирования")
        params_layout = QVBoxLayout(params_group)
        
        param_row = QHBoxLayout()
        param_row.addWidget(QLabel("Алгоритм:"))
        self.algo_combo = QComboBox()
        self.algo_combo.addItems(["DPCM", "LZSS"])
        param_row.addWidget(self.algo_combo)
        param_row.addStretch()
        params_layout.addLayout(param_row)
        
        param_row2 = QHBoxLayout()
        param_row2.addWidget(QLabel("Действие:"))
        self.action_combo = QComboBox()
        self.action_combo.addItems(["encode", "decode"])
        param_row2.addWidget(self.action_combo)
        param_row2.addStretch()
        params_layout.addLayout(param_row2)
        
        left_layout.addWidget(params_group)
        
        # Группа управления
        control_group = QGroupBox("🎮 Управление")
        control_layout = QVBoxLayout(control_group)
        
        self.btn_execute = QPushButton("▶ Выполнить")
        self.btn_execute.clicked.connect(self.execute)
        self.btn_execute.setObjectName("success")
        control_layout.addWidget(self.btn_execute)
        
        self.btn_save = QPushButton("💾 Сохранить результат")
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        control_layout.addWidget(self.btn_save)
        
        self.btn_reset = QPushButton("🔄 Сбросить")
        self.btn_reset.clicked.connect(self.reset)
        self.btn_reset.setObjectName("danger")
        control_layout.addWidget(self.btn_reset)
        
        left_layout.addWidget(control_group)
        
        # Прогресс
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        left_layout.addWidget(self.progress)
        
        left_layout.addStretch()
        splitter.addWidget(left_panel)
        
        # Правая панель - визуализация
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Графики
        self.plot_original = WaveformPlot(title="📊 Исходный сигнал")
        self.plot_processed = WaveformPlot(title="🔧 Обработанный сигнал")
        
        right_layout.addWidget(self.plot_original)
        right_layout.addWidget(self.plot_processed)
        
        # Лог
        log_group = QGroupBox("📝 Лог операций")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setMaximumHeight(150)
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        right_layout.addWidget(log_group)
        
        splitter.addWidget(right_panel)
        splitter.setSizes([350, 850])
        
        # Статус бар
        self.statusBar().showMessage("Готов")
        
        # Анимация для градиента
        self.gradient_pos = 0
        
        self.log("=" * 60)
        self.log("🎧 Audio Codec Studio v1.0")
        self.log(f"📌 Доступные алгоритмы: DPCM, LZSS")
        self.log("=" * 60)
    
    def log(self, message):
        """Добавление сообщения в лог"""
        self.log_text.append(message)
        self.status_label.setText(message[:50])
    
    def load_audio(self):
        """Загрузка WAV, NPY, JSON или Pickle файла"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 
            "Выберите файл", 
            "", 
            "Все поддерживаемые (*.wav *.npy *.json *.pkl);;WAV файлы (*.wav);;Numpy файлы (*.npy);;JSON файлы (*.json);;Pickle файлы (*.pkl);;Все файлы (*.*)"
        )
        
        if not file_path:
            return
        
        self.log(f"📂 Выбран файл: {file_path}")
        
        try:
            # WAV файл
            if file_path.lower().endswith('.wav'):
                self.log(f"🔊 Загрузка WAV...")
                self.audio_data, self.sample_rate = sf.read(file_path)
                
                if len(self.audio_data.shape) > 1:
                    self.audio_data = self.audio_data[:, 0]
                    self.log("🔊 Конвертировано в моно")
                
                duration = len(self.audio_data) / self.sample_rate
                info = f"""
                📄 Имя: {file_path.split('/')[-1]}
                📊 Частота: {self.sample_rate} Гц
                📏 Длительность: {duration:.2f} сек
                🎯 Семплов: {len(self.audio_data):,}
                """
                self.info_text.setText(info)
                self.file_label.setText(f"📁 Файл: {file_path.split('/')[-1]}")
                self.plot_original.plot(self.audio_data)
                self.log(f"✅ WAV загружен! Длительность: {duration:.2f} сек")
            
            # NPY файл
            elif file_path.lower().endswith('.npy'):
                self.log(f"📊 Загрузка NPY...")
                self.audio_data = np.load(file_path, allow_pickle=True)
                self.sample_rate = 44100
                
                info = f"""
                📄 Имя: {file_path.split('/')[-1]}
                🎯 Тип: Numpy массив
                📊 Форма: {self.audio_data.shape}
                💡 Действие: выберите "decode" для восстановления
                """
                self.info_text.setText(info)
                self.file_label.setText(f"📁 NPY: {file_path.split('/')[-1]}")
                
                self.plot_original.axes.clear()
                self.plot_original.axes.set_title("📊 DPCM сжатые данные")
                show_data = self.audio_data[:500] if len(self.audio_data) > 500 else self.audio_data
                self.plot_original.axes.plot(show_data, color='#4A90D9')
                self.plot_original.axes.grid(True, alpha=0.3)
                self.plot_original.draw()
                
                self.log(f"✅ NPY загружен! Форма: {self.audio_data.shape}")
            
            # JSON файл
            elif file_path.lower().endswith('.json'):
                self.log(f"📄 Загрузка JSON...")
                import json
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.audio_data = [(item[0], item[1], item[2]) for item in data]
                self.sample_rate = 44100
                
                info = f"""
                📄 Имя: {file_path.split('/')[-1]}
                🎯 Тип: JSON (LZSS токены)
                📊 Токенов: {len(self.audio_data):,}
                💡 Действие: выберите LZSS и "decode"
                """
                self.info_text.setText(info)
                self.file_label.setText(f"📁 JSON: {file_path.split('/')[-1]}")
                
                self.plot_original.axes.clear()
                self.plot_original.axes.set_title("📊 LZSS токены")
                self.plot_original.axes.text(0.5, 0.5, f"LZSS токенов: {len(self.audio_data)}\nНажмите Decode",
                                           ha='center', va='center', transform=self.plot_original.axes.transAxes,
                                           color='#4A90D9', fontsize=12)
                self.plot_original.axes.grid(True, alpha=0.3)
                self.plot_original.draw()
                
                self.log(f"✅ JSON загружен! Токенов: {len(self.audio_data)}")
            
            # Pickle файл
            elif file_path.lower().endswith('.pkl'):
                self.log(f"📦 Загрузка Pickle...")
                import pickle
                with open(file_path, 'rb') as f:
                    self.audio_data = pickle.load(f)
                self.sample_rate = 44100
                
                info = f"""
                📄 Имя: {file_path.split('/')[-1]}
                🎯 Тип: Pickle (LZSS токены)
                📊 Токенов: {len(self.audio_data):,}
                💡 Действие: выберите LZSS и "decode"
                """
                self.info_text.setText(info)
                self.file_label.setText(f"📁 PKL: {file_path.split('/')[-1]}")
                
                self.plot_original.axes.clear()
                self.plot_original.axes.set_title("📊 LZSS токены")
                self.plot_original.axes.text(0.5, 0.5, f"LZSS токенов: {len(self.audio_data)}\nНажмите Decode",
                                           ha='center', va='center', transform=self.plot_original.axes.transAxes,
                                           color='#4A90D9', fontsize=12)
                self.plot_original.axes.grid(True, alpha=0.3)
                self.plot_original.draw()
                
                self.log(f"✅ Pickle загружен! Токенов: {len(self.audio_data)}")
            
            else:
                QMessageBox.warning(self, "Ошибка", f"Неподдерживаемый формат: {file_path}\nИспользуйте: .wav, .npy, .json, .pkl")
                return
            
            self.current_file = file_path
            self.statusBar().showMessage(f"Загружено: {file_path.split('/')[-1]}")
            
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить файл:\n{str(e)}")
            self.log(f"❌ Ошибка загрузки: {str(e)}")
            import traceback
            self.log(traceback.format_exc())
    
    def execute(self):
        """Выполнение кодирования/декодирования"""
        if self.audio_data is None:
            QMessageBox.warning(self, "Предупреждение", "Сначала загрузите аудиофайл!")
            return
        
        self.btn_execute.setEnabled(False)
        self.btn_load.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        
        algorithm = self.algo_combo.currentText()
        action = self.action_combo.currentText()
        
        self.log(f"🚀 Запуск {action} для алгоритма {algorithm}")
        
        # Запускаем обработку в потоке
        self.processor = AudioProcessor(
            self.audio_data.copy(), 
            self.sample_rate, 
            algorithm, 
            action
        )
        self.processor.progress.connect(self.update_progress)
        self.processor.log.connect(self.log)
        self.processor.finished.connect(self.on_finished)
        self.processor.error.connect(self.on_error)
        self.processor.start()
    
    def update_progress(self, value):
        self.progress.setValue(value)
    
    def on_finished(self, result, original_size):
        self.processed_data = result
        self.progress.setValue(100)
        self.progress.setVisible(False)
        
        # Расчет сжатия
        if isinstance(result, np.ndarray):
            new_size = result.nbytes
            ratio = (1 - new_size / original_size) * 100
            self.log(f"✅ Операция завершена! Сжатие: {ratio:.1f}%")
            self.plot_processed.plot(result)
        elif isinstance(result, list):
            # Для LZSS токенов
            approx_size = len(result) * 4  # примерная оценка
            ratio = (1 - approx_size / original_size) * 100
            self.log(f"✅ Операция завершена! Токенов: {len(result)}")
        
        self.btn_save.setEnabled(True)
        self.btn_execute.setEnabled(True)
        self.btn_load.setEnabled(True)
        self.statusBar().showMessage("Операция завершена")
    
    def on_error(self, error_msg):
        self.progress.setVisible(False)
        self.btn_execute.setEnabled(True)
        self.btn_load.setEnabled(True)
        QMessageBox.critical(self, "Ошибка", error_msg)
        self.log(f"❌ Ошибка: {error_msg}")
    
    def save_result(self):
        """Сохранение результата"""
        if self.processed_data is None:
            QMessageBox.warning(self, "Предупреждение", "Нет данных для сохранения!")
            return
        
        algorithm = self.algo_combo.currentText()
        action = self.action_combo.currentText()
        
        # Определяем тип результата
        is_lzss_result = isinstance(self.processed_data, list) and len(self.processed_data) > 0 and isinstance(self.processed_data[0], tuple)
        
        if is_lzss_result:
            # LZSS результат — сохраняем как JSON или Pickle
            file_path, selected_filter = QFileDialog.getSaveFileName(
                self, "Сохранить LZSS результат", "", 
                "JSON Files (*.json);;Pickle Files (*.pkl);;All Files (*)"
            )
            
            if not file_path:
                return
            
            try:
                if file_path.endswith('.json'):
                    # Сохраняем как JSON (читаемый, но больше размер)
                    # Конвертируем кортежи в списки для JSON
                    serializable_data = [(t[0], t[1], t[2] if len(t) > 2 else None) for t in self.processed_data]
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(serializable_data, f, indent=2)
                    self.log(f"💾 LZSS результат сохранен как JSON: {file_path}")
                elif file_path.endswith('.pkl'):
                    # Сохраняем как Pickle (компактнее, но нечитаемый)
                    with open(file_path, 'wb') as f:
                        pickle.dump(self.processed_data, f)
                    self.log(f"💾 LZSS результат сохранен как Pickle: {file_path}")
                else:
                    # По умолчанию Pickle
                    with open(file_path + '.pkl', 'wb') as f:
                        pickle.dump(self.processed_data, f)
                    self.log(f"💾 LZSS результат сохранен как {file_path}.pkl")
                
                QMessageBox.information(self, "Успех", f"LZSS результат сохранен:\n{file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить LZSS результат:\n{str(e)}")
                self.log(f"❌ Ошибка сохранения: {str(e)}")
            
            return
        
        # Далее — обычное сохранение для аудиоданных
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "", 
            "WAV Files (*.wav);;Numpy Files (*.npy);;All Files (*)"
        )
        
        if not file_path:
            return
        
        try:
            if file_path.endswith('.wav'):
                if isinstance(self.processed_data, np.ndarray):
                    if self.processed_data.dtype == np.int8:
                        converted = self.processed_data.astype(np.float32) / 127.0
                        sf.write(file_path, converted, self.sample_rate)
                        self.log(f"💾 Результат (int8) сконвертирован в float32 и сохранен как WAV")
                    elif self.processed_data.dtype in [np.float32, np.float64]:
                        sf.write(file_path, self.processed_data, self.sample_rate)
                    elif self.processed_data.dtype in [np.int16, np.int32]:
                        normalized = self.processed_data.astype(np.float32) / 32768.0
                        sf.write(file_path, normalized, self.sample_rate)
                    else:
                        converted = self.processed_data.astype(np.float32)
                        if np.abs(converted).max() > 1.0:
                            converted = converted / 32768.0
                        sf.write(file_path, converted, self.sample_rate)
                else:
                    QMessageBox.warning(self, "Ошибка", f"Неизвестный тип данных: {type(self.processed_data)}")
                    return
                    
            elif file_path.endswith('.npy'):
                np.save(file_path, self.processed_data)
                self.log(f"💾 Данные сохранены как {file_path}")
            else:
                np.save(file_path + '.npy', self.processed_data)
                self.log(f"💾 Данные сохранены как {file_path}.npy")
            
            QMessageBox.information(self, "Успех", f"Файл сохранен:\n{file_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить:\n{str(e)}")
            self.log(f"❌ Ошибка сохранения: {str(e)}")
    
    def reset(self):
        """Сброс всего состояния"""
        self.audio_data = None
        self.processed_data = None
        self.current_file = None
        self.file_label.setText("📁 Файл: не выбран")
        self.info_text.clear()
        self.plot_original.axes.clear()
        self.plot_original.axes.set_title("📊 Исходный сигнал")
        self.plot_original.axes.grid(True, alpha=0.3)
        self.plot_original.draw()
        self.plot_processed.axes.clear()
        self.plot_processed.axes.set_title("🔧 Обработанный сигнал")
        self.plot_processed.axes.grid(True, alpha=0.3)
        self.plot_processed.draw()
        self.btn_save.setEnabled(False)
        self.log("🔄 Состояние сброшено")
        self.statusBar().showMessage("Готов")


def main():
    app = QApplication(sys.argv)
    
    # Темная тема
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(26, 26, 46))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.Base, QColor(13, 13, 26))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(26, 26, 46))
    palette.setColor(QPalette.ColorRole.Text, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.Button, QColor(45, 45, 68))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(74, 144, 217))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(238, 238, 238))
    app.setPalette(palette)
    
    window = AudioCodecGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()