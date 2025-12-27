"""
توابع کمکی مشترک برای پردازش سیگنال گفتار
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

# تنظیمات نمایش فارسی
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


class AudioProcessor:
    """کلاس پایه برای پردازش فایل‌های صوتی"""
    
    def __init__(self, audio_file):
        """بارگذاری فایل صوتی"""
        self.audio_file = audio_file
        self.sample_rate, self.original_signal = wavfile.read(audio_file)
        
        # تبدیل به مونو اگر استریو باشد
        if len(self.original_signal.shape) > 1:
            self.original_signal = np.mean(self.original_signal, axis=1)
        
        # نرمال‌سازی
        self.original_signal = self.original_signal.astype(np.float32)
        if np.max(np.abs(self.original_signal)) > 0:
            self.original_signal = self.original_signal / np.max(np.abs(self.original_signal))
        
        self.time_axis = np.arange(len(self.original_signal)) / self.sample_rate
        self.damaged_signal = None
        self.gap_start = None
        self.gap_end = None
    
    def create_gap(self, gap_duration_ms=200, gap_position='middle'):
        """
        ایجاد بخش حذف شده در سیگنال
        gap_duration_ms: مدت زمان حذف شده به میلی‌ثانیه
        gap_position: موقعیت حذف ('middle', 'start', 'end', یا 'random')
        """
        gap_samples = int(self.sample_rate * gap_duration_ms / 1000.0)
        
        if gap_position == 'middle':
            start_idx = len(self.original_signal) // 2 - gap_samples // 2
        elif gap_position == 'start':
            start_idx = 0
        elif gap_position == 'end':
            start_idx = len(self.original_signal) - gap_samples
        else:  # random
            start_idx = np.random.randint(0, len(self.original_signal) - gap_samples)
        
        end_idx = start_idx + gap_samples
        
        self.damaged_signal = self.original_signal.copy()
        self.damaged_signal[start_idx:end_idx] = 0
        self.gap_start = start_idx
        self.gap_end = end_idx
        
        return start_idx, end_idx

