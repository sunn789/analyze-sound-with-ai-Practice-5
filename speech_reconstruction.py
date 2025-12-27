"""
تمرینات درس پردازش گفتار - سری پنجم
بازسازی بخش‌های از بین رفته سیگنال گفتار
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from scipy.fft import fft, ifft, fftshift
import warnings
warnings.filterwarnings('ignore')

# تنظیمات نمایش فارسی
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class SpeechReconstruction:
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
        
    def plot_original_signal(self):
        """نمایش سیگنال اصلی"""
        plt.figure(figsize=(14, 6))
        plt.plot(self.time_axis, self.original_signal)
        plt.xlabel('زمان (ثانیه)', fontsize=12)
        plt.ylabel('دامنه', fontsize=12)
        plt.title('سیگنال گفتار اصلی', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('original_signal.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"نرخ نمونه‌برداری: {self.sample_rate} Hz")
        print(f"طول سیگنال: {len(self.original_signal) / self.sample_rate:.2f} ثانیه")
        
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
        
        print(f"بخش حذف شده: از نمونه {start_idx} تا {end_idx}")
        print(f"مدت زمان حذف شده: {gap_duration_ms} میلی‌ثانیه")
        
        # نمایش سیگنال آسیب دیده
        plt.figure(figsize=(14, 6))
        plt.plot(self.time_axis, self.original_signal, 'b-', label='سیگنال اصلی', alpha=0.7)
        plt.plot(self.time_axis, self.damaged_signal, 'r-', label='سیگنال آسیب دیده', linewidth=1.5)
        gap_time_start = start_idx / self.sample_rate
        gap_time_end = end_idx / self.sample_rate
        plt.axvspan(gap_time_start, gap_time_end, alpha=0.3, color='yellow', label='بخش حذف شده')
        plt.xlabel('زمان (ثانیه)', fontsize=12)
        plt.ylabel('دامنه', fontsize=12)
        plt.title('سیگنال گفتار با بخش حذف شده', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('damaged_signal.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_spectrogram(self, signal_data, title='اسپکتوگرام'):
        """رسم اسپکتوگرام"""
        plt.figure(figsize=(14, 8))
        f, t, Sxx = signal.spectrogram(signal_data, self.sample_rate, 
                                       nperseg=512, noverlap=256, 
                                       window='hann')
        plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud', cmap='viridis')
        plt.colorbar(label='توان (dB)')
        plt.ylabel('فرکانس (Hz)', fontsize=12)
        plt.xlabel('زمان (ثانیه)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        
        # مشخص کردن بخش حذف شده
        if self.gap_start is not None:
            gap_time_start = self.gap_start / self.sample_rate
            gap_time_end = self.gap_end / self.sample_rate
            plt.axvspan(gap_time_start, gap_time_end, alpha=0.3, color='red', 
                       label='بخش حذف شده')
            plt.legend()
        
        plt.ylim([0, min(8000, self.sample_rate/2)])
        plt.tight_layout()
        plt.savefig(f'{title.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def real_cepstrum_reconstruction(self):
        """بازسازی با کپستروم حقیقی"""
        if self.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.damaged_signal.copy()
        gap_length = self.gap_end - self.gap_start
        
        # استفاده از بخش قبل و بعد از گپ برای تخمین
        window_before = self.damaged_signal[max(0, self.gap_start - gap_length*2):self.gap_start]
        window_after = self.damaged_signal[self.gap_end:min(len(self.damaged_signal), 
                                                             self.gap_end + gap_length*2)]
        
        if len(window_before) > 0:
            # محاسبه کپستروم حقیقی
            def real_cepstrum(x):
                # اضافه کردن صفر برای جلوگیری از aliasing
                x_padded = np.pad(x, (0, len(x)), mode='constant')
                X = fft(x_padded)
                log_X = np.log(np.abs(X) + 1e-10)
                cep = np.real(ifft(log_X))
                return cep[:len(x)]
            
            cep_before = real_cepstrum(window_before)
            
            if len(window_after) > 0:
                cep_after = real_cepstrum(window_after)
                # میانگین کپستروم‌ها
                min_len = min(len(cep_before), len(cep_after))
                cep_avg = (cep_before[:min_len] + cep_after[:min_len]) / 2
            else:
                cep_avg = cep_before
            
            # استفاده از بخش low-time cepstrum برای بازسازی
            # معمولاً 20-30 نمونه اول مهم هستند
            lifter_length = min(30, len(cep_avg) // 2)
            cep_lifted = cep_avg.copy()
            cep_lifted[lifter_length:] = 0
            
            # بازسازی از کپستروم
            cep_padded = np.pad(cep_lifted, (0, len(cep_lifted)), mode='constant')
            log_X_recon = fft(cep_padded)
            X_recon = np.exp(log_X_recon)
            x_recon = np.real(ifft(X_recon))[:len(cep_lifted)]
            
            # نرمال‌سازی و قرار دادن در گپ
            if len(x_recon) >= gap_length:
                gap_signal = x_recon[:gap_length]
            else:
                # تکرار برای پر کردن گپ
                repeat_factor = int(np.ceil(gap_length / len(x_recon)))
                gap_signal = np.tile(x_recon, repeat_factor)[:gap_length]
            
            # نرمال‌سازی بر اساس آماری بخش قبل
            if np.std(window_before) > 0:
                gap_signal = gap_signal * (np.std(window_before) / (np.std(gap_signal) + 1e-10))
            
            # اعمال پنجره
            fade_in = np.linspace(0, 1, min(50, gap_length // 4))
            fade_out = np.linspace(1, 0, min(50, gap_length // 4))
            if len(fade_in) > 0 and len(fade_out) > 0:
                window = np.ones(gap_length)
                window[:len(fade_in)] = fade_in
                window[-len(fade_out):] = fade_out
                gap_signal = gap_signal * window
            
            reconstructed[self.gap_start:self.gap_end] = gap_signal
        
        return reconstructed
    
    def complex_cepstrum_reconstruction(self):
        """بازسازی با کپستروم مختلط"""
        if self.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.damaged_signal.copy()
        gap_length = self.gap_end - self.gap_start
        
        window_before = self.damaged_signal[max(0, self.gap_start - gap_length*2):self.gap_start]
        window_after = self.damaged_signal[self.gap_end:min(len(self.damaged_signal), 
                                                             self.gap_end + gap_length*2)]
        
        if len(window_before) > 0:
            def complex_cepstrum(x):
                # اضافه کردن صفر برای جلوگیری از aliasing
                x_padded = np.pad(x, (0, len(x)), mode='constant')
                X = fft(x_padded)
                # استفاده از unwrap برای فاز
                magnitude = np.abs(X) + 1e-10
                phase = np.unwrap(np.angle(X))
                log_X = np.log(magnitude) + 1j * phase
                cep = ifft(log_X)
                return cep[:len(x)]
            
            cep_before = complex_cepstrum(window_before)
            
            if len(window_after) > 0:
                cep_after = complex_cepstrum(window_after)
                min_len = min(len(cep_before), len(cep_after))
                cep_avg = (cep_before[:min_len] + cep_after[:min_len]) / 2
            else:
                cep_avg = cep_before
            
            # استفاده از بخش low-time cepstrum
            lifter_length = min(30, len(cep_avg) // 2)
            cep_lifted = cep_avg.copy()
            cep_lifted[lifter_length:] = 0
            
            # بازسازی
            cep_padded = np.pad(cep_lifted, (0, len(cep_lifted)), mode='constant')
            log_X_recon = fft(cep_padded)
            X_recon = np.exp(log_X_recon)
            x_recon = np.real(ifft(X_recon))[:len(cep_lifted)]
            
            if len(x_recon) >= gap_length:
                gap_signal = x_recon[:gap_length]
            else:
                repeat_factor = int(np.ceil(gap_length / len(x_recon)))
                gap_signal = np.tile(x_recon, repeat_factor)[:gap_length]
            
            # نرمال‌سازی
            if np.std(window_before) > 0:
                gap_signal = gap_signal * (np.std(window_before) / (np.std(gap_signal) + 1e-10))
            
            # اعمال پنجره
            fade_in = np.linspace(0, 1, min(50, gap_length // 4))
            fade_out = np.linspace(1, 0, min(50, gap_length // 4))
            if len(fade_in) > 0 and len(fade_out) > 0:
                window = np.ones(gap_length)
                window[:len(fade_in)] = fade_in
                window[-len(fade_out):] = fade_out
                gap_signal = gap_signal * window
            
            reconstructed[self.gap_start:self.gap_end] = gap_signal
        
        return reconstructed
    
    def root_cepstrum_reconstruction(self, root=2):
        """بازسازی با Cepstrum Root"""
        if self.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.damaged_signal.copy()
        gap_length = self.gap_end - self.gap_start
        
        window_before = self.damaged_signal[max(0, self.gap_start - gap_length*2):self.gap_start]
        window_after = self.damaged_signal[self.gap_end:min(len(self.damaged_signal), 
                                                             self.gap_end + gap_length*2)]
        
        if len(window_before) > 0:
            def root_cepstrum(x, r=root):
                x_padded = np.pad(x, (0, len(x)), mode='constant')
                X = fft(x_padded)
                X_abs = np.abs(X) + 1e-10
                X_root = np.power(X_abs, 1.0/r)
                log_X = np.log(X_root)
                cep = np.real(ifft(log_X))
                return cep[:len(x)]
            
            cep_before = root_cepstrum(window_before)
            
            if len(window_after) > 0:
                cep_after = root_cepstrum(window_after)
                min_len = min(len(cep_before), len(cep_after))
                cep_avg = (cep_before[:min_len] + cep_after[:min_len]) / 2
            else:
                cep_avg = cep_before
            
            # استفاده از بخش low-time cepstrum
            lifter_length = min(30, len(cep_avg) // 2)
            cep_lifted = cep_avg.copy()
            cep_lifted[lifter_length:] = 0
            
            # بازسازی
            cep_padded = np.pad(cep_lifted, (0, len(cep_lifted)), mode='constant')
            log_X_recon = fft(cep_padded)
            X_recon = np.power(np.exp(log_X_recon), root)  # معکوس root
            x_recon = np.real(ifft(X_recon))[:len(cep_lifted)]
            
            if len(x_recon) >= gap_length:
                gap_signal = x_recon[:gap_length]
            else:
                repeat_factor = int(np.ceil(gap_length / len(x_recon)))
                gap_signal = np.tile(x_recon, repeat_factor)[:gap_length]
            
            # نرمال‌سازی
            if np.std(window_before) > 0:
                gap_signal = gap_signal * (np.std(window_before) / (np.std(gap_signal) + 1e-10))
            
            # اعمال پنجره
            fade_in = np.linspace(0, 1, min(50, gap_length // 4))
            fade_out = np.linspace(1, 0, min(50, gap_length // 4))
            if len(fade_in) > 0 and len(fade_out) > 0:
                window = np.ones(gap_length)
                window[:len(fade_in)] = fade_in
                window[-len(fade_out):] = fade_out
                gap_signal = gap_signal * window
            
            reconstructed[self.gap_start:self.gap_end] = gap_signal
        
        return reconstructed
    
    def lpc_reconstruction(self, order=12):
        """بازسازی با مدل LPC"""
        if self.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.damaged_signal.copy()
        gap_length = self.gap_end - self.gap_start
        
        # استفاده از بخش قبل و بعد از گپ برای تخمین پارامترهای LPC
        window_before = self.damaged_signal[max(0, self.gap_start - gap_length*3):self.gap_start]
        window_after = self.damaged_signal[self.gap_end:min(len(self.damaged_signal), 
                                                             self.gap_end + gap_length*3)]
        
        # استفاده از بخش قبل برای تخمین LPC
        if len(window_before) > order:
            # محاسبه ضرایب LPC
            lpc_coeffs = signal.lpc(window_before, order)
            
            # تولید excitation (نویز سفید یا استفاده از باقیمانده)
            residual = signal.lfilter(lpc_coeffs, [1], window_before)
            
            # استفاده از آخرین مقادیر residual برای تولید سیگنال
            if len(residual) >= gap_length:
                excitation = residual[-gap_length:]
            else:
                # تکرار یا استفاده از نویز سفید
                if len(residual) > 0:
                    repeat_factor = int(np.ceil(gap_length / len(residual)))
                    excitation = np.tile(residual, repeat_factor)[:gap_length]
                else:
                    excitation = np.random.normal(0, np.std(window_before) * 0.1, gap_length)
            
            # تولید سیگنال با استفاده از فیلتر LPC
            lpc_signal = signal.lfilter([1], lpc_coeffs, excitation)
            
            # نرمال‌سازی بر اساس آماری بخش قبل
            if np.std(window_before) > 0:
                lpc_signal = lpc_signal * (np.std(window_before) / (np.std(lpc_signal) + 1e-10))
            if np.mean(np.abs(window_before)) > 0:
                lpc_signal = lpc_signal + np.mean(window_before) - np.mean(lpc_signal)
            
            # اعمال پنجره برای نرم‌تر شدن اتصال
            fade_in = np.linspace(0, 1, min(50, gap_length // 4))
            fade_out = np.linspace(1, 0, min(50, gap_length // 4))
            if len(fade_in) > 0 and len(fade_out) > 0:
                window = np.ones(gap_length)
                window[:len(fade_in)] = fade_in
                window[-len(fade_out):] = fade_out
                lpc_signal = lpc_signal * window
            
            reconstructed[self.gap_start:self.gap_end] = lpc_signal
        
        return reconstructed
    
    def calculate_snr(self, original, reconstructed):
        """محاسبه نسبت سیگنال به نویز (SNR)"""
        signal_power = np.mean(original**2)
        noise_power = np.mean((original - reconstructed)**2)
        if noise_power > 0:
            snr_db = 10 * np.log10(signal_power / noise_power)
        else:
            snr_db = np.inf
        return snr_db
    
    def calculate_mse(self, original, reconstructed):
        """محاسبه میانگین مربعات خطا"""
        return np.mean((original - reconstructed)**2)
    
    def compare_reconstructions(self):
        """مقایسه روش‌های مختلف بازسازی"""
        if self.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
        
        methods = {
            'Real Cepstrum': self.real_cepstrum_reconstruction(),
            'Complex Cepstrum': self.complex_cepstrum_reconstruction(),
            'Root Cepstrum': self.root_cepstrum_reconstruction(),
            'LPC': self.lpc_reconstruction()
        }
        
        # محاسبه معیارهای کیفیت
        results = {}
        for method_name, reconstructed in methods.items():
            snr = self.calculate_snr(self.original_signal, reconstructed)
            mse = self.calculate_mse(self.original_signal, reconstructed)
            results[method_name] = {'SNR': snr, 'MSE': mse}
            print(f"\n{method_name}:")
            print(f"  SNR: {snr:.2f} dB")
            print(f"  MSE: {mse:.6f}")
        
        # نمایش مقایسه
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # سیگنال اصلی
        axes[0, 0].plot(self.time_axis, self.original_signal, 'b-', linewidth=1.5)
        axes[0, 0].set_title('سیگنال اصلی', fontweight='bold')
        axes[0, 0].set_xlabel('زمان (ثانیه)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # سیگنال آسیب دیده
        axes[0, 1].plot(self.time_axis, self.damaged_signal, 'r-', linewidth=1.5)
        axes[0, 1].set_title('سیگنال آسیب دیده', fontweight='bold')
        axes[0, 1].set_xlabel('زمان (ثانیه)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # روش‌های بازسازی
        colors = ['g', 'm', 'c', 'orange']
        for idx, (method_name, reconstructed) in enumerate(methods.items()):
            row = 1 if idx < 2 else 0
            col = 2 if idx < 2 else (idx - 2) + 2
            if col >= 3:
                continue
            axes[row, col].plot(self.time_axis, reconstructed, colors[idx], linewidth=1.5)
            axes[row, col].set_title(f'{method_name}\nSNR: {results[method_name]["SNR"]:.2f} dB', 
                                    fontweight='bold')
            axes[row, col].set_xlabel('زمان (ثانیه)')
            axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('reconstruction_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return methods, results
    
    def add_noise(self, noise_type='gaussian', snr_db=10):
        """افزودن نویز به سیگنال آسیب دیده"""
        if self.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
        
        signal_power = np.mean(self.damaged_signal**2)
        noise_power = signal_power / (10**(snr_db/10))
        
        if noise_type == 'gaussian':
            noise = np.random.normal(0, np.sqrt(noise_power), len(self.damaged_signal))
        elif noise_type == 'babble':
            # نویز همهمه (شبیه‌سازی با نویز گوسی رنگی)
            white_noise = np.random.normal(0, 1, len(self.damaged_signal))
            # فیلتر برای شبیه‌سازی همهمه
            b, a = signal.butter(4, [0.1, 0.4], btype='band')
            noise = signal.filtfilt(b, a, white_noise)
            noise = noise * np.sqrt(noise_power / np.var(noise))
        else:  # noisex-92 style (white noise)
            noise = np.random.normal(0, np.sqrt(noise_power), len(self.damaged_signal))
        
        noisy_signal = self.damaged_signal + noise
        return noisy_signal, noise
    
    def denoise_signal(self, noisy_signal, method='wiener'):
        """حذف نویز از سیگنال"""
        if method == 'wiener':
            # فیلتر وینر ساده
            # تخمین طیف نویز از بخش‌های خاموش
            noise_estimate = np.std(noisy_signal[self.damaged_signal == 0])
            signal_estimate = np.std(noisy_signal)
            
            # فیلتر وینر
            alpha = 1 - (noise_estimate / signal_estimate)**2
            alpha = max(0, min(1, alpha))
            denoised = alpha * noisy_signal
            
        elif method == 'spectral_subtraction':
            # تفریق طیفی
            fft_signal = fft(noisy_signal)
            fft_magnitude = np.abs(fft_signal)
            fft_phase = np.angle(fft_signal)
            
            # تخمین طیف نویز
            noise_spectrum = np.median(fft_magnitude) * 0.5
            
            # تفریق
            enhanced_magnitude = np.maximum(fft_magnitude - noise_spectrum, 
                                          fft_magnitude * 0.1)
            enhanced_fft = enhanced_magnitude * np.exp(1j * fft_phase)
            denoised = np.real(ifft(enhanced_fft))
            
        else:  # moving average
            window_size = int(self.sample_rate * 0.01)  # 10ms
            denoised = np.convolve(noisy_signal, 
                                  np.ones(window_size)/window_size, 
                                  mode='same')
        
        return denoised


def main():
    """تابع اصلی"""
    print("=" * 60)
    print("تمرینات درس پردازش گفتار - سری پنجم")
    print("بازسازی بخش‌های از بین رفته سیگنال گفتار")
    print("=" * 60)
    
    # بارگذاری فایل صوتی
    audio_file = 'audio.wav'
    sr = SpeechReconstruction(audio_file)
    
    # بخش 1: خواندن و نمایش سیگنال
    print("\n" + "=" * 60)
    print("بخش 1: خواندن و نمایش سیگنال گفتار")
    print("=" * 60)
    sr.plot_original_signal()
    
    # ایجاد بخش حذف شده
    sr.create_gap(gap_duration_ms=200, gap_position='middle')
    
    # رسم اسپکتوگرام
    print("\nرسم اسپکتوگرام سیگنال ناقص...")
    sr.plot_spectrogram(sr.damaged_signal, 'اسپکتوگرام سیگنال ناقص')
    
    # بخش 2: بازسازی با روش‌های مختلف
    print("\n" + "=" * 60)
    print("بخش 2: بازسازی سیگنال با روش‌های مختلف")
    print("=" * 60)
    
    methods, results = sr.compare_reconstructions()
    
    # بخش 3: بازسازی سیگنال نویزی
    print("\n" + "=" * 60)
    print("بخش 3: بازسازی سیگنال نویزی")
    print("=" * 60)
    
    # ذخیره سیگنال آسیب دیده اصلی
    original_damaged = sr.damaged_signal.copy()
    original_gap_start = sr.gap_start
    original_gap_end = sr.gap_end
    
    noise_types = ['gaussian', 'babble', 'noisex']
    for noise_type in noise_types:
        print(f"\nافزودن نویز {noise_type}...")
        # بازگرداندن سیگنال آسیب دیده اصلی
        sr.damaged_signal = original_damaged.copy()
        sr.gap_start = original_gap_start
        sr.gap_end = original_gap_end
        
        noisy_signal, noise = sr.add_noise(noise_type=noise_type, snr_db=10)
        
        # اطمینان از اینکه گپ در سیگنال نویزی هم وجود دارد
        noisy_damaged = noisy_signal.copy()
        noisy_damaged[sr.gap_start:sr.gap_end] = 0
        
        # بازسازی با LPC (بهترین روش معمولاً)
        sr.damaged_signal = noisy_damaged
        lpc_reconstructed = sr.lpc_reconstruction()
        
        # حذف نویز و بازسازی
        denoised = sr.denoise_signal(noisy_damaged, method='wiener')
        # اطمینان از اینکه گپ بعد از حذف نویز هم وجود دارد
        denoised[sr.gap_start:sr.gap_end] = 0
        sr.damaged_signal = denoised
        denoised_reconstructed = sr.lpc_reconstruction()
        
        # محاسبه معیارهای کیفیت
        snr_noisy = sr.calculate_snr(sr.original_signal, lpc_reconstructed)
        snr_denoised = sr.calculate_snr(sr.original_signal, denoised_reconstructed)
        
        # نمایش نتایج
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        axes[0, 0].plot(sr.time_axis, noisy_damaged, 'r-', linewidth=1)
        axes[0, 0].axvspan(sr.gap_start/sr.sample_rate, sr.gap_end/sr.sample_rate, 
                          alpha=0.3, color='yellow')
        axes[0, 0].set_title(f'سیگنال نویزی آسیب دیده ({noise_type})', fontweight='bold')
        axes[0, 0].set_xlabel('زمان (ثانیه)')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(sr.time_axis, lpc_reconstructed, 'g-', linewidth=1)
        axes[0, 1].set_title(f'بازسازی بدون حذف نویز\nSNR: {snr_noisy:.2f} dB', 
                            fontweight='bold')
        axes[0, 1].set_xlabel('زمان (ثانیه)')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(sr.time_axis, denoised, 'b-', linewidth=1)
        axes[1, 0].axvspan(sr.gap_start/sr.sample_rate, sr.gap_end/sr.sample_rate, 
                          alpha=0.3, color='yellow')
        axes[1, 0].set_title('سیگنال پس از حذف نویز', fontweight='bold')
        axes[1, 0].set_xlabel('زمان (ثانیه)')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(sr.time_axis, denoised_reconstructed, 'm-', linewidth=1)
        axes[1, 1].set_title(f'بازسازی پس از حذف نویز\nSNR: {snr_denoised:.2f} dB', 
                            fontweight='bold')
        axes[1, 1].set_xlabel('زمان (ثانیه)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'noisy_reconstruction_{noise_type}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"  SNR بازسازی بدون حذف نویز: {snr_noisy:.2f} dB")
        print(f"  SNR بازسازی با حذف نویز: {snr_denoised:.2f} dB")
    
    # بازگرداندن سیگنال آسیب دیده اصلی
    sr.damaged_signal = original_damaged.copy()
    sr.gap_start = original_gap_start
    sr.gap_end = original_gap_end
    
    print("\n" + "=" * 60)
    print("پایان تمرین")
    print("=" * 60)


if __name__ == "__main__":
    main()

