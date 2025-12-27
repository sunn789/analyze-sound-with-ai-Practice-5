"""
بخش 2: بازسازی سیگنال با روش‌های مختلف
تمرینات درس پردازش گفتار - سری پنجم
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, ifft
from scipy.linalg import solve_toeplitz
from utils import AudioProcessor
import arabic_reshaper
from bidi.algorithm import get_display

# تنظیمات نمایش فارسی
import matplotlib
matplotlib.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'Tahoma', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['text.usetex'] = False

def persian_text(text):
    """تبدیل متن فارسی به فرمت قابل نمایش RTL"""
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    return bidi_text


class ReconstructionMethods:
    """کلاس شامل روش‌های مختلف بازسازی"""
    
    def __init__(self, processor):
        self.processor = processor
    
    def real_cepstrum_reconstruction(self):
        """بازسازی با کپستروم حقیقی"""
        if self.processor.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.processor.damaged_signal.copy()
        gap_length = self.processor.gap_end - self.processor.gap_start
        
        window_before = self.processor.damaged_signal[
            max(0, self.processor.gap_start - gap_length*2):self.processor.gap_start]
        window_after = self.processor.damaged_signal[
            self.processor.gap_end:min(len(self.processor.damaged_signal), 
                                       self.processor.gap_end + gap_length*2)]
        
        if len(window_before) > 0:
            def real_cepstrum(x):
                x_padded = np.pad(x, (0, len(x)), mode='constant')
                X = fft(x_padded)
                log_X = np.log(np.abs(X) + 1e-10)
                cep = np.real(ifft(log_X))
                return cep[:len(x)]
            
            cep_before = real_cepstrum(window_before)
            
            if len(window_after) > 0:
                cep_after = real_cepstrum(window_after)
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
            
            reconstructed[self.processor.gap_start:self.processor.gap_end] = gap_signal
        
        return reconstructed
    
    def complex_cepstrum_reconstruction(self):
        """بازسازی با کپستروم مختلط"""
        if self.processor.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.processor.damaged_signal.copy()
        gap_length = self.processor.gap_end - self.processor.gap_start
        
        window_before = self.processor.damaged_signal[
            max(0, self.processor.gap_start - gap_length*2):self.processor.gap_start]
        window_after = self.processor.damaged_signal[
            self.processor.gap_end:min(len(self.processor.damaged_signal), 
                                       self.processor.gap_end + gap_length*2)]
        
        if len(window_before) > 0:
            def complex_cepstrum(x):
                x_padded = np.pad(x, (0, len(x)), mode='constant')
                X = fft(x_padded)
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
            
            reconstructed[self.processor.gap_start:self.processor.gap_end] = gap_signal
        
        return reconstructed
    
    def root_cepstrum_reconstruction(self, root=2):
        """بازسازی با Cepstrum Root"""
        if self.processor.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.processor.damaged_signal.copy()
        gap_length = self.processor.gap_end - self.processor.gap_start
        
        window_before = self.processor.damaged_signal[
            max(0, self.processor.gap_start - gap_length*2):self.processor.gap_start]
        window_after = self.processor.damaged_signal[
            self.processor.gap_end:min(len(self.processor.damaged_signal), 
                                       self.processor.gap_end + gap_length*2)]
        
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
            X_recon = np.power(np.exp(log_X_recon), root)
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
            
            reconstructed[self.processor.gap_start:self.processor.gap_end] = gap_signal
        
        return reconstructed
    
    def _lpc_coeffs(self, x, order):
        """محاسبه ضرایب LPC با استفاده از روش Levinson-Durbin"""
        if len(x) < order:
            order = len(x) - 1
        
        # محاسبه خودهمبستگی
        r = np.array([np.sum(x[i:] * x[:len(x)-i]) for i in range(order+1)])
        
        # الگوریتم Levinson-Durbin
        a = np.zeros(order+1)
        a[0] = 1.0
        e = r[0]
        
        for i in range(1, order+1):
            k = -np.sum(a[:i] * r[i:0:-1]) / e
            a[1:i+1] = a[1:i+1] + k * a[i-1::-1]
            e = e * (1 - k*k)
        
        return a
    
    def lpc_reconstruction(self, order=12):
        """بازسازی با مدل LPC"""
        if self.processor.damaged_signal is None:
            raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
            
        reconstructed = self.processor.damaged_signal.copy()
        gap_length = self.processor.gap_end - self.processor.gap_start
        
        window_before = self.processor.damaged_signal[
            max(0, self.processor.gap_start - gap_length*3):self.processor.gap_start]
        
        if len(window_before) > order:
            # محاسبه ضرایب LPC
            lpc_coeffs = self._lpc_coeffs(window_before, order)
            
            # تولید excitation
            residual = signal.lfilter(lpc_coeffs, [1], window_before)
            
            if len(residual) >= gap_length:
                excitation = residual[-gap_length:]
            else:
                if len(residual) > 0:
                    repeat_factor = int(np.ceil(gap_length / len(residual)))
                    excitation = np.tile(residual, repeat_factor)[:gap_length]
                else:
                    excitation = np.random.normal(0, np.std(window_before) * 0.1, gap_length)
            
            # تولید سیگنال
            lpc_signal = signal.lfilter([1], lpc_coeffs, excitation)
            
            # نرمال‌سازی
            if np.std(window_before) > 0:
                lpc_signal = lpc_signal * (np.std(window_before) / (np.std(lpc_signal) + 1e-10))
            if np.mean(np.abs(window_before)) > 0:
                lpc_signal = lpc_signal + np.mean(window_before) - np.mean(lpc_signal)
            
            # اعمال پنجره
            fade_in = np.linspace(0, 1, min(50, gap_length // 4))
            fade_out = np.linspace(1, 0, min(50, gap_length // 4))
            if len(fade_in) > 0 and len(fade_out) > 0:
                window = np.ones(gap_length)
                window[:len(fade_in)] = fade_in
                window[-len(fade_out):] = fade_out
                lpc_signal = lpc_signal * window
            
            reconstructed[self.processor.gap_start:self.processor.gap_end] = lpc_signal
        
        return reconstructed


def calculate_snr(original, reconstructed):
    """محاسبه نسبت سیگنال به نویز (SNR)"""
    signal_power = np.mean(original**2)
    noise_power = np.mean((original - reconstructed)**2)
    if noise_power > 0:
        snr_db = 10 * np.log10(signal_power / noise_power)
    else:
        snr_db = np.inf
    return snr_db


def calculate_mse(original, reconstructed):
    """محاسبه میانگین مربعات خطا"""
    return np.mean((original - reconstructed)**2)


def compare_reconstructions(processor, methods_dict):
    """مقایسه روش‌های مختلف بازسازی"""
    results = {}
    for method_name, reconstructed in methods_dict.items():
        snr = calculate_snr(processor.original_signal, reconstructed)
        mse = calculate_mse(processor.original_signal, reconstructed)
        results[method_name] = {'SNR': snr, 'MSE': mse}
        print(f"\n{method_name}:")
        print(f"  SNR: {snr:.2f} dB")
        print(f"  MSE: {mse:.6f}")
    
    return results


def plot_comparison(processor, methods_dict, results):
    """نمایش مقایسه روش‌های بازسازی"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # سیگنال اصلی
    axes[0, 0].plot(processor.time_axis, processor.original_signal, 'b-', linewidth=1.5)
    axes[0, 0].set_title(persian_text('سیگنال اصلی'), fontweight='bold', fontsize=12)
    axes[0, 0].set_xlabel(persian_text('زمان (ثانیه)'))
    axes[0, 0].grid(True, alpha=0.3)
    
    # سیگنال آسیب دیده
    axes[0, 1].plot(processor.time_axis, processor.damaged_signal, 'r-', linewidth=1.5)
    gap_time_start = processor.gap_start / processor.sample_rate
    gap_time_end = processor.gap_end / processor.sample_rate
    axes[0, 1].axvspan(gap_time_start, gap_time_end, alpha=0.3, color='yellow')
    axes[0, 1].set_title(persian_text('سیگنال آسیب دیده'), fontweight='bold', fontsize=12)
    axes[0, 1].set_xlabel(persian_text('زمان (ثانیه)'))
    axes[0, 1].grid(True, alpha=0.3)
    
    # روش‌های بازسازی
    colors = ['g', 'm', 'c', 'orange']
    method_names = list(methods_dict.keys())
    method_names_persian = {
        'Real Cepstrum': persian_text('کپستروم حقیقی'),
        'Complex Cepstrum': persian_text('کپستروم مختلط'),
        'Root Cepstrum': persian_text('Root Cepstrum'),
        'LPC': persian_text('LPC')
    }
    for idx, method_name in enumerate(method_names):
        row = 1 if idx < 2 else 0
        col = 2 if idx < 2 else (idx - 2) + 2
        if col >= 3:
            continue
        axes[row, col].plot(processor.time_axis, methods_dict[method_name], 
                           colors[idx], linewidth=1.5)
        title_text = f'{method_names_persian.get(method_name, method_name)}\nSNR: {results[method_name]["SNR"]:.2f} dB'
        axes[row, col].set_title(persian_text(title_text) if method_name in method_names_persian else title_text, 
                                fontweight='bold', fontsize=11)
        axes[row, col].set_xlabel(persian_text('زمان (ثانیه)'))
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('part2_reconstruction_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """تابع اصلی بخش 2"""
    print("=" * 70)
    print("بخش 2: بازسازی سیگنال با روش‌های مختلف")
    print("=" * 70)
    
    # بارگذاری فایل صوتی و ایجاد گپ
    audio_file = 'audio.wav'
    processor = AudioProcessor(audio_file)
    processor.create_gap(gap_duration_ms=200, gap_position='middle')
    
    # ایجاد نمونه از کلاس بازسازی
    recon = ReconstructionMethods(processor)
    
    # 2a) بازسازی با روش‌های مختلف
    print("\n2a) بازسازی با کپستروم حقیقی، مختلط، Cepstrum Root و LPC:")
    print("-" * 70)
    
    methods = {
        'Real Cepstrum': recon.real_cepstrum_reconstruction(),
        'Complex Cepstrum': recon.complex_cepstrum_reconstruction(),
        'Root Cepstrum': recon.root_cepstrum_reconstruction(),
        'LPC': recon.lpc_reconstruction()
    }
    
    # 2b) مقایسه کیفیت
    print("\n2b) مقایسه کیفیت روش‌های بازسازی:")
    print("-" * 70)
    results = compare_reconstructions(processor, methods)
    
    # نمایش نتایج
    print("\n2c) نمایش نتایج:")
    print("-" * 70)
    plot_comparison(processor, methods, results)
    
    # تعیین بهترین روش
    best_method = max(results.items(), key=lambda x: x[1]['SNR'])
    print(f"\nبهترین روش بازسازی: {best_method[0]} با SNR = {best_method[1]['SNR']:.2f} dB")
    
    print("\n" + "=" * 70)
    print("بخش 2 تکمیل شد!")
    print("=" * 70)


if __name__ == "__main__":
    main()

