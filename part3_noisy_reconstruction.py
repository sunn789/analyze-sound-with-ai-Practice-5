"""
بخش 3: بازسازی سیگنال نویزی و حذف نویز
تمرینات درس پردازش گفتار - سری پنجم
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, ifft
from utils import AudioProcessor
from part2_reconstruction import ReconstructionMethods, calculate_snr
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


def add_noise(processor, noise_type='gaussian', snr_db=10):
    """افزودن نویز به سیگنال آسیب دیده"""
    if processor.damaged_signal is None:
        raise ValueError("ابتدا باید بخشی از سیگنال حذف شود")
    
    signal_power = np.mean(processor.damaged_signal**2)
    noise_power = signal_power / (10**(snr_db/10))
    
    if noise_type == 'gaussian':
        noise = np.random.normal(0, np.sqrt(noise_power), len(processor.damaged_signal))
    elif noise_type == 'babble':
        # نویز همهمه (شبیه‌سازی با نویز گوسی رنگی)
        white_noise = np.random.normal(0, 1, len(processor.damaged_signal))
        # فیلتر برای شبیه‌سازی همهمه
        b, a = signal.butter(4, [0.1, 0.4], btype='band')
        noise = signal.filtfilt(b, a, white_noise)
        noise = noise * np.sqrt(noise_power / (np.var(noise) + 1e-10))
    else:  # noisex-92 style (white noise)
        noise = np.random.normal(0, np.sqrt(noise_power), len(processor.damaged_signal))
    
    noisy_signal = processor.damaged_signal + noise
    return noisy_signal, noise


def denoise_signal(noisy_signal, sample_rate, method='wiener'):
    """حذف نویز از سیگنال"""
    if method == 'wiener':
        # فیلتر وینر ساده
        noise_estimate = np.std(noisy_signal[noisy_signal < np.percentile(noisy_signal, 10)])
        signal_estimate = np.std(noisy_signal)
        
        alpha = 1 - (noise_estimate / (signal_estimate + 1e-10))**2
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
        window_size = int(sample_rate * 0.01)  # 10ms
        denoised = np.convolve(noisy_signal, 
                              np.ones(window_size)/window_size, 
                              mode='same')
    
    return denoised


def plot_noisy_reconstruction(processor, noisy_signal, lpc_reconstructed, 
                              denoised, denoised_reconstructed, noise_type):
    """نمایش نتایج بازسازی سیگنال نویزی"""
    snr_noisy = calculate_snr(processor.original_signal, lpc_reconstructed)
    snr_denoised = calculate_snr(processor.original_signal, denoised_reconstructed)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    gap_time_start = processor.gap_start / processor.sample_rate
    gap_time_end = processor.gap_end / processor.sample_rate
    
    noise_type_persian = {
        'gaussian': persian_text('گوسی'),
        'babble': persian_text('همهمه'),
        'noisex': 'Noisex-92'
    }
    
    axes[0, 0].plot(processor.time_axis, noisy_signal, 'r-', linewidth=1)
    axes[0, 0].axvspan(gap_time_start, gap_time_end, alpha=0.3, color='yellow')
    title1 = f'سیگنال نویزی آسیب دیده ({noise_type_persian.get(noise_type, noise_type)})'
    axes[0, 0].set_title(persian_text(title1), fontweight='bold', fontsize=12)
    axes[0, 0].set_xlabel(persian_text('زمان (ثانیه)'))
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(processor.time_axis, lpc_reconstructed, 'g-', linewidth=1)
    title2 = f'بازسازی بدون حذف نویز\nSNR: {snr_noisy:.2f} dB'
    axes[0, 1].set_title(persian_text(title2), fontweight='bold', fontsize=12)
    axes[0, 1].set_xlabel(persian_text('زمان (ثانیه)'))
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(processor.time_axis, denoised, 'b-', linewidth=1)
    axes[1, 0].axvspan(gap_time_start, gap_time_end, alpha=0.3, color='yellow')
    axes[1, 0].set_title(persian_text('سیگنال پس از حذف نویز'), fontweight='bold', fontsize=12)
    axes[1, 0].set_xlabel(persian_text('زمان (ثانیه)'))
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(processor.time_axis, denoised_reconstructed, 'm-', linewidth=1)
    title3 = f'بازسازی پس از حذف نویز\nSNR: {snr_denoised:.2f} dB'
    axes[1, 1].set_title(persian_text(title3), fontweight='bold', fontsize=12)
    axes[1, 1].set_xlabel(persian_text('زمان (ثانیه)'))
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'part3_noisy_reconstruction_{noise_type}.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    return snr_noisy, snr_denoised


def process_noise_type(processor, noise_type, snr_db=10):
    """پردازش یک نوع نویز"""
    print(f"\nپردازش نویز {noise_type}...")
    
    # ذخیره حالت اولیه
    original_damaged = processor.damaged_signal.copy()
    original_gap_start = processor.gap_start
    original_gap_end = processor.gap_end
    
    # افزودن نویز
    noisy_signal, noise = add_noise(processor, noise_type=noise_type, snr_db=snr_db)
    
    # اطمینان از اینکه گپ در سیگنال نویزی هم وجود دارد
    noisy_damaged = noisy_signal.copy()
    noisy_damaged[processor.gap_start:processor.gap_end] = 0
    
    # بازسازی با LPC (بدون حذف نویز)
    processor.damaged_signal = noisy_damaged
    recon = ReconstructionMethods(processor)
    lpc_reconstructed = recon.lpc_reconstruction()
    
    # حذف نویز
    denoised = denoise_signal(noisy_damaged, processor.sample_rate, method='wiener')
    # اطمینان از اینکه گپ بعد از حذف نویز هم وجود دارد
    denoised[processor.gap_start:processor.gap_end] = 0
    
    # بازسازی پس از حذف نویز
    processor.damaged_signal = denoised
    denoised_reconstructed = recon.lpc_reconstruction()
    
    # نمایش نتایج
    snr_noisy, snr_denoised = plot_noisy_reconstruction(
        processor, noisy_damaged, lpc_reconstructed, 
        denoised, denoised_reconstructed, noise_type)
    
    print(f"  SNR بازسازی بدون حذف نویز: {snr_noisy:.2f} dB")
    print(f"  SNR بازسازی با حذف نویز: {snr_denoised:.2f} dB")
    print(f"  بهبود SNR: {snr_denoised - snr_noisy:.2f} dB")
    
    # بازگرداندن حالت اولیه
    processor.damaged_signal = original_damaged
    processor.gap_start = original_gap_start
    processor.gap_end = original_gap_end
    
    return snr_noisy, snr_denoised


def main():
    """تابع اصلی بخش 3"""
    print("=" * 70)
    print("بخش 3: بازسازی سیگنال نویزی و حذف نویز")
    print("=" * 70)
    
    # بارگذاری فایل صوتی و ایجاد گپ
    audio_file = 'audio.wav'
    processor = AudioProcessor(audio_file)
    processor.create_gap(gap_duration_ms=200, gap_position='middle')
    
    # 3a) افزودن نویز و بازسازی
    print("\n3a) افزودن نویز و بازسازی سیگنال نویزی آسیب دیده:")
    print("-" * 70)
    
    noise_types = ['gaussian', 'babble', 'noisex']
    results = {}
    
    for noise_type in noise_types:
        snr_noisy, snr_denoised = process_noise_type(processor, noise_type, snr_db=10)
        results[noise_type] = {
            'SNR_without_denoising': snr_noisy,
            'SNR_with_denoising': snr_denoised
        }
    
    # 3b) خلاصه نتایج
    print("\n3b) خلاصه نتایج:")
    print("-" * 70)
    print("\nمقایسه روش‌های بازسازی با و بدون حذف نویز:")
    print(f"{'نوع نویز':<15} {'SNR بدون حذف نویز':<20} {'SNR با حذف نویز':<20} {'بهبود':<10}")
    print("-" * 70)
    for noise_type, res in results.items():
        improvement = res['SNR_with_denoising'] - res['SNR_without_denoising']
        print(f"{noise_type:<15} {res['SNR_without_denoising']:>18.2f} dB    "
              f"{res['SNR_with_denoising']:>18.2f} dB    {improvement:>8.2f} dB")
    
    print("\n" + "=" * 70)
    print("بخش 3 تکمیل شد!")
    print("=" * 70)


if __name__ == "__main__":
    main()

