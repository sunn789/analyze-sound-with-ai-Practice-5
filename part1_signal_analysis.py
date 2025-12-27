"""
بخش 1: خواندن و نمایش سیگنال گفتار
تمرینات درس پردازش گفتار - سری پنجم
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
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


def plot_original_signal(processor):
    """نمایش سیگنال اصلی"""
    plt.figure(figsize=(14, 6))
    plt.plot(processor.time_axis, processor.original_signal, 'b-', linewidth=1.5)
    plt.xlabel(persian_text('زمان (ثانیه)'), fontsize=12)
    plt.ylabel(persian_text('دامنه'), fontsize=12)
    plt.title(persian_text('سیگنال گفتار اصلی'), fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('part1_original_signal.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"نرخ نمونه‌برداری: {processor.sample_rate} Hz")
    print(f"طول سیگنال: {len(processor.original_signal) / processor.sample_rate:.2f} ثانیه")
    print(f"تعداد نمونه‌ها: {len(processor.original_signal)}")


def plot_damaged_signal(processor):
    """نمایش سیگنال آسیب دیده"""
    gap_time_start = processor.gap_start / processor.sample_rate
    gap_time_end = processor.gap_end / processor.sample_rate
    gap_duration_ms = (processor.gap_end - processor.gap_start) / processor.sample_rate * 1000
    
    plt.figure(figsize=(14, 6))
    plt.plot(processor.time_axis, processor.original_signal, 'b-', 
             label=persian_text('سیگنال اصلی'), alpha=0.7, linewidth=1.5)
    plt.plot(processor.time_axis, processor.damaged_signal, 'r-', 
             label=persian_text('سیگنال آسیب دیده'), linewidth=1.5)
    plt.axvspan(gap_time_start, gap_time_end, alpha=0.3, color='yellow', 
                label=persian_text('بخش حذف شده'))
    plt.xlabel(persian_text('زمان (ثانیه)'), fontsize=12)
    plt.ylabel(persian_text('دامنه'), fontsize=12)
    plt.title(persian_text(f'سیگنال گفتار با بخش حذف شده ({gap_duration_ms:.0f} میلی‌ثانیه)'), 
              fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('part1_damaged_signal.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nبخش حذف شده:")
    print(f"  از نمونه {processor.gap_start} تا {processor.gap_end}")
    print(f"  از زمان {gap_time_start:.3f} تا {gap_time_end:.3f} ثانیه")
    print(f"  مدت زمان: {gap_duration_ms:.0f} میلی‌ثانیه")


def plot_spectrogram(processor, signal_data, title='اسپکتوگرام'):
    """رسم اسپکتوگرام"""
    plt.figure(figsize=(14, 8))
    f, t, Sxx = signal.spectrogram(signal_data, processor.sample_rate, 
                                   nperseg=512, noverlap=256, 
                                   window='hann')
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud', cmap='viridis')
    plt.colorbar(label=persian_text('توان (dB)'))
    plt.ylabel(persian_text('فرکانس (Hz)'), fontsize=12)
    plt.xlabel(persian_text('زمان (ثانیه)'), fontsize=12)
    plt.title(persian_text(title), fontsize=14, fontweight='bold')
    
    # مشخص کردن بخش حذف شده
    if processor.gap_start is not None:
        gap_time_start = processor.gap_start / processor.sample_rate
        gap_time_end = processor.gap_end / processor.sample_rate
        plt.axvspan(gap_time_start, gap_time_end, alpha=0.3, color='red', 
                   label=persian_text('بخش حذف شده'), linewidth=2)
        plt.legend()
    
    plt.ylim([0, min(8000, processor.sample_rate/2)])
    plt.tight_layout()
    plt.savefig(f'part1_{title.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """تابع اصلی بخش 1"""
    print("=" * 70)
    print("بخش 1: خواندن و نمایش سیگنال گفتار")
    print("=" * 70)
    
    # بارگذاری فایل صوتی
    audio_file = 'audio.wav'
    processor = AudioProcessor(audio_file)
    
    # 1a) نمایش سیگنال اصلی
    print("\n1a) نمایش سیگنال اصلی:")
    print("-" * 70)
    plot_original_signal(processor)
    
    # 1b) ایجاد بخش حذف شده
    print("\n1b) ایجاد بخش حذف شده (200 میلی‌ثانیه):")
    print("-" * 70)
    processor.create_gap(gap_duration_ms=200, gap_position='middle')
    plot_damaged_signal(processor)
    
    # 1c) رسم اسپکتوگرام
    print("\n1c) رسم اسپکتوگرام سیگنال ناقص:")
    print("-" * 70)
    plot_spectrogram(processor, processor.damaged_signal, 
                    'اسپکتوگرام سیگنال ناقص')
    
    print("\n" + "=" * 70)
    print("بخش 1 تکمیل شد!")
    print("=" * 70)


if __name__ == "__main__":
    main()

