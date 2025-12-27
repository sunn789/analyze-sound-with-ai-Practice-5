"""
فایل اصلی برای اجرای تمام بخش‌های تمرین
تمرینات درس پردازش گفتار - سری پنجم
"""

import sys

def main():
    """اجرای تمام بخش‌های تمرین"""
    print("=" * 70)
    print("تمرینات درس پردازش گفتار - سری پنجم")
    print("بازسازی بخش‌های از بین رفته سیگنال گفتار")
    print("=" * 70)
    
    print("\nاین فایل تمام بخش‌های تمرین را به ترتیب اجرا می‌کند.")
    print("برای اجرای هر بخش به صورت جداگانه، از فایل‌های زیر استفاده کنید:")
    print("  - part1_signal_analysis.py")
    print("  - part2_reconstruction.py")
    print("  - part3_noisy_reconstruction.py")
    
    choice = input("\nآیا می‌خواهید تمام بخش‌ها را اجرا کنید؟ (y/n): ")
    
    if choice.lower() == 'y':
        print("\n" + "=" * 70)
        print("اجرای بخش 1...")
        print("=" * 70)
        import part1_signal_analysis
        part1_signal_analysis.main()
        
        print("\n" + "=" * 70)
        print("اجرای بخش 2...")
        print("=" * 70)
        import part2_reconstruction
        part2_reconstruction.main()
        
        print("\n" + "=" * 70)
        print("اجرای بخش 3...")
        print("=" * 70)
        import part3_noisy_reconstruction
        part3_noisy_reconstruction.main()
        
        print("\n" + "=" * 70)
        print("تمام بخش‌ها با موفقیت اجرا شدند!")
        print("=" * 70)
    else:
        print("\nاجرا لغو شد. برای اجرای هر بخش، فایل مربوطه را اجرا کنید.")


if __name__ == "__main__":
    main()

