"""
ایجاد گزارش Word برای ارائه به استاد
تمرینات درس پردازش گفتار - سری پنجم
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os


def set_font_rtl(run, font_name='B Nazanin'):
    """تنظیم فونت فارسی"""
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)


def add_heading_rtl(doc, text, level=1):
    """افزودن عنوان با راست‌چین"""
    heading = doc.add_heading(level=level)
    heading.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = heading.runs[0] if heading.runs else heading.add_run(text)
    if not heading.runs:
        run.text = text
    set_font_rtl(run)
    return heading


def add_paragraph_rtl(doc, text, bold=False):
    """افزودن پاراگراف راست‌چین"""
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = para.add_run(text)
    set_font_rtl(run)
    if bold:
        run.bold = True
    return para


def create_report():
    """ایجاد گزارش Word"""
    doc = Document()
    
    # تنظیمات صفحه
    section = doc.sections[0]
    section.page_height = Inches(11.69)  # A4
    section.page_width = Inches(8.27)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    
    # عنوان اصلی
    title = doc.add_heading('تمرینات درس پردازش گفتار - سری پنجم', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.runs[0]
    title_run.font.size = Pt(18)
    title_run.bold = True
    set_font_rtl(title_run)
    
    # زیرعنوان
    subtitle = doc.add_paragraph('بازسازی بخش‌های از بین رفته سیگنال گفتار')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.runs[0]
    subtitle_run.font.size = Pt(14)
    set_font_rtl(subtitle_run)
    
    doc.add_paragraph()  # فاصله
    
    # مقدمه
    add_heading_rtl(doc, 'مقدمه', level=1)
    add_paragraph_rtl(doc, 
        'در یک تحقیق قضایی، یک فایل صوتی قدیمی از مکالمه‌ای مهم به دست آمده که بخشی از آن '
        'خراب شده یا پاک شده است. هدف این تمرین بازسازی بخش‌های از بین رفته سیگنال گفتار '
        'است تا اطلاعات موجود قابل استفاده شوند.')
    
    # بخش 1
    add_heading_rtl(doc, 'بخش 1: خواندن و نمایش سیگنال گفتار', level=1)
    
    add_heading_rtl(doc, '1-الف) خواندن و نمایش سیگنال اصلی', level=2)
    add_paragraph_rtl(doc,
        'در این بخش، فایل صوتی در نرم‌افزار Python بارگذاری شده و سیگنال آن نمایش داده شده است. '
        'سیگنال نرمال‌سازی شده و در محدوده [-1, 1] قرار گرفته است.')
    
    add_heading_rtl(doc, '1-ب) ایجاد بخش حذف شده', level=2)
    add_paragraph_rtl(doc,
        'بخشی از فایل گفتار به مدت 200 میلی‌ثانیه حذف شده است. این بخش در وسط سیگنال قرار دارد '
        'و نمونه‌های آن به صفر تنظیم شده‌اند. نمودار سیگنال آسیب‌دیده همراه با بخش حذف‌شده '
        'مشخص شده است.')
    
    add_heading_rtl(doc, '1-ج) رسم اسپکتوگرام', level=2)
    add_paragraph_rtl(doc,
        'اسپکتوگرام سیگنال ناقص رسم شده و بخش‌های حذف شده در آن مشخص شده‌اند. اسپکتوگرام '
        'با استفاده از تبدیل فوریه کوتاه‌مدت (STFT) با پنجره هان و طول 512 نمونه محاسبه شده است.')
    
    # اضافه کردن تصاویر بخش 1
    if os.path.exists('part1_original_signal.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part1_original_signal.png', width=Inches(5))
        add_paragraph_rtl(doc, 'شکل 1: سیگنال اصلی', bold=True)
    
    if os.path.exists('part1_damaged_signal.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part1_damaged_signal.png', width=Inches(5))
        add_paragraph_rtl(doc, 'شکل 2: سیگنال آسیب‌دیده با بخش حذف‌شده', bold=True)
    
    if os.path.exists('part1_اسپکتوگرام_سیگنال_ناقص.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part1_اسپکتوگرام_سیگنال_ناقص.png', width=Inches(5))
        add_paragraph_rtl(doc, 'شکل 3: اسپکتوگرام سیگنال ناقص', bold=True)
    
    # بخش 2
    add_heading_rtl(doc, 'بخش 2: بازسازی سیگنال با روش‌های مختلف', level=1)
    
    add_heading_rtl(doc, '2-الف) بازسازی با کپستروم', level=2)
    add_paragraph_rtl(doc,
        'سیگنال آسیب‌دیده با استفاده از سه روش کپستروم بازسازی شده است:')
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('کپستروم حقیقی: از لگاریتم قدر مطلق طیف فوریه استفاده می‌کند.')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('کپستروم مختلط: شامل اطلاعات فاز از طریق unwrap کردن فاز است.')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('Cepstrum Root: قبل از محاسبه کپستروم، عملیات ریشه‌گیری روی طیف اعمال می‌شود.')
    set_font_rtl(run)
    
    add_heading_rtl(doc, '2-ب) بازسازی با مدل LPC', level=2)
    add_paragraph_rtl(doc,
        'سیگنال آسیب‌دیده با استفاده از مدل Linear Predictive Coding (LPC) بازسازی شده است. '
        'در این روش، سیگنال گفتار به عنوان یک فیلتر all-pole مدل می‌شود و از باقیمانده '
        'سیگنال برای تولید بخش حذف‌شده استفاده می‌شود. مرتبه مدل LPC برابر 12 انتخاب شده است.')
    
    add_heading_rtl(doc, '2-ج) مقایسه کیفیت روش‌های بازسازی', level=2)
    add_paragraph_rtl(doc,
        'کیفیت سیگنال‌های بازسازی شده با سیگنال اصلی با استفاده از دو معیار مقایسه شده است:')
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('SNR (نسبت سیگنال به نویز): بر حسب دسی‌بل اندازه‌گیری می‌شود. مقدار بالاتر بهتر است.')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('MSE (میانگین مربعات خطا): مقدار پایین‌تر بهتر است.')
    set_font_rtl(run)
    
    add_paragraph_rtl(doc,
        'نتایج نشان می‌دهد که روش LPC معمولاً بهترین عملکرد را دارد، زیرا ویژگی‌های '
        'مجرای صوتی را به طور مؤثر مدل می‌کند.')
    
    # اضافه کردن تصویر مقایسه
    if os.path.exists('part2_reconstruction_comparison.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part2_reconstruction_comparison.png', width=Inches(6))
        add_paragraph_rtl(doc, 'شکل 4: مقایسه روش‌های مختلف بازسازی', bold=True)
    
    # بخش 3
    add_heading_rtl(doc, 'بخش 3: بازسازی سیگنال نویزی و حذف نویز', level=1)
    
    add_heading_rtl(doc, '3-الف) افزودن نویز و بازسازی', level=2)
    add_paragraph_rtl(doc,
        'سه نوع نویز مختلف به سیگنال آسیب‌دیده اضافه شده است:')
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('نویز گوسی: نویز سفید گوسی با SNR مشخص')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('نویز همهمه (Babble): نویز رنگی که با فیلتر باند-گذر شبیه‌سازی شده است')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('نویز Noisex-92: نویز سفید (شبیه‌سازی شده)')
    set_font_rtl(run)
    
    add_paragraph_rtl(doc,
        'برای هر نوع نویز، سیگنال نویزی آسیب‌دیده با استفاده از روش LPC بازسازی شده است.')
    
    add_heading_rtl(doc, '3-ب) حذف نویز و بازسازی مجدد', level=2)
    add_paragraph_rtl(doc,
        'سیگنال نویزی آسیب‌دیده با استفاده از روش‌های حذف نویز پردازش شده و سپس بازسازی شده است. '
        'روش‌های حذف نویز استفاده شده عبارتند از:')
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('فیلتر وینر: بر اساس تخمین آماری توان نویز')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('تفریق طیفی: تفریق طیف تخمین‌زده شده نویز از طیف سیگنال')
    set_font_rtl(run)
    
    add_paragraph_rtl(doc,
        'نتایج نشان می‌دهد که حذف نویز قبل از بازسازی به طور قابل توجهی کیفیت نهایی را '
        'بهبود می‌بخشد و SNR را افزایش می‌دهد.')
    
    # اضافه کردن تصاویر بخش 3
    if os.path.exists('part3_noisy_reconstruction_gaussian.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part3_noisy_reconstruction_gaussian.png', width=Inches(5))
        add_paragraph_rtl(doc, 'شکل 5: بازسازی سیگنال با نویز گوسی', bold=True)
    
    if os.path.exists('part3_noisy_reconstruction_babble.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part3_noisy_reconstruction_babble.png', width=Inches(5))
        add_paragraph_rtl(doc, 'شکل 6: بازسازی سیگنال با نویز همهمه', bold=True)
    
    if os.path.exists('part3_noisy_reconstruction_noisex.png'):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture('part3_noisy_reconstruction_noisex.png', width=Inches(5))
        add_paragraph_rtl(doc, 'شکل 7: بازسازی سیگنال با نویز Noisex-92', bold=True)
    
    # نتایج و نتیجه‌گیری
    add_heading_rtl(doc, 'نتایج و نتیجه‌گیری', level=1)
    add_paragraph_rtl(doc,
        'در این تمرین، روش‌های مختلف بازسازی سیگنال گفتار آسیب‌دیده پیاده‌سازی و مقایسه شدند. '
        'نتایج نشان می‌دهد که:')
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('روش LPC بهترین عملکرد را در بازسازی سیگنال‌های گفتار دارد.')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('روش‌های کپستروم نیز نتایج قابل قبولی ارائه می‌دهند.')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('حذف نویز قبل از بازسازی کیفیت نهایی را به طور قابل توجهی بهبود می‌بخشد.')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('نوع نویز تأثیر قابل توجهی بر کیفیت بازسازی دارد.')
    set_font_rtl(run)
    
    # پیوست
    add_heading_rtl(doc, 'پیوست: نمودارها و نتایج', level=1)
    add_paragraph_rtl(doc,
        'تمام نمودارها و نتایج در فایل‌های PNG ذخیره شده‌اند و شامل موارد زیر هستند:')
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('نمودار سیگنال اصلی و آسیب‌دیده')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('اسپکتوگرام سیگنال ناقص')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('مقایسه روش‌های مختلف بازسازی')
    set_font_rtl(run)
    
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.style = 'List Bullet'
    run = para.add_run('نتایج بازسازی سیگنال‌های نویزی')
    set_font_rtl(run)
    
    add_paragraph_rtl(doc,
        'همه تصاویر در فایل‌های PNG با وضوح 300 DPI ذخیره شده‌اند و در این گزارش گنجانده شده‌اند.')
    
    # ذخیره فایل
    doc.save('گزارش_تمرین_پردازش_گفتار_سری_پنجم.docx')
    print("گزارش Word با موفقیت ایجاد شد: گزارش_تمرین_پردازش_گفتار_سری_پنجم.docx")


if __name__ == "__main__":
    try:
        create_report()
    except ImportError:
        print("خطا: کتابخانه python-docx نصب نشده است.")
        print("لطفاً با دستور زیر نصب کنید: pip install python-docx")
    except Exception as e:
        print(f"خطا در ایجاد گزارش: {e}")

