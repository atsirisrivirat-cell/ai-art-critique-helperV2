
AI Art Critique Helper — FontFix Pack
=====================================
เวอร์ชันนี้แก้ฟังก์ชัน use_thai_font() ให้รองรับ Matplotlib เวอร์ชันใหม่
- ใช้ font_manager.fontManager.ttflist แทนการเรียก ttflist ตรง ๆ
- ป้องกัน AttributeError
- โหมด CLEAN UI (ไม่มีฟอร์มรูบริก)

วิธีรัน:
1) pip install -r requirements_min.txt
2) streamlit run app.py
