
AI Art Critique Helper — Fix Pack
=================================

ไฟล์ในแพ็ก:
- app.py                แอปเวอร์ชัน robust (ไม่ต้องมี OpenCV ก็รันได้)
- mini.py               ไฟล์ทดสอบ
- requirements.txt      ติดตั้งครบ (มี opencv-python)
- requirements_min.txt  ติดตั้งแบบเบา (ไม่มี opencv-python)

วิธีรัน:
1) เปิด Command Prompt ไปยังโฟลเดอร์ที่แตกไฟล์
2) แนะนำติดตั้งแบบเบาก่อน:
   pip install -r requirements_min.txt
3) รันทดสอบ mini:
   streamlit run mini.py --server.port 8503
   -> เปิด http://127.0.0.1:8503 (ถ้าแสดง "Mini test ✅" แปลว่าพร้อม)
4) รันแอปจริง:
   streamlit run app.py --server.port 8501

ถ้าเจอหน้าว่าง:
- รันด้วยพอร์ตใหม่: streamlit run app.py --server.port 8502 --server.enableCORS false --server.enableXsrfProtection false
- เปิดโหมดไม่ใช้ cache: streamlit run app.py --server.port 8502 --global.developmentMode true
- ลองเบราว์เซอร์อื่น/Incognito
- ดู error ในหน้าต่าง Command Prompt แล้วแจ้งให้ผู้พัฒนาทราบ
