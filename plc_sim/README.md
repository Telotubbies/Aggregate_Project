# Virtual Commissioning Stack: Vision AI (YOLO26) + OpenPLC + CoppeliaSim Edu

ระบบจำลองโรงงานคอนกรีตแบบ **Virtual Commissioning** ที่เชื่อม 3 ส่วนด้วย **Modbus TCP** จริง:
1. **Vision AI (`vision_plc_bridge.py`)** — ส่งสถานะวัสดุ (`NONE / GRAVEL / SAND / MIXED / AMBIGUOUS`) + `Confidence` + `Heartbeat` จากโมเดล YOLO26 เข้า PLC
2. **PLC Controller (`openplc/batching_plc.st` หรือ `soft_plc_server.py`)** — รันลอจิก IEC 61131-3 Scan Cycle 50 ms พร้อม Safety Interlocks (Mutual Exclusion, Vision Stability `TON` 1.5 s, Fail-Safe Latch บน `MIXED`/`AMBIGUOUS`, Watchdog 2.0 s, E-Stop, และ In-Flight Compensation)
3. **3D Physics Plant (`coppelia_plant_sim.py` + `process_physics.py`)** — จำลองฟิสิกส์จริง (Beverloo Granular Flow Law, FIFO Belt Transport Delay, Load Cell, Motor Overload, Contamination Tracker) และซิงค์กับ **CoppeliaSim Edu** แบบ 3D Rigid-Body

---

## โครงสร้างไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| `tags.py` | ตาราง I/O Modbus TCP กลาง (`%QX0.0..0.7` = Coils `0..7`, `%MW0..17` = HR `1024..1041`) |
| `openplc/batching_plc.st` | โปรแกรม PLC มาตรฐาน **IEC 61131-3 Structured Text** สำหรับอัปโหลดเข้า OpenPLC Runtime |
| `docker-compose.openplc.yml` | รัน OpenPLC v3 Runtime ด้วย Docker (`http://localhost:8080`, Modbus TCP `:502`) |
| `soft_plc_server.py` | Soft-PLC ฝั่ง Python ที่จำลอง `batching_plc.st` เหมือนกันทุกบรรทัด (ใช้เทสต์ทันทีบนพอร์ต `5020` โดยไม่ต้องเปิด Docker) |
| `export_plant_assets.py` | แกะพิกัดขนาดจริง + แปลง `.obj` จาก `centrale-beton.glb` (SketchUp) สำหรับ CoppeliaSim |
| `process_physics.py` | สมการ First-Principles Process Physics (Beverloo Flow + FIFO Belt Delay + Contamination + Motor Load) |
| `coppelia_plant_sim.py` | เชื่อม CoppeliaSim Edu (`--mode coppelia`) หรือรันฟิสิกส์ headless (`--mode headless`) กับ PLC |
| `vision_plc_bridge.py` | เชื่อมผล YOLO26 (`replay` วิดีโอจริง / `live` / `scenario` ทดสอบ Fault) เข้า PLC |
| `hmi_server.py` | หน้าจอ **Emulate3D-style Live Tag Browser + SCADA HMI + Fault Injection** (`http://127.0.0.1:8090`) |
| `launch_demo.ps1` | สคริปต์รันทั้งระบบในคลิกเดียว (Soft-PLC/OpenPLC + Plant Physics + Live HMI + Vision Replay) |
| `run_experiments.py` | รันการทดลองเปรียบเทียบ `S0 Naive / S1 Fixed / S2 Vision-Adaptive` + Safety Interlocks พร้อมกราฟและรายงานใน `results/` |
| `vissointan_modbus_map.yaml` | ตารางแมป Modbus TCP สำหรับต่อ OpenPLC เข้ากับ Vissointan (`E:\03_Thesis\webservice\edge-bridge`) |

---

## วิธีรัน Demo ทั้งระบบในคลิกเดียว (เปิดหน้า Live Tag Browser HMI ทันที!)

```powershell
# โหมดทดสอบทันทีด้วย Soft-PLC + Process Physics + Live HMI + คลิปหินจริง YOLO26
.\plc_sim\launch_demo.ps1 -Clip 5d81688a -ShowVideo

# โหมดเต็มระบบกับ OpenPLC Docker (:502) + CoppeliaSim Edu 3D Physics
.\plc_sim\launch_demo.ps1 -UseOpenPLC -PlantMode coppelia -Clip 5d81688a -ShowVideo
```

เปิดเบราว์เซอร์ที่ **`http://127.0.0.1:8090`** จะเห็นทั้งแผนผังฟิสิกส์โรงงาน, ตาราง Live PLC Tags 28 ตัว, ปุ่มสลับ `S0 / S1 / S2` และปุ่มจำลองเหตุขัดข้อง (`MIXED`, `Watchdog Freeze`, `E-Stop`) วิ่งสดผ่าน Modbus TCP จริงครับ

---

## วิธีรันแยกทีละ Terminal (สำหรับดีบัก)

เปิด 3 terminal (ใช้ Python venv ของ `E:\03_Thesis\webservice\.venv\Scripts\python.exe`):

```powershell
# Terminal 1: รัน Soft-PLC Modbus TCP Server (Port 5020)
& E:\03_Thesis\webservice\.venv\Scripts\python.exe plc_sim\soft_plc_server.py --port 5020

# Terminal 2: รัน Process Physics Plant + บันทึก CSV สำหรับพล็อตลงเล่ม
& E:\03_Thesis\webservice\.venv\Scripts\python.exe plc_sim\coppelia_plant_sim.py --mode headless --port 5020 --log-csv plc_sim\logs\gravel_run.csv

# Terminal 3: ป้อนคลิปจริงจาก YOLO26 (5d81688a=หิน, 0a48349e=ทราย, 32842c3f=หิน/ผสม)
& E:\03_Thesis\webservice\.venv\Scripts\python.exe plc_sim\vision_plc_bridge.py --mode replay --clip 5d81688a --port 5020 --show
```

---

## วิธีรันเต็มระบบกับ **CoppeliaSim Edu + OpenPLC v3 (เหมือน Emulate3D)**

1. **ติดตั้งลงไดรฟ์ `E:\Tools\` (ห้ามลง C: เพราะ C: เหลือน้อย):**
   - CoppeliaSim Edu (Windows 64-bit): https://www.coppeliarobotics.com/
   - ติดตั้ง Python client ใน venv: `uv pip install --python E:\03_Thesis\webservice\.venv\Scripts\python.exe coppeliasim-zmqremoteapi-client`
2. **เปิด OpenPLC v3 Runtime (Docker Desktop):**
   ```powershell
   docker compose -f plc_sim\docker-compose.openplc.yml up -d
   ```
   - เปิดเบราว์เซอร์ที่ `http://localhost:8080` (login: `openplc` / `openplc`)
   - ไปที่เมนู **Programs → Upload Program** → เลือก `plc_sim\openplc\batching_plc.st` → กด **Compile** → กด **Start PLC** (Modbus TCP จะเปิดที่พอร์ต `502`)
3. **เปิด CoppeliaSim Edu** (ZeroMQ Remote API เปิดรออยู่ที่พอร์ต `23000` อัตโนมัติ)
4. **รัน Bridge ทั้งสองตัวชี้ไปที่พอร์ต `502` ของ OpenPLC:**
   ```powershell
   # Terminal A: สร้างฉาก 3D Physics ใน CoppeliaSim + ซิงค์กับ OpenPLC
   & E:\03_Thesis\webservice\.venv\Scripts\python.exe plc_sim\coppelia_plant_sim.py --mode coppelia --port 502

   # Terminal B: ยิงสัญญาณ YOLO26 จากคลิปจริงเข้า OpenPLC
   & E:\03_Thesis\webservice\.venv\Scripts\python.exe plc_sim\vision_plc_bridge.py --mode replay --clip 5d81688a --port 502 --show
   ```

---

## Test Scenarios สำหรับบทที่ 4 (Closed-Loop Verification)

| เคส | คำสั่ง Vision Bridge | พฤติกรรมที่คาดหวังจาก PLC + Physics |
|---|---|---|
| TC1: เทหินปกติ | `--mode replay --clip 5d81688a` | `TON` 1.5s → เปิด `Gate_Bin1` → รอ `LS_Gravel_Open` → ชั่งถึง 455 kg ปิดประตู → ระบายสายพาน 2.5s → น้ำหนักจบใกล้ 500 kg, `Contam = 0%` |
| TC2: เททรายปกติ | `--mode replay --clip 0a48349e` | `TON` 1.5s → เปิด `Gate_Bin2` (ไหลเร็วกว่าหินตามสมการ Beverloo) → ชั่งครบ 1 batch, `Contam = 0%` |
| TC3: วัสดุผสม (Fail-Safe) | `--mode scenario --scenario mixed` | วินาทีที่ 2.0 เจอ `MIXED` → PLC ล็อกประตูทันที, `Fault = MIXED_MATERIAL (1)`, ไฟแดงติด |
| TC4: กล้อง/AI ค้าง (Watchdog) | `--mode scenario --scenario watchdog_freeze` | `AI_Heartbeat` นิ่งเกิน 2.0s → PLC ตัดเข้า `FAULT_LOCKED`, `Fault = VISION_TIMEOUT (3)` |
